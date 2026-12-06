import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _open_vacancies(vacancies):
    if vacancies is None or vacancies.empty:
        return vacancies
    return vacancies[vacancies["status"].astype(str).str.lower() == "open"].copy()


def _vacancy_matches_candidate(candidate_row, vacancy_row):
    """Local hard eligibility check for a vacancy: domain + mandatory skills."""
    from scoring import domain_match_score, skill_match_score

    if domain_match_score(candidate_row.get("domain", ""), vacancy_row.get("department", "")) < 1.0:
        return False
    mandatory = vacancy_row.get("mandatory_skills", "")
    if not str(mandatory).strip():
        mandatory = vacancy_row.get("required_skills", "")
    return skill_match_score(candidate_row.get("skills", ""), mandatory) >= 1.0


def allocate(
    score_matrix: pd.DataFrame,
    candidates: pd.DataFrame,
    scientists: pd.DataFrame,
    feedback: pd.DataFrame = None,
    enforce_domain_gate: bool = True,
    vacancies: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Hungarian allocation is preserved. Scientist capacity remains the primary
    slot constraint, while open vacancy positions are used to validate and
    label each resulting assignment. When vacancies exist, candidates are
    allocated only where at least one compatible open vacancy exists.
    """
    if candidates.empty or scientists.empty or score_matrix.empty:
        return pd.DataFrame()

    cand_ids = candidates["candidate_id"].tolist()

    # Eligibility is checked against the actual requirement being allocated.
    # When vacancies exist, vacancy mandatory/domain rules are evaluated below.
    # Without vacancies, use the existing scientist-level eligibility flag.
    if (vacancies is None or vacancies.empty) and "eligible" in score_matrix.columns:
        eligible_ids = set(
            score_matrix.loc[score_matrix["eligible"] == True, "candidate_id"].astype(str)
        )
        cand_ids = [
            cid for cid in cand_ids if str(cid) in eligible_ids
        ]
    if not cand_ids:
        return pd.DataFrame()

    slot_scientist_ids = []
    for _, row in scientists.iterrows():
        try:
            capacity = max(0, int(row.get("capacity", 0) or 0))
        except (TypeError, ValueError):
            capacity = 0
        slot_scientist_ids.extend([row["scientist_id"]] * capacity)

    if not slot_scientist_ids:
        return pd.DataFrame()

    score_pivot = score_matrix.pivot_table(
        index="candidate_id", columns="scientist_id", values="final_score", aggfunc="max"
    ).reindex(index=cand_ids)

    domain_pivot = None
    if "domain_score" in score_matrix.columns:
        domain_pivot = score_matrix.pivot_table(
            index="candidate_id", columns="scientist_id", values="domain_score", aggfunc="max"
        ).reindex(index=cand_ids)

    approved_pairs, rejected_pairs = set(), set()
    if feedback is not None and not feedback.empty:
        approved_pairs = set(
            zip(
                feedback.loc[feedback["decision"] == "Approved", "scientist_id"],
                feedback.loc[feedback["decision"] == "Approved", "candidate_id"],
            )
        )
        rejected_pairs = set(
            zip(
                feedback.loc[feedback["decision"] == "Rejected", "scientist_id"],
                feedback.loc[feedback["decision"] == "Rejected", "candidate_id"],
            )
        )

    vacancies = _open_vacancies(vacancies)
    size = max(len(cand_ids), len(slot_scientist_ids))
    BLOCK_COST = 10.0
    BOOST = 0.10
    cost = np.ones((size, size), dtype=float)

    for i, cid in enumerate(cand_ids):
        cand_row = candidates[candidates["candidate_id"] == cid].iloc[0]
        for j, sid in enumerate(slot_scientist_ids):
            score = score_pivot.loc[cid, sid] if sid in score_pivot.columns else np.nan
            if pd.isna(score):
                cost[i, j] = BLOCK_COST
                continue

            domain_blocked = (
                enforce_domain_gate
                and domain_pivot is not None
                and (sid in domain_pivot.columns)
                and (pd.isna(domain_pivot.loc[cid, sid]) or domain_pivot.loc[cid, sid] == 0.0)
            )

            if domain_blocked or (sid, cid) in rejected_pairs:
                cost[i, j] = BLOCK_COST
                continue

            # If vacancy records exist, require at least one compatible open vacancy.
            if vacancies is not None and not vacancies.empty:
                sid_vacs = vacancies[vacancies["scientist_id"] == sid]
                if not any(_vacancy_matches_candidate(cand_row, v) for _, v in sid_vacs.iterrows()):
                    cost[i, j] = BLOCK_COST
                    continue

            if (sid, cid) in approved_pairs:
                score = min(1.0, float(score) + BOOST)
            cost[i, j] = 1.0 - float(score)

    row_ind, col_ind = linear_sum_assignment(cost)

    # Track vacancy slots already consumed so positions_open are respected.
    vacancy_remaining = {}
    if vacancies is not None and not vacancies.empty:
        for _, v in vacancies.iterrows():
            try:
                vacancy_remaining[str(v["vacancy_id"])] = max(0, int(v.get("positions_open", 0) or 0))
            except (TypeError, ValueError):
                vacancy_remaining[str(v["vacancy_id"])] = 0

    results = []
    for r, c in zip(row_ind, col_ind):
        if r >= len(cand_ids) or c >= len(slot_scientist_ids) or cost[r, c] >= BLOCK_COST:
            continue

        cid = cand_ids[r]
        sid = slot_scientist_ids[c]
        score = score_pivot.loc[cid, sid]
        cand_row = candidates[candidates["candidate_id"] == cid].iloc[0]
        sci_row = scientists[scientists["scientist_id"] == sid].iloc[0]

        chosen_vacancy = None
        if vacancies is not None and not vacancies.empty:
            compatible = vacancies[vacancies["scientist_id"] == sid]
            compatible = compatible[
                compatible.apply(lambda v: _vacancy_matches_candidate(cand_row, v), axis=1)
            ]
            # Prefer the vacancy with the highest remaining capacity.
            compatible = compatible[
                compatible["vacancy_id"].astype(str).map(vacancy_remaining).fillna(0) > 0
            ]
            if not compatible.empty:
                chosen_vacancy = compatible.iloc[0]
                vacancy_remaining[str(chosen_vacancy["vacancy_id"])] -= 1
            else:
                # A vacancy may have become full because of earlier assignments.
                continue

        results.append({
            "candidate_id": cid,
            "candidate_name": cand_row["name"],
            "scientist_id": sid,
            "scientist_name": sci_row["name"],
            "department": sci_row["department"],
            "vacancy_id": chosen_vacancy["vacancy_id"] if chosen_vacancy is not None else "",
            "position_title": chosen_vacancy["title"] if chosen_vacancy is not None else (sci_row.get("project_area", "") or "Intern"),
            "final_score": round(float(score), 4),
        })

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df = result_df.sort_values("final_score", ascending=False).reset_index(drop=True)
    return result_df


def get_unallocated(candidates: pd.DataFrame, allocation_result: pd.DataFrame) -> pd.DataFrame:
    if allocation_result.empty:
        return candidates
    allocated_ids = set(allocation_result["candidate_id"])
    return candidates[~candidates["candidate_id"].isin(allocated_ids)]
