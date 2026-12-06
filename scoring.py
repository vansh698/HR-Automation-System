"""
scoring.py
----------
Local, explainable candidate-to-requirement scoring.

The original scoring model is preserved (domain, skills, academic, project)
and extended with vacancy-level mandatory/preferred skills and richer local
project relevance. No external AI/API is used.
"""
import difflib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip()


def _clean_domain(d) -> str:
    return _text(d).lower()


def domain_match_score(candidate_domain: str, scientist_department: str) -> float:
    cd, sd = _clean_domain(candidate_domain), _clean_domain(scientist_department)
    if not cd or not sd:
        return 0.0
    if cd == sd or cd in sd or sd in cd:
        return 1.0
    return 1.0 if difflib.SequenceMatcher(None, cd, sd).ratio() >= 0.85 else 0.0


def _clean_skill(skill: str) -> str:
    return _text(skill).lower()


def _split_skills(value) -> list:
    # Existing data is comma-separated; also tolerate semicolon/newline input.
    raw = []
    for part in _text(value).replace(";", ",").replace("\n", ",").split(","):
        part = _clean_skill(part)
        if part:
            raw.append(part)
    return raw


def _skill_similarity(a: str, b: str) -> float:
    if a == b or a in b or b in a:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def matched_skills(candidate_skills, required_skills, threshold: float = 0.75) -> list:
    cand_list = _split_skills(candidate_skills)
    req_list = _split_skills(required_skills)
    matches = []
    for req in req_list:
        best = max((_skill_similarity(req, cand) for cand in cand_list), default=0.0)
        if best >= threshold:
            matches.append(req)
    return matches


def missing_skills(candidate_skills, required_skills, threshold: float = 0.75) -> list:
    req_list = _split_skills(required_skills)
    matched = set(matched_skills(candidate_skills, required_skills, threshold))
    return [r for r in req_list if r not in matched]


def skill_match_score(candidate_skills: str, required_skills: str, threshold: float = 0.75) -> float:
    req_list = _split_skills(required_skills)
    if not req_list:
        return 0.0
    return len(matched_skills(candidate_skills, required_skills, threshold)) / len(req_list)


def skill_breakdown(candidate_skills, required_skills, preferred_skills="", threshold=0.75):
    """
    Mandatory/required skills are the hard skill requirement.
    Preferred skills are a soft bonus. The returned overall skill score
    remains in [0, 1].
    """
    mandatory = _split_skills(required_skills)
    preferred = _split_skills(preferred_skills)
    mandatory_matches = matched_skills(candidate_skills, required_skills, threshold)
    preferred_matches = matched_skills(candidate_skills, preferred_skills, threshold)

    mandatory_score = len(mandatory_matches) / len(mandatory) if mandatory else 1.0
    preferred_score = len(preferred_matches) / len(preferred) if preferred else 0.0

    # Required skills remain dominant; preferred skills add a modest soft component.
    if preferred:
        combined = 0.80 * mandatory_score + 0.20 * preferred_score
    else:
        combined = mandatory_score

    return {
        "mandatory_score": round(mandatory_score, 4),
        "preferred_score": round(preferred_score, 4),
        "skill_score": round(combined, 4),
        "mandatory_matches": mandatory_matches,
        "preferred_matches": preferred_matches,
        "missing_mandatory": [x for x in mandatory if x not in mandatory_matches],
        "missing_preferred": [x for x in preferred if x not in preferred_matches],
        "mandatory_count": len(mandatory),
        "preferred_count": len(preferred),
    }


def academic_score(gpa: float, min_gpa: float, scale_max: float = 10.0) -> float:
    try:
        gpa = float(gpa)
        min_gpa = float(min_gpa or 0)
    except (TypeError, ValueError):
        return 0.0
    if pd.isna(gpa):
        return 0.0
    # Preserve the original normalized-above-minimum approach.
    if gpa < min_gpa:
        return 0.0
    if min_gpa >= scale_max:
        return 1.0 if gpa >= min_gpa else 0.0
    return min(1.0, (gpa - min_gpa) / (scale_max - min_gpa + 1e-9))


def project_relevance_scores(candidate_texts: list, project_area_text: str) -> list:
    corpus = [_text(t) or "none" for t in candidate_texts]
    target = _text(project_area_text) or "none"
    corpus = corpus + [target]
    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(corpus)
        return cosine_similarity(tfidf[:-1], tfidf[-1]).flatten().tolist()
    except ValueError:
        # Empty/single-token/otherwise unvectorizable text should never crash HR.
        return [0.0] * len(candidate_texts)


DEFAULT_WEIGHTS = {"domain": 0.15, "skill": 0.40, "academic": 0.15, "project": 0.30}


def _requirement_skills(row):
    # New vacancy fields take precedence. Existing scientist profiles continue
    # using required_skills as their hard skill requirement.
    required = _text(row.get("required_skills", ""))
    mandatory = _text(row.get("mandatory_skills", ""))
    if mandatory:
        required = mandatory
    preferred = _text(row.get("preferred_skills", ""))
    return required, preferred


def _requirement_text(row):
    parts = [
        row.get("name", ""),
        row.get("department", ""),
        row.get("project_area", ""),
        row.get("project_title", ""),
        row.get("description", ""),
        row.get("required_skills", ""),
        row.get("mandatory_skills", ""),
        row.get("preferred_skills", ""),
    ]
    return " ".join(_text(x) for x in parts if _text(x))


def score_candidates_for_scientist(
    candidates: pd.DataFrame,
    scientist_row: pd.Series,
    weights: dict = None,
    enforce_domain_gate: bool = True,
) -> pd.DataFrame:
    if weights is None:
        weights = DEFAULT_WEIGHTS

    df = candidates.copy()
    required_skills, preferred_skills = _requirement_skills(scientist_row)

    df["domain_score"] = df["domain"].apply(
        lambda d: domain_match_score(d, scientist_row.get("department", ""))
    )

    breakdowns = [
        skill_breakdown(s, required_skills, preferred_skills)
        for s in df["skills"].fillna("")
    ]
    df["skill_score"] = [b["skill_score"] for b in breakdowns]
    df["mandatory_score"] = [b["mandatory_score"] for b in breakdowns]
    df["preferred_score"] = [b["preferred_score"] for b in breakdowns]
    df["mandatory_matches"] = [", ".join(b["mandatory_matches"]) for b in breakdowns]
    df["preferred_matches"] = [", ".join(b["preferred_matches"]) for b in breakdowns]
    df["missing_mandatory"] = [", ".join(b["missing_mandatory"]) for b in breakdowns]
    df["missing_preferred"] = [", ".join(b["missing_preferred"]) for b in breakdowns]
    df["mandatory_count"] = [b["mandatory_count"] for b in breakdowns]
    df["preferred_count"] = [b["preferred_count"] for b in breakdowns]

    df["academic_score"] = df["gpa"].apply(
        lambda g: academic_score(g, scientist_row.get("min_gpa", 0))
    )

    requirement_text = _requirement_text(scientist_row)
    df["project_score"] = project_relevance_scores(
        df["project_description"].tolist(), requirement_text
    )

    df["final_score"] = (
        weights.get("domain", 0)
        * df["domain_score"]
        + weights.get("skill", 0)
        * df["skill_score"]
        + weights.get("academic", 0)
        * df["academic_score"]
        + weights.get("project", 0)
        * df["project_score"]
    ).round(4)

    # Domain + mandatory skills are hard eligibility gates.
    df["eligible"] = (df["domain_score"] >= 1.0) & (df["mandatory_score"] >= 1.0)

    if enforce_domain_gate:
        df.loc[df["domain_score"] == 0.0, "final_score"] = 0.0

    df["scientist_id"] = scientist_row.get("scientist_id", "")
    df["scientist_name"] = scientist_row.get("name", "")
    df["department"] = scientist_row.get("department", "")

    return df.sort_values("final_score", ascending=False)


def build_full_score_matrix(
    candidates: pd.DataFrame,
    scientists: pd.DataFrame,
    weights: dict = None,
    enforce_domain_gate: bool = True,
) -> pd.DataFrame:
    if candidates.empty or scientists.empty:
        return pd.DataFrame()
    all_scores = []
    for _, sci_row in scientists.iterrows():
        all_scores.append(
            score_candidates_for_scientist(
                candidates, sci_row, weights, enforce_domain_gate
            )
        )
    return pd.concat(all_scores, ignore_index=True)
