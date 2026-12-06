
import os
import re
from functools import wraps
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, send_from_directory, jsonify,
)
import pandas as pd

import storage
import auth
from scoring import (build_full_score_matrix, score_candidates_for_scientist, DEFAULT_WEIGHTS,
                     skill_breakdown, domain_match_score)
from allocation import allocate, get_unallocated

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "hr-automation-dev-key-change-in-production")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB resume limit

auth.seed_default_hr_admin()


def _base_url():
    return request.url_root.rstrip("/")


# ---------- Auth helpers ----------

def login_required(role):
    def decorator(f):
        @wraps(f)
        def wrapped(*args, **kwargs):
            user = session.get("user")
            if not user or user.get("role") != role:
                flash("Please log in to continue.", "warning")
                return redirect(url_for(f"{role}_login"))
            return f(*args, **kwargs)
        return wrapped
    return decorator


def get_session_user():
    return session.get("user")


# ---------- Public routes ----------

@app.route("/")
def index():
    candidates = storage.load_candidates()
    vacancies = storage.get_open_vacancies()
    allocation = storage.load_allocation()
    return render_template(
        "index.html",
        stats={
            "candidates": len(candidates),
            "openings": len(vacancies),
            "allocated": len(allocation),
        },
        openings=vacancies.head(6).to_dict("records") if not vacancies.empty else [],
    )


@app.route("/resumes/<path:filename>")
def serve_resume(filename):
    return send_from_directory(storage.RESUME_DIR, filename, as_attachment=False)


# ---------- Candidate portal ----------

@app.route("/apply", methods=["GET", "POST"])
def candidate_apply():
    vacancies = storage.get_open_vacancies()
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        mobile = request.form.get("mobile", "").strip()
        email = request.form.get("email", "").strip()
        domain = request.form.get("domain", "")
        skills = request.form.get("skills", "").strip()
        gpa = request.form.get("gpa", "0")
        degree = request.form.get("degree", "").strip()
        project_description = request.form.get("project_description", "").strip()
        vacancy_id = request.form.get("vacancy_id", "")
        resume = request.files.get("resume")

        errors = []
        if not name:
            errors.append("Full name is required.")
        if domain not in storage.DOMAINS:
            errors.append("Please select a valid domain / field.")
        if not re.fullmatch(r"\d{10}", mobile):
            errors.append("A valid 10-digit mobile number is required.")
        if not email or "@" not in email:
            errors.append("A valid email is required.")
        if not skills:
            errors.append("Skills are required.")
        try:
            gpa_val = float(gpa)
            if gpa_val <= 0:
                errors.append("GPA is required.")
        except ValueError:
            errors.append("Invalid GPA.")
            gpa_val = 0
        if not degree:
            errors.append("Degree is required.")
        if not project_description:
            errors.append("Project description is required.")
        if not resume or not resume.filename:
            errors.append("Resume upload is required.")
        if storage.mobile_exists(mobile):
            errors.append("An application with this mobile number already exists.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template(
                "candidate/apply.html",
                domains=storage.DOMAINS,
                vacancies=vacancies.to_dict("records") if not vacancies.empty else [],
                form=request.form,
            )

        resume_path, resume_link = storage.save_resume_file(resume, name, _base_url())
        record = {
            "name": name,
            "mobile": mobile,
            "email": email,
            "domain": domain,
            "skills": skills,
            "gpa": gpa_val,
            "degree": degree,
            "project_description": project_description,
            "resume_path": resume_path,
            "resume_link": resume_link,
            "applied_vacancy_id": vacancy_id or None,
        }
        storage.submit_candidate(record)
        flash("Application submitted successfully! Use your name and mobile to check status.", "success")
        return redirect(url_for("candidate_status"))

    return render_template(
        "candidate/apply.html",
        domains=storage.DOMAINS,
        vacancies=vacancies.to_dict("records") if not vacancies.empty else [],
    )


@app.route("/status", methods=["GET", "POST"])
def candidate_status():
    result = None
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        mobile = request.form.get("mobile", "").strip()
        if not name or not mobile:
            flash("Please enter both name and mobile number.", "danger")
        else:
            match = storage.find_candidate_by_name_mobile(name, mobile)
            if match.empty:
                flash("No application found with that name and mobile number.", "danger")
            else:
                cand = storage.row_to_dict(match.iloc[0])
                allocation = storage.load_allocation()
                alloc_match = allocation[allocation["candidate_id"] == cand["candidate_id"]]
                feedback = storage.load_feedback()
                my_feedback = feedback[feedback["candidate_id"] == cand["candidate_id"]]
                result = {
                    "candidate": cand,
                    "allocated": storage.row_to_dict(alloc_match.iloc[0]) if not alloc_match.empty else None,
                    "rejected": (my_feedback["decision"] == "Rejected").any() if not my_feedback.empty else False,
                    "hr_status": cand.get("hr_status", "Pending"),
                }
    return render_template("candidate/status.html", result=result)


# ---------- Scientist portal ----------

@app.route("/scientist/login", methods=["GET", "POST"])
def scientist_login():
    if session.get("user", {}).get("role") == "scientist":
        return redirect(url_for("scientist_dashboard"))
    if request.method == "POST":
        user = auth.verify_login(
            request.form.get("username", ""),
            request.form.get("password", ""),
            role="scientist",
        )
        if user:
            session["user"] = user
            flash(f"Welcome back, {user['display_name']}!", "success")
            return redirect(url_for("scientist_dashboard"))
        flash("Invalid username or password.", "danger")
    return render_template("scientist/login.html")


@app.route("/scientist/register", methods=["GET", "POST"])
def scientist_register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        password2 = request.form.get("password2", "")
        if not all([name, username, password]):
            flash("All fields are required.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        elif password != password2:
            flash("Passwords do not match.", "danger")
        elif auth.create_user(username, password, "scientist", name):
            session["user"] = storage.get_user(username)
            flash("Account created! Set up your profile and post vacancies.", "success")
            return redirect(url_for("scientist_dashboard"))
        else:
            flash("Username already taken.", "danger")
    return render_template("scientist/register.html")


@app.route("/scientist/logout")
def scientist_logout():
    session.pop("user", None)
    flash("Logged out.", "info")
    return redirect(url_for("index"))


@app.route("/scientist/dashboard")
@login_required("scientist")
def scientist_dashboard():
    user = get_session_user()
    scientist_id = user.get("scientist_id")
    scientists = storage.load_scientists()
    sci_row = None
    if scientist_id and scientist_id in scientists["scientist_id"].values:
        sci_row = storage.row_to_dict(scientists[scientists["scientist_id"] == scientist_id].iloc[0])

    vacancies = storage.get_vacancies_by_scientist(scientist_id) if scientist_id else pd.DataFrame()
    allocation = storage.load_allocation()
    my_allocated = allocation[allocation["scientist_id"] == scientist_id] if scientist_id else pd.DataFrame()

    open_positions = 0
    if not vacancies.empty:
        open_positions = int(pd.to_numeric(
            vacancies.loc[vacancies["status"].astype(str).str.lower() == "open", "positions_open"],
            errors="coerce"
        ).fillna(0).sum())
    return render_template(
        "scientist/dashboard.html",
        user=user,
        profile=sci_row,
        vacancies=vacancies.to_dict("records") if not vacancies.empty else [],
        allocated=my_allocated.to_dict("records") if not my_allocated.empty else [],
        open_positions=open_positions,
        domains=storage.DOMAINS,
    )


@app.route("/scientist/profile", methods=["POST"])
@login_required("scientist")
def scientist_save_profile():
    user = get_session_user()
    record = {
        "scientist_id": user.get("scientist_id"),
        "name": request.form.get("name", "").strip(),
        "department": request.form.get("department", ""),
        "required_skills": request.form.get("required_skills", "").strip(),
        "min_gpa": float(request.form.get("min_gpa", 7.5)),
        "project_area": request.form.get("project_area", "").strip(),
        "capacity": int(request.form.get("capacity", 1)),
    }
    if not record["name"] or not record["required_skills"]:
        flash("Name and required skills are required.", "danger")
        return redirect(url_for("scientist_dashboard"))

    sid = storage.upsert_scientist(record)
    if not user.get("scientist_id"):
        storage.link_scientist_to_user(user["username"], sid)
        session["user"] = storage.get_user(user["username"])
    flash("Profile saved.", "success")
    return redirect(url_for("scientist_dashboard"))


@app.route("/scientist/vacancy", methods=["POST"])
@login_required("scientist")
def scientist_create_vacancy():
    user = get_session_user()
    scientist_id = user.get("scientist_id")
    if not scientist_id:
        flash("Save your profile first.", "warning")
        return redirect(url_for("scientist_dashboard"))

    scientists = storage.load_scientists()
    sci = scientists[scientists["scientist_id"] == scientist_id].iloc[0]
    title = request.form.get("title", "").strip()
    if not title:
        flash("Vacancy title is required.", "danger")
        return redirect(url_for("scientist_dashboard"))

    try:
        min_gpa = float(request.form.get("min_gpa", sci["min_gpa"] or 0))
        positions = int(request.form.get("positions_open", 1))
    except (TypeError, ValueError):
        flash("GPA and positions must be valid numbers.", "danger")
        return redirect(url_for("scientist_dashboard"))
    if not (0 <= min_gpa <= 10) or positions < 1:
        flash("Use a GPA between 0 and 10 and at least 1 open position.", "danger")
        return redirect(url_for("scientist_dashboard"))

    required_skills = request.form.get("required_skills", "").strip()
    mandatory_skills = request.form.get("mandatory_skills", "").strip()
    preferred_skills = request.form.get("preferred_skills", "").strip()
    if not mandatory_skills:
        mandatory_skills = required_skills
    if not required_skills:
        required_skills = mandatory_skills
    if not required_skills:
        flash("At least one required/mandatory skill is required.", "danger")
        return redirect(url_for("scientist_dashboard"))

    department = request.form.get("department", sci["department"])
    if department not in storage.DOMAINS:
        flash("Please select a valid department/domain.", "danger")
        return redirect(url_for("scientist_dashboard"))

    storage.create_vacancy({
        "scientist_id": scientist_id,
        "scientist_name": sci["name"],
        "title": title,
        "department": department,
        "required_skills": required_skills,
        "mandatory_skills": mandatory_skills,
        "preferred_skills": preferred_skills,
        "min_gpa": min_gpa,
        "description": request.form.get("description", "").strip(),
        "positions_open": positions,
        "status": "Open",
    })
    flash(f"Vacancy '{title}' posted successfully.", "success")
    return redirect(url_for("scientist_dashboard"))


@app.route("/scientist/vacancy/<vacancy_id>/edit", methods=["POST"])
@login_required("scientist")
def scientist_edit_vacancy(vacancy_id):
    user = get_session_user()
    vac = storage.get_vacancy(vacancy_id)
    if not vac or vac.get("scientist_id") != user.get("scientist_id"):
        flash("Vacancy not found or access denied.", "danger")
        return redirect(url_for("scientist_dashboard"))

    title = request.form.get("title", "").strip()
    department = request.form.get("department", "").strip()
    required = request.form.get("required_skills", "").strip()
    mandatory = request.form.get("mandatory_skills", "").strip() or required
    preferred = request.form.get("preferred_skills", "").strip()
    description = request.form.get("description", "").strip()
    try:
        min_gpa = float(request.form.get("min_gpa", 0))
        positions = int(request.form.get("positions_open", 1))
    except (TypeError, ValueError):
        flash("GPA and positions must be valid numbers.", "danger")
        return redirect(url_for("scientist_dashboard"))

    if not title or department not in storage.DOMAINS or not required or not mandatory:
        flash("Title, valid department, and required/mandatory skills are required.", "danger")
        return redirect(url_for("scientist_dashboard"))
    if not (0 <= min_gpa <= 10) or positions < 1:
        flash("Use a GPA between 0 and 10 and at least 1 position.", "danger")
        return redirect(url_for("scientist_dashboard"))

    storage.update_vacancy(vacancy_id, {
        "title": title, "department": department, "required_skills": required,
        "mandatory_skills": mandatory, "preferred_skills": preferred,
        "min_gpa": min_gpa, "description": description, "positions_open": positions,
    })
    flash("Vacancy updated.", "success")
    return redirect(url_for("scientist_dashboard"))


@app.route("/scientist/vacancy/<vacancy_id>/close", methods=["POST"])
@login_required("scientist")
def scientist_close_vacancy(vacancy_id):
    user = get_session_user()
    vac = storage.get_vacancy(vacancy_id)
    if vac and vac["scientist_id"] == user.get("scientist_id"):
        storage.update_vacancy(vacancy_id, {"status": "Closed"})
        flash("Vacancy closed.", "info")
    return redirect(url_for("scientist_dashboard"))


@app.route("/scientist/review")
@login_required("scientist")
def scientist_review():
    user = get_session_user()
    scientist_id = user.get("scientist_id")
    if not scientist_id:
        flash("Save your profile first.", "warning")
        return redirect(url_for("scientist_dashboard"))

    scientists = storage.load_scientists()
    sci_row = scientists[scientists["scientist_id"] == scientist_id].iloc[0]
    candidates = storage.load_candidates()
    allocation = storage.load_allocation()

    # Scientists only ever see candidates HR has assigned to them — never the
    # full applicant pool. This is enforced here at the data layer (not just
    # hidden in the UI): we start from the Allocation sheet, not Candidates.
    # NOTE: Scientists have view-only access. HR makes all approve/reject and
    # allocation decisions; the scientist portal never records a decision.
    my_allocation = allocation[allocation["scientist_id"] == scientist_id] if not allocation.empty else allocation
    my_candidate_ids = set(my_allocation["candidate_id"]) if not my_allocation.empty else set()

    # ---- Filters: let the scientist quickly narrow down their assigned students ----
    search = request.args.get("search", "").strip()
    min_gpa = float(request.args.get("min_gpa", 0) or 0)
    min_score = float(request.args.get("min_score", 0) or 0)
    sort_by = request.args.get("sort", "score")

    scored = []
    if my_candidate_ids and not candidates.empty:
        assigned_candidates = candidates[candidates["candidate_id"].isin(my_candidate_ids)]
        ranked = score_candidates_for_scientist(assigned_candidates, sci_row, enforce_domain_gate=False)
        for _, row in ranked.iterrows():
            scored.append(row.to_dict())

    total_assigned = len(scored)

    # Apply filters
    if search:
        s = search.lower()
        scored = [c for c in scored if s in str(c.get("name", "")).lower()
                  or s in str(c.get("skills", "")).lower()]
    if min_gpa:
        scored = [c for c in scored if float(c.get("gpa") or 0) >= min_gpa]
    if min_score:
        scored = [c for c in scored if float(c.get("final_score") or 0) * 100 >= min_score]

    # Sort
    if sort_by == "name":
        scored.sort(key=lambda c: str(c.get("name", "")).lower())
    elif sort_by == "gpa":
        scored.sort(key=lambda c: float(c.get("gpa") or 0), reverse=True)
    else:
        scored.sort(key=lambda c: float(c.get("final_score") or 0), reverse=True)

    return render_template(
        "scientist/review.html",
        user=user,
        scientist=sci_row.to_dict(),
        candidates=scored,
        total_in_domain=total_assigned,
        filters={
            "search": search,
            "min_gpa": min_gpa, "min_score": min_score, "sort": sort_by,
        },
    )

# NOTE: There is intentionally no approve/reject route for scientists.
# Scientists have read-only access to candidates HR has assigned to them.
# All approve/reject and allocation decisions are made by HR only
# (see the hr_approve_candidate / hr_reject_candidate / hr_assign_candidate
# routes below).


@app.route("/scientist/assigned")
@login_required("scientist")
def scientist_assigned():
    user = get_session_user()
    scientist_id = user.get("scientist_id")
    allocation = storage.load_allocation()
    candidates = storage.load_candidates()
    mine = allocation[allocation["scientist_id"] == scientist_id] if scientist_id else pd.DataFrame()

    assigned = []
    for _, row in mine.iterrows():
        cand = candidates[candidates["candidate_id"] == row["candidate_id"]]
        assigned.append({
            **row.to_dict(),
            "candidate": storage.row_to_dict(cand.iloc[0]) if not cand.empty else {},
        })

    return render_template("scientist/assigned.html", user=user, assigned=assigned)


# ---------- HR portal ----------

@app.route("/hr/login", methods=["GET", "POST"])
def hr_login():
    if session.get("user", {}).get("role") == "hr":
        return redirect(url_for("hr_easy_review"))
    if request.method == "POST":
        user = auth.verify_login(
            request.form.get("username", ""),
            request.form.get("password", ""),
            role="hr",
        )
        if user:
            session["user"] = user
            flash(f"Welcome, {user['display_name']}!", "success")
            # Land HR straight on the simple "Review Applications" worklist —
            # this is the page they'll use for day-to-day work.
            return redirect(url_for("hr_easy_review"))
        flash("Invalid username or password.", "danger")
    return render_template("hr/login.html", default_user=auth.DEFAULT_HR_USERNAME)


@app.route("/hr/logout")
def hr_logout():
    session.pop("user", None)
    flash("Logged out.", "info")
    return redirect(url_for("index"))


@app.route("/hr/review")
@login_required("hr")
def hr_easy_review():
    """A single, simple worklist for HR: every candidate who still needs a
    decision, in one place, with big Approve / Reject / Allot-to-scientist
    actions. No filters, no ranking modes, no jargon — built for a
    non-technical HR user doing this day to day. The full "AI Rank & Assign"
    page still exists for anyone who wants the advanced filters."""
    candidates = storage.load_candidates()
    scientists = storage.load_scientists()
    allocation = storage.load_allocation()
    weights = _get_weights()

    pending_list = []
    if not candidates.empty:
        allocated_ids = set(allocation["candidate_id"]) if not allocation.empty else set()
        needs_attention = candidates[
            (~candidates["candidate_id"].isin(allocated_ids))
            & (candidates["hr_status"].astype(str) != "Rejected")
        ].copy()

        # Work out, for each candidate, which onboarded scientists are a
        # genuine fit (same domain + candidate meets that scientist's
        # required skills) so HR is only ever offered valid choices.
        for _, row in needs_attention.iterrows():
            cand = storage.row_to_dict(row)
            good_matches = []
            if not scientists.empty:
                same_domain = scientists[scientists["department"] == cand.get("domain")]
                for _, sci in same_domain.iterrows():
                    bd = skill_breakdown(cand.get("skills", ""), sci.get("required_skills", ""))
                    if bd["mandatory_score"] >= 1.0:
                        good_matches.append({
                            "scientist_id": sci["scientist_id"],
                            "name": sci["name"],
                        })
            cand["matching_scientists"] = good_matches
            cand["is_approved"] = str(cand.get("hr_status", "")) not in ("Applied", "Pending", "", "nan")
            pending_list.append(cand)

        # Best-match hint (purely informational) using the existing scoring engine.
        if not scientists.empty and pending_list:
            matrix = build_full_score_matrix(needs_attention, scientists, weights, enforce_domain_gate=True)
            if not matrix.empty:
                best_per_candidate = (
                    matrix.sort_values("final_score", ascending=False)
                    .drop_duplicates("candidate_id")
                    .set_index("candidate_id")
                )
                for cand in pending_list:
                    if cand["candidate_id"] in best_per_candidate.index:
                        b = best_per_candidate.loc[cand["candidate_id"]]
                        if float(b["final_score"]) > 0:
                            cand["suggested_scientist"] = b["scientist_name"]
                            cand["suggested_score"] = round(float(b["final_score"]) * 100)

        pending_list.sort(key=lambda c: str(c.get("submitted_at", "")), reverse=True)

    return render_template(
        "hr/easy_review.html",
        user=get_session_user(),
        candidates=pending_list,
        total_pending=len(pending_list),
    )


@app.route("/hr/dashboard")
@login_required("hr")
def hr_dashboard():
    candidates = storage.load_candidates()
    scientists = storage.load_scientists()
    vacancies = storage.load_vacancies()
    allocation = storage.load_allocation()
    feedback = storage.load_feedback()

    statuses = candidates["hr_status"].astype(str) if not candidates.empty else pd.Series(dtype=str)
    open_vacancies = vacancies[vacancies["status"].astype(str).str.lower() == "open"] if not vacancies.empty else pd.DataFrame()
    total_positions = int(pd.to_numeric(open_vacancies.get("positions_open", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if not open_vacancies.empty else 0
    scientist_capacity = int(pd.to_numeric(scientists.get("capacity", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if not scientists.empty else 0

    # Score summary uses persisted/current candidate scoring only when a vacancy is selected;
    # this avoids inventing a profile score unrelated to organisational requirements.
    avg_score = 0.0
    if not allocation.empty and "final_score" in allocation.columns:
        avg_score = float(pd.to_numeric(allocation["final_score"], errors="coerce").fillna(0).mean()) * 100 if len(allocation) else 0.0

    return render_template(
        "hr/dashboard.html",
        user=get_session_user(),
        stats={
            "candidates": len(candidates),
            "scientists": len(scientists),
            "vacancies": len(open_vacancies),
            "allocated": len(allocation),
            "pending": int((statuses == "Pending").sum()) + int((statuses == "Applied").sum()),
            "eligible": int((statuses == "Eligible").sum()),
            "shortlisted": int((statuses == "AI Shortlisted").sum()),
            "approved": int((statuses == "Approved").sum()) + int((statuses == "HR Approved").sum()),
            "unallocated": int((statuses == "Unallocated").sum()),
            "rejected": int((statuses == "Rejected").sum()),
            "open_positions": total_positions,
            "scientist_capacity": scientist_capacity,
            "avg_score": avg_score,
            "feedback_count": len(feedback),
        },
    )


@app.route("/hr/candidates")
@login_required("hr")
def hr_candidates():
    candidates = storage.load_candidates()
    weights = _get_weights()
    rank_mode = request.args.get("rank", "profile")
    vacancy_id = request.args.get("vacancy_id", "")
    domain_filter = request.args.getlist("domain")
    min_gpa = float(request.args.get("min_gpa", 0) or 0)
    min_score = float(request.args.get("min_score", 0) or 0)
    skill = request.args.get("skill", "")
    name_search = request.args.get("name", "").strip()
    status_filter = request.args.get("status", "all")
    shortlist_only = request.args.get("shortlist", "0") == "1"

    filtered = candidates.copy()
    if not filtered.empty:
        if domain_filter:
            filtered = filtered[filtered["domain"].isin(domain_filter)]
        if min_gpa:
            filtered = filtered[pd.to_numeric(filtered["gpa"], errors="coerce").fillna(0) >= min_gpa]
        if skill.strip():
            filtered = filtered[filtered["skills"].fillna("").str.contains(skill.strip(), case=False, na=False)]
        if name_search:
            filtered = filtered[filtered["name"].fillna("").str.contains(name_search, case=False, na=False)]
        if status_filter != "all" and "hr_status" in filtered.columns:
            filtered = filtered[filtered["hr_status"].astype(str).str.lower() == status_filter.lower()]

    ranked = []
    target_vacancy = storage.get_vacancy(vacancy_id) if vacancy_id else None

    if rank_mode == "vacancy" and target_vacancy:
        # Build a requirement row from the actual vacancy so required/mandatory/
        # preferred skills and project description influence relevance.
        sci_row = pd.Series({
            "scientist_id": target_vacancy["scientist_id"],
            "name": target_vacancy["scientist_name"],
            "department": target_vacancy["department"],
            "required_skills": target_vacancy.get("required_skills", ""),
            "mandatory_skills": target_vacancy.get("mandatory_skills", "") or target_vacancy.get("required_skills", ""),
            "preferred_skills": target_vacancy.get("preferred_skills", ""),
            "min_gpa": target_vacancy.get("min_gpa", 0),
            "project_area": " ".join([
                str(target_vacancy.get("title", "")),
                str(target_vacancy.get("description", "")),
                str(target_vacancy.get("department", "")),
                str(target_vacancy.get("required_skills", "")),
                str(target_vacancy.get("mandatory_skills", "")),
                str(target_vacancy.get("preferred_skills", "")),
            ]),
            "project_title": target_vacancy.get("title", ""),
            "description": target_vacancy.get("description", ""),
        })
        if not filtered.empty:
            filtered = score_candidates_for_scientist(filtered, sci_row, weights)
    elif rank_mode == "scientist":
        sci_id = request.args.get("scientist_id", "")
        scientists = storage.load_scientists()
        if sci_id and sci_id in scientists["scientist_id"].values and not filtered.empty:
            sci_row = scientists[scientists["scientist_id"] == sci_id].iloc[0]
            filtered = score_candidates_for_scientist(filtered, sci_row, weights)
    elif not filtered.empty:
        # Keep the existing profile ranking concept, but do not call it an
        # organisational AI shortlist because it has no target requirements.
        filtered = filtered.copy()
        filtered["final_score"] = (
            (pd.to_numeric(filtered["gpa"], errors="coerce").fillna(0) / 10.0) * 0.6
            + filtered["skills"].fillna("").apply(lambda s: len([x for x in str(s).split(",") if x.strip()])).clip(upper=8) / 8.0 * 0.4
        ).round(4)

    if min_score and not filtered.empty and "final_score" in filtered.columns:
        filtered = filtered[pd.to_numeric(filtered["final_score"], errors="coerce").fillna(0) * 100 >= min_score]

    allocation = storage.load_allocation()
    feedback = storage.load_feedback()

    if not filtered.empty:
        for _, row in filtered.iterrows():
            row_dict = row.to_dict()
            if target_vacancy:
                bd = skill_breakdown(
                    row.get("skills", ""),
                    target_vacancy.get("mandatory_skills", "") or target_vacancy.get("required_skills", ""),
                    target_vacancy.get("preferred_skills", ""),
                )
                row_dict.update({
                    "mandatory_matches": ", ".join(bd["mandatory_matches"]),
                    "preferred_matches": ", ".join(bd["preferred_matches"]),
                    "missing_mandatory": ", ".join(bd["missing_mandatory"]),
                    "missing_preferred": ", ".join(bd["missing_preferred"]),
                    "eligible": domain_match_score(row.get("domain", ""), target_vacancy.get("department", "")) == 1.0
                                and bd["mandatory_score"] >= 1.0,
                    "target_vacancy": target_vacancy,
                    "match_explanation": (
                        f"Domain matched; {len(bd['mandatory_matches'])}/{bd['mandatory_count']} "
                        f"mandatory skills matched; {len(bd['preferred_matches'])}/{bd['preferred_count']} "
                        f"preferred skills matched; GPA contributes {float(row.get('academic_score', 0))*100:.0f}%; "
                        f"project relevance is {float(row.get('project_score', 0))*100:.0f}%."
                    ),
                })
            else:
                row_dict.setdefault("eligible", True)

            alloc = allocation[allocation["candidate_id"] == row["candidate_id"]]
            hr_rej = (
                not feedback.empty and
                ((feedback["scientist_id"] == storage.HR_FEEDBACK_ID)
                 & (feedback["candidate_id"] == row["candidate_id"])
                 & (feedback["decision"] == "Rejected")).any()
            )
            row_dict["allocation"] = storage.row_to_dict(alloc.iloc[0]) if not alloc.empty else None
            row_dict["hr_rejected"] = hr_rej
            ranked.append(row_dict)

    # Explicit shortlist: only meaningful against an organisational vacancy.
    shortlist_threshold = _get_shortlist_threshold()
    shortlist_top_n = _get_shortlist_top_n()
    if shortlist_only or request.args.get("rank") == "shortlist":
        if target_vacancy and ranked:
            eligible_all = [c for c in ranked if c.get("eligible")]
            for c in eligible_all:
                storage.update_candidate_hr_status(c["candidate_id"], "Eligible")
            eligible_ranked = [
                c for c in eligible_all
                if float(c.get("final_score") or 0) * 100 >= shortlist_threshold
            ]
            eligible_ranked.sort(key=lambda c: float(c.get("final_score") or 0), reverse=True)
            ranked = eligible_ranked[:shortlist_top_n]
            shortlisted_ids = {c["candidate_id"] for c in ranked}
            for c in ranked:
                storage.update_candidate_hr_status(c["candidate_id"], "AI Shortlisted")
        else:
            ranked = []

    vacancies = storage.get_open_vacancies()
    scientists = storage.load_scientists()

    return render_template(
        "hr/candidates.html",
        user=get_session_user(),
        candidates=ranked,
        domains=storage.DOMAINS,
        vacancies=vacancies.to_dict("records") if not vacancies.empty else [],
        scientists=scientists.to_dict("records") if not scientists.empty else [],
        filters={"domain": domain_filter, "min_gpa": min_gpa, "skill": skill, "rank": rank_mode,
                 "vacancy_id": vacancy_id, "scientist_id": request.args.get("scientist_id", ""),
                 "name": name_search, "status": status_filter, "shortlist": shortlist_only},
        weights=weights,
        shortlist_threshold=shortlist_threshold,
        shortlist_top_n=shortlist_top_n,
        target_vacancy=target_vacancy,
    )


@app.route("/hr/shortlist")
@login_required("hr")
def hr_shortlist():
    vacancy_id = request.args.get("vacancy_id", "")
    vacancies = storage.get_open_vacancies()
    if not vacancy_id and not vacancies.empty:
        vacancy_id = str(vacancies.iloc[0]["vacancy_id"])
    if vacancy_id:
        return redirect(url_for("hr_candidates", rank="vacancy", vacancy_id=vacancy_id, shortlist="1"))
    return redirect(url_for("hr_candidates", shortlist="1"))


@app.route("/hr/scientists", methods=["GET", "POST"])
@login_required("hr")
def hr_scientists():
    # Sensible internal defaults for fields HR doesn't need to fill in when
    # just onboarding a scientist — the scientist can refine these later
    # from their own profile page (min GPA cutoff, capacity, project area).
    DEFAULT_MIN_GPA = 0.0
    DEFAULT_CAPACITY = 1
    DEFAULT_PROJECT_AREA = ""

    if request.method == "POST":
        action = request.form.get("action")

        if action == "add_manual":
            name = request.form.get("name", "").strip()
            department = request.form.get("department", "")
            required_skills = request.form.get("required_skills", "").strip()
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")

            errors = []
            if not name:
                errors.append("Scientist name is required.")
            if department not in storage.DOMAINS:
                errors.append("Please select a valid department.")
            if not required_skills:
                errors.append("Required skills are required.")
            if username and storage.username_taken(username):
                errors.append(f"Username '{username}' is already taken.")
            if username and len(password) < 6:
                errors.append("Password must be at least 6 characters when creating a login.")

            if errors:
                for e in errors:
                    flash(e, "danger")
            else:
                sid = storage.upsert_scientist({
                    "name": name, "department": department, "required_skills": required_skills,
                    "min_gpa": DEFAULT_MIN_GPA, "project_area": DEFAULT_PROJECT_AREA,
                    "capacity": DEFAULT_CAPACITY,
                })
                if username:
                    auth.create_user(username, password, "scientist", name, scientist_id=sid)
                    flash(f"Scientist '{name}' added with login username '{username}'.", "success")
                else:
                    flash(f"Scientist '{name}' added ({sid}). You can add a login for them anytime "
                          f"from this page, or they can register their own from the Scientist Portal.", "success")
            return redirect(url_for("hr_scientists"))

        elif action == "upload_file":
            file = request.files.get("scientists_file")
            if not file or not file.filename:
                flash("Please choose a .xlsx or .csv file to upload.", "danger")
                return redirect(url_for("hr_scientists"))
            try:
                if file.filename.lower().endswith(".csv"):
                    up_df = pd.read_csv(file)
                else:
                    up_df = pd.read_excel(file)
            except Exception:
                flash("Could not read that file. Please upload a valid .xlsx or .csv file.", "danger")
                return redirect(url_for("hr_scientists"))

            up_df.columns = [str(c).strip().lower().replace(" ", "_") for c in up_df.columns]
            required_cols = {"name", "department", "required_skills"}
            missing = required_cols - set(up_df.columns)
            if missing:
                flash(f"Uploaded file is missing required column(s): {', '.join(sorted(missing))}. "
                      f"Expected columns: name, department, required_skills, and optionally "
                      f"username, password.", "danger")
                return redirect(url_for("hr_scientists"))

            added, skipped, logins_created = 0, 0, 0
            for _, r in up_df.iterrows():
                name = str(r.get("name", "")).strip()
                department = str(r.get("department", "")).strip()
                required_skills = str(r.get("required_skills", "")).strip()
                if not name or not department or not required_skills or name == "nan":
                    skipped += 1
                    continue

                sid = storage.upsert_scientist({
                    "name": name, "department": department, "required_skills": required_skills,
                    "min_gpa": DEFAULT_MIN_GPA, "project_area": DEFAULT_PROJECT_AREA,
                    "capacity": DEFAULT_CAPACITY,
                })
                added += 1

                username = str(r.get("username", "")).strip() if pd.notna(r.get("username", None)) else ""
                password = str(r.get("password", "")).strip() if pd.notna(r.get("password", None)) else ""
                if username and password and not storage.username_taken(username) and len(password) >= 6:
                    if auth.create_user(username, password, "scientist", name, scientist_id=sid):
                        logins_created += 1

            msg = f"Bulk upload complete — {added} scientist(s) added/updated"
            if logins_created:
                msg += f", {logins_created} login account(s) created"
            if skipped:
                msg += f", {skipped} row(s) skipped (missing name/department/skills)"
            flash(msg + ".", "success" if added else "warning")
            return redirect(url_for("hr_scientists"))

    scientists = storage.load_scientists()
    vacancies = storage.load_vacancies()
    allocation = storage.load_allocation()
    candidates = storage.load_candidates()
    feedback = storage.load_feedback()

    rows = []
    if not scientists.empty:
        for _, s in scientists.iterrows():
            sid = s["scientist_id"]
            open_vacancies = len(vacancies[(vacancies["scientist_id"] == sid) & (vacancies["status"] == "Open")]) if not vacancies.empty else 0

            interns = []
            my_alloc = allocation[allocation["scientist_id"] == sid] if not allocation.empty else allocation
            for _, a in my_alloc.iterrows():
                cand = candidates[candidates["candidate_id"] == a["candidate_id"]]
                fb = feedback[(feedback["scientist_id"] == sid) & (feedback["candidate_id"] == a["candidate_id"])] if not feedback.empty else feedback
                interns.append({
                    "candidate_id": a["candidate_id"],
                    "name": cand.iloc[0]["name"] if not cand.empty else a.get("candidate_name", a["candidate_id"]),
                    "domain": cand.iloc[0]["domain"] if not cand.empty else "",
                    "gpa": cand.iloc[0]["gpa"] if not cand.empty else "",
                    "position_title": a.get("position_title", ""),
                    "decision": fb.iloc[0]["decision"] if not fb.empty else "Pending",
                })

            rows.append({
                **s.to_dict(),
                "has_login": storage.scientist_has_login(sid),
                "open_vacancies": open_vacancies,
                "interns": interns,
                "intern_count": len(interns),
            })

    return render_template(
        "hr/scientists.html",
        user=get_session_user(),
        scientists=rows,
        domains=storage.DOMAINS,
        total_interns=len(allocation) if not allocation.empty else 0,
    )


@app.route("/hr/candidate/<candidate_id>/approve", methods=["POST"])
@login_required("hr")
def hr_approve_candidate(candidate_id):
    storage.update_candidate_hr_status(candidate_id, "HR Approved")
    flash("Candidate approved by HR.", "success")
    return redirect(request.referrer or url_for("hr_candidates"))


@app.route("/hr/candidate/<candidate_id>/reject", methods=["POST"])
@login_required("hr")
def hr_reject_candidate(candidate_id):
    storage.update_candidate_hr_status(candidate_id, "Rejected")
    storage.record_feedback(storage.HR_FEEDBACK_ID, candidate_id, "Rejected")
    storage.remove_allocation(candidate_id)
    flash("Candidate rejected.", "warning")
    return redirect(request.referrer or url_for("hr_candidates"))


@app.route("/hr/candidate/<candidate_id>/assign", methods=["POST"])
@login_required("hr")
def hr_assign_candidate(candidate_id):
    vacancy_id = request.form.get("vacancy_id")
    scientist_id = request.form.get("scientist_id")

    candidates = storage.load_candidates()
    cand = candidates[candidates["candidate_id"] == candidate_id]
    if cand.empty:
        flash("Candidate not found.", "danger")
        return redirect(request.referrer or url_for("hr_candidates"))

    cand_row = cand.iloc[0]
    weights = _get_weights()

    if vacancy_id:
        vac = storage.get_vacancy(vacancy_id)
        if not vac:
            flash("Vacancy not found.", "danger")
            return redirect(request.referrer or url_for("hr_candidates"))
        if domain_match_score(cand_row["domain"], vac["department"]) < 1.0:
            flash("Domain mismatch — candidate cannot be assigned to this vacancy.", "danger")
            return redirect(request.referrer or url_for("hr_candidates"))
        vacancy_required = vac.get("mandatory_skills", "") or vac.get("required_skills", "")
        bd = skill_breakdown(cand_row.get("skills", ""), vacancy_required, vac.get("preferred_skills", ""))
        if bd["mandatory_score"] < 1.0:
            flash("Candidate does not satisfy all mandatory skills for this vacancy.", "danger")
            return redirect(request.referrer or url_for("hr_candidates"))
        try:
            open_positions = int(vac.get("positions_open", 0) or 0)
        except (TypeError, ValueError):
            open_positions = 0
        allocation = storage.load_allocation()
        already_filled = len(allocation[allocation["vacancy_id"].astype(str) == str(vacancy_id)]) if not allocation.empty else 0
        if open_positions <= already_filled:
            flash("This vacancy has no remaining open positions.", "warning")
            return redirect(request.referrer or url_for("hr_candidates"))
        sci_row = pd.Series({
            "scientist_id": vac["scientist_id"],
            "name": vac["scientist_name"],
            "department": vac["department"],
            "required_skills": vac.get("required_skills", ""),
            "mandatory_skills": vac.get("mandatory_skills", ""),
            "preferred_skills": vac.get("preferred_skills", ""),
            "min_gpa": vac.get("min_gpa", 0),
            "project_area": " ".join([str(vac.get("title", "")), str(vac.get("description", "")),
                                     str(vac.get("department", "")), str(vac.get("required_skills", "")),
                                     str(vac.get("mandatory_skills", "")), str(vac.get("preferred_skills", ""))]),
            "project_title": vac.get("title", ""),
            "description": vac.get("description", ""),
        })
        position_title = vac["title"]
        target_sid = vac["scientist_id"]
        target_name = vac["scientist_name"]
        dept = vac["department"]
    elif scientist_id:
        scientists = storage.load_scientists()
        sci = scientists[scientists["scientist_id"] == scientist_id]
        if sci.empty:
            flash("Scientist not found.", "danger")
            return redirect(request.referrer or url_for("hr_candidates"))
        sci_row = sci.iloc[0]
        if domain_match_score(cand_row["domain"], sci_row["department"]) < 1.0:
            flash("Domain mismatch.", "danger")
            return redirect(request.referrer or url_for("hr_candidates"))
        bd = skill_breakdown(cand_row.get("skills", ""), sci_row.get("required_skills", ""))
        if bd["mandatory_score"] < 1.0:
            flash("Candidate does not satisfy the scientist's required skills.", "danger")
            return redirect(request.referrer or url_for("hr_candidates"))
        position_title = sci_row.get("project_area", "Intern")
        target_sid = sci_row["scientist_id"]
        target_name = sci_row["name"]
        dept = sci_row["department"]
        vacancy_id = None
    else:
        flash("Select a vacancy or scientist.", "danger")
        return redirect(request.referrer or url_for("hr_candidates"))

    score_row = score_candidates_for_scientist(
        candidates[candidates["candidate_id"] == candidate_id],
        sci_row, weights, enforce_domain_gate=False,
    ).iloc[0]

    # For direct scientist assignment, surface the best AI recommendation
    # without blocking HR's manual decision.
    if not vacancy_id:
        all_scientists = storage.load_scientists()
        if not all_scientists.empty:
            matrix = build_full_score_matrix(
                candidates[candidates["candidate_id"] == candidate_id],
                all_scientists, weights, enforce_domain_gate=True
            )
            if not matrix.empty:
                best = matrix.sort_values("final_score", ascending=False).iloc[0]
                if str(best["scientist_id"]) != str(target_sid):
                    flash(
                        f"AI recommended {best['scientist_name']} "
                        f"({float(best['final_score'])*100:.1f}% match); "
                        f"you selected {target_name} ({float(score_row['final_score'])*100:.1f}% match).",
                        "warning",
                    )

    storage.upsert_allocation_record({
        "candidate_id": candidate_id,
        "candidate_name": cand_row["name"],
        "scientist_id": target_sid,
        "scientist_name": target_name,
        "vacancy_id": vacancy_id or "",
        "position_title": position_title,
        "department": dept,
        "final_score": float(score_row["final_score"]),
        "allocation_type": "Manual",
        "allotted_by_hr": get_session_user().get("display_name", ""),
    })
    storage.update_candidate_hr_status(candidate_id, "Allocated")
    flash(f"{cand_row['name']} assigned to {target_name} — {position_title}.", "success")
    return redirect(request.referrer or url_for("hr_candidates"))


@app.route("/hr/candidate/<candidate_id>/unassign", methods=["POST"])
@login_required("hr")
def hr_unassign_candidate(candidate_id):
    storage.remove_allocation(candidate_id)
    storage.update_candidate_hr_status(candidate_id, "Unallocated")
    flash("Allocation removed; candidate is now marked Unallocated.", "info")
    return redirect(url_for("hr_candidates"))


@app.route("/hr/auto-allocate", methods=["GET", "POST"])
@login_required("hr")
def hr_auto_allocate():
    candidates = storage.load_candidates()
    scientists = storage.load_scientists()
    feedback = storage.load_feedback()
    weights = _get_weights()
    enforce_domain = session.get("enforce_domain", True)
    result = storage.load_allocation()

    if request.method == "POST":
        enforce_domain = request.form.get("enforce_domain") == "on"
        session["enforce_domain"] = enforce_domain
        if candidates.empty or scientists.empty:
            flash("Need candidates and scientists to run allocation.", "warning")
        else:
            open_vacancies = storage.get_open_vacancies()
            scoring_scientists = scientists.copy()
            # Keep one scientist slot per existing scientist/capacity, but let
            # the scoring context include that scientist's active vacancy
            # requirements. This makes project/skill relevance vacancy-aware
            # without replacing the existing Hungarian allocator.
            if not open_vacancies.empty:
                for idx, sci in scoring_scientists.iterrows():
                    my_v = open_vacancies[open_vacancies["scientist_id"] == sci["scientist_id"]]
                    if not my_v.empty:
                        req = []
                        mand = []
                        pref = []
                        descriptions = []
                        gpas = []
                        for _, v in my_v.iterrows():
                            req.append(str(v.get("required_skills", "") or ""))
                            mand.append(str(v.get("mandatory_skills", "") or v.get("required_skills", "") or ""))
                            pref.append(str(v.get("preferred_skills", "") or ""))
                            descriptions.append(" ".join(str(v.get(k, "") or "") for k in ("title", "description", "department")))
                            try:
                                gpas.append(float(v.get("min_gpa", 0) or 0))
                            except (TypeError, ValueError):
                                pass
                        scoring_scientists.at[idx, "required_skills"] = ", ".join(x for x in req if x)
                        scoring_scientists.at[idx, "mandatory_skills"] = ", ".join(x for x in mand if x)
                        scoring_scientists.at[idx, "preferred_skills"] = ", ".join(x for x in pref if x)
                        scoring_scientists.at[idx, "project_area"] = " ".join(descriptions)
                        if gpas:
                            scoring_scientists.at[idx, "min_gpa"] = min(gpas)

            score_matrix = build_full_score_matrix(candidates, scoring_scientists, weights, enforce_domain)
            result = allocate(score_matrix, candidates, scientists, feedback=feedback,
                              enforce_domain_gate=enforce_domain, vacancies=open_vacancies)
            if not result.empty:
                # Attach the component scores used for the recommendation so HR
                # can see an explainable local decision, while keeping the
                # existing Allocation sheet schema unchanged.
                details = []
                for _, ar in result.iterrows():
                    match = score_matrix[
                        (score_matrix["candidate_id"] == ar["candidate_id"]) &
                        (score_matrix["scientist_id"] == ar["scientist_id"])
                    ]
                    d = match.iloc[0].to_dict() if not match.empty else {}
                    details.append({
                        "domain_score": d.get("domain_score", 0),
                        "skill_score": d.get("skill_score", 0),
                        "academic_score": d.get("academic_score", 0),
                        "project_score": d.get("project_score", 0),
                    })
                detail_df = pd.DataFrame(details, index=result.index)
                for col in detail_df.columns:
                    result[col] = detail_df[col]
                result["allocation_type"] = "Auto"
                result["vacancy_id"] = result.get("vacancy_id", "")
                result["position_title"] = result.get("position_title", result["department"])
                result["allotted_by_hr"] = get_session_user().get("display_name", "")
            storage.save_allocation(result)
            for cid in result["candidate_id"]:
                storage.update_candidate_hr_status(cid, "Allocated")
            flash(f"Auto-allocation complete — {len(result)} candidates assigned.", "success")

    unallocated = get_unallocated(candidates, result) if not result.empty else candidates

    return render_template(
        "hr/auto_allocate.html",
        user=get_session_user(),
        result=result.to_dict("records") if not result.empty else [],
        unallocated=unallocated.to_dict("records") if not unallocated.empty else [],
        enforce_domain=enforce_domain,
        weights=weights,
    )



@app.route("/hr/settings", methods=["GET", "POST"])
@login_required("hr")
def hr_settings():
    user = get_session_user()
    if request.method == "POST":
        action = request.form.get("action")
        if action == "change_password":
            cur = request.form.get("current_password", "")
            new = request.form.get("new_password", "")
            new2 = request.form.get("confirm_password", "")
            if not auth.verify_login(user["username"], cur, "hr"):
                flash("Current password incorrect.", "danger")
            elif len(new) < 6:
                flash("New password must be at least 6 characters.", "danger")
            elif new != new2:
                flash("Passwords do not match.", "danger")
            else:
                auth.change_password(user["username"], new)
                flash("Password updated.", "success")
        elif action == "add_hr":
            name = request.form.get("name", "").strip()
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if auth.create_user(username, password, "hr", name):
                flash(f"HR account '{username}' created.", "success")
            else:
                flash("Could not create account — username may be taken.", "danger")
        elif action == "weights":
            vals = {
                "domain": float(request.form.get("w_domain", 0.15)),
                "skill": float(request.form.get("w_skill", 0.40)),
                "academic": float(request.form.get("w_academic", 0.15)),
                "project": float(request.form.get("w_project", 0.30)),
            }
            if any(v < 0 or v > 1 for v in vals.values()) or sum(vals.values()) <= 0:
                flash("Weights must be between 0 and 1 and at least one must be greater than zero.", "danger")
            else:
                session["weights"] = vals
                flash("AI ranking weights updated.", "success")
        elif action == "shortlist":
            try:
                threshold = float(request.form.get("shortlist_threshold", 70))
                top_n = int(request.form.get("shortlist_top_n", 20))
            except (TypeError, ValueError):
                threshold, top_n = -1, 0
            if not (0 <= threshold <= 100) or top_n < 1:
                flash("Shortlist threshold must be 0–100 and Top-N must be at least 1.", "danger")
            else:
                session["shortlist_threshold"] = threshold
                session["shortlist_top_n"] = top_n
                flash("AI shortlist settings updated.", "success")
    return render_template("hr/settings.html", user=user, weights=_get_weights(), shortlist_threshold=_get_shortlist_threshold(), shortlist_top_n=_get_shortlist_top_n())


@app.route("/hr/download-db")
@login_required("hr")
def hr_download_db():
    return send_from_directory(
        storage.DATA_DIR, "hr_database.xlsx",
        as_attachment=True, download_name="hr_database.xlsx",
    )


def _get_shortlist_threshold():
    try:
        return float(session.get("shortlist_threshold", 70))
    except (TypeError, ValueError):
        return 70.0


def _get_shortlist_top_n():
    try:
        return max(1, int(session.get("shortlist_top_n", 20)))
    except (TypeError, ValueError):
        return 20


def _get_weights():
    w = session.get("weights", DEFAULT_WEIGHTS.copy())
    total = sum(w.values()) or 1.0
    return {k: v / total for k, v in w.items()}


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
