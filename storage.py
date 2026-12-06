"""
storage.py
----------
Shared data-access layer used by all three dashboards (Candidate, Scientist,
HR) so they read and write the SAME underlying data — this is what "joins"
their work together.

Everything lives in ONE Excel workbook (data/hr_database.xlsx) with five
sheets, per DRDO's requirement to keep the data store in Excel:

    Candidates  <- Candidate Portal writes new applications here (public form)
    Scientists  <- Scientist Portal writes requirements here (incl. department)
    Users       <- login accounts for the HR Dashboard and Scientist Portal
    Feedback    <- HR's direct reject decisions (scientists are view-only and
                   never write to this sheet; all approve/reject/allocation
                   decisions are made by HR)
    Allocation  <- HR Dashboard writes allocations here (auto or manual)

Uploaded resumes are stored as files under data/resumes/, with only the
relative filename recorded in the Candidates sheet (Excel cells can't hold
binary files).

Every read/write goes through this module so the storage engine (Excel ->
SQL, etc.) can be swapped later in one place. A tiny stdlib-only file lock
(no external dependency, since this environment has no internet access to
install one) prevents two concurrent writes from corrupting the workbook.
"""

import os
import time
import contextlib
import pandas as pd
from datetime import datetime

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESUME_DIR = os.path.join(DATA_DIR, "resumes")
DB_PATH = os.path.join(DATA_DIR, "hr_database.xlsx")
LOCK_PATH = DB_PATH + ".lock"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESUME_DIR, exist_ok=True)

CANDIDATE_COLS = ["candidate_id", "name", "mobile", "email", "domain", "skills", "gpa",
                   "degree", "project_description", "resume_path", "resume_link", "submitted_at",
                   "hr_status"]
SCIENTIST_COLS = ["scientist_id", "name", "department", "required_skills",
                   "min_gpa", "project_area", "capacity"]
VACANCY_COLS = ["vacancy_id", "scientist_id", "scientist_name", "title", "department",
                "required_skills", "mandatory_skills", "preferred_skills", "min_gpa", "description",
                "positions_open", "status", "created_at"]
USER_COLS = ["username", "password_hash", "salt", "role", "scientist_id", "display_name"]
FEEDBACK_COLS = ["scientist_id", "candidate_id", "decision", "timestamp"]  # decision: Approved / Rejected
ALLOCATION_COLS = ["candidate_id", "candidate_name", "scientist_id", "scientist_name",
                    "vacancy_id", "position_title", "department", "final_score",
                    "allocation_type", "allotted_by_hr", "timestamp"]

SHEETS = {
    "Candidates": CANDIDATE_COLS,
    "Scientists": SCIENTIST_COLS,
    "Vacancies": VACANCY_COLS,
    "Users": USER_COLS,
    "Feedback": FEEDBACK_COLS,
    "Allocation": ALLOCATION_COLS,
}

# Controlled vocabulary so candidate "domain" and scientist "department" line
# up exactly for matching (see scoring.domain_match_score). HR/Scientist
# portals populate dropdowns from this list; Candidate Portal too.
DOMAINS = [
    "Computer Science / Technical",
    "Electronics & Communication",
    "Physics",
    "Mechanical",
    "Materials Science",
    "Chemistry",
    "Biology / Life Sciences",
    "Mathematics / Statistics",
]


@contextlib.contextmanager
def _file_lock(timeout=10.0, poll=0.05):
    """Minimal stdlib-only mutual-exclusion lock using an exclusive-create
    lockfile. Good enough for a handful of concurrent Streamlit sessions
    writing to the same local Excel file."""
    start = time.time()
    fd = None
    while fd is None:
        try:
            fd = os.open(LOCK_PATH, os.O_CREAT | os.O_EXCL | os.O_RDWR)
        except FileExistsError:
            if time.time() - start > timeout:
                # Stale lock (e.g. previous process crashed) — reclaim it.
                try:
                    os.remove(LOCK_PATH)
                except FileNotFoundError:
                    pass
                continue
            time.sleep(poll)
    try:
        yield
    finally:
        os.close(fd)
        try:
            os.remove(LOCK_PATH)
        except FileNotFoundError:
            pass


def _empty_workbook():
    with pd.ExcelWriter(DB_PATH, engine="openpyxl") as writer:
        for sheet, cols in SHEETS.items():
            pd.DataFrame(columns=cols).to_excel(writer, sheet_name=sheet, index=False)


def _ensure_db():
    if not os.path.exists(DB_PATH):
        _empty_workbook()


def _load_sheet(sheet: str) -> pd.DataFrame:
    _ensure_db()
    cols = SHEETS[sheet]
    with _file_lock():
        try:
            df = pd.read_excel(DB_PATH, sheet_name=sheet, engine="openpyxl")
        except (ValueError, KeyError):
            df = pd.DataFrame(columns=cols)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    return df[cols]


def _save_sheet(sheet: str, df: pd.DataFrame):
    """Rewrites one sheet while preserving the others."""
    _ensure_db()
    cols = SHEETS[sheet]
    with _file_lock():
        all_sheets = {}
        for s in SHEETS:
            if s == sheet:
                all_sheets[s] = df[cols]
            else:
                try:
                    all_sheets[s] = pd.read_excel(DB_PATH, sheet_name=s, engine="openpyxl")
                except (ValueError, KeyError):
                    all_sheets[s] = pd.DataFrame(columns=SHEETS[s])
        with pd.ExcelWriter(DB_PATH, engine="openpyxl") as writer:
            for s, d in all_sheets.items():
                d.to_excel(writer, sheet_name=s, index=False)


# ---------- Candidates ----------

def load_candidates() -> pd.DataFrame:
    return _load_sheet("Candidates")


def save_candidates(df: pd.DataFrame):
    _save_sheet("Candidates", df)


def next_candidate_id(df: pd.DataFrame) -> str:
    if df.empty:
        return "C001"
    nums = df["candidate_id"].astype(str).str.extract(r"(\d+)").astype(float)[0]
    return f"C{int(nums.max()) + 1:03d}"


def mobile_exists(mobile: str) -> bool:
    df = load_candidates()
    if df.empty:
        return False
    return str(mobile).strip() in df["mobile"].astype(str).str.strip().values


def submit_candidate(record: dict) -> str:
    """Candidate Portal is submit-only (no editing) — always creates a new
    application. Returns the generated candidate_id (internal use only;
    candidates check status via name + mobile, not this id)."""
    df = load_candidates()
    cid = next_candidate_id(df)
    record["candidate_id"] = cid
    record["submitted_at"] = datetime.now().isoformat(timespec="seconds")
    record.setdefault("hr_status", "Applied")
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    save_candidates(df)
    return cid


def update_candidate_hr_status(candidate_id: str, status: str):
    """HR workflow: Pending / Approved / Rejected"""
    df = load_candidates()
    df.loc[df["candidate_id"] == candidate_id, "hr_status"] = status
    save_candidates(df)


def get_open_vacancies() -> pd.DataFrame:
    df = load_vacancies()
    if df.empty:
        return df
    return df[df["status"].astype(str).str.lower() == "open"]


def find_candidate_by_name_mobile(name: str, mobile: str) -> pd.DataFrame:
    """Case/whitespace-insensitive lookup — this is how candidates check
    their status, since they are not given a candidate ID to use."""
    df = load_candidates()
    if df.empty:
        return df
    name_match = df["name"].astype(str).str.strip().str.lower() == str(name).strip().lower()
    mobile_match = df["mobile"].astype(str).str.strip() == str(mobile).strip()
    return df[name_match & mobile_match]


def save_resume_file(uploaded_file, candidate_name: str, base_url: str = "") -> tuple:
    """Saves an uploaded resume to data/resumes/ and returns (relative_path, resume_link).
    resume_link is a downloadable URL stored in Excel for easy access."""
    safe_name = "".join(c for c in candidate_name if c.isalnum() or c in " _-").strip().replace(" ", "_")
    if hasattr(uploaded_file, "filename"):
        orig_name = uploaded_file.filename
    else:
        orig_name = getattr(uploaded_file, "name", "resume.pdf")
    ext = os.path.splitext(orig_name)[1] or ".pdf"
    ts = datetime.now().strftime("%Y%m%d%H%M%S%f")
    filename = f"{safe_name}_{ts}{ext}"
    full_path = os.path.join(RESUME_DIR, filename)
    if hasattr(uploaded_file, "getbuffer"):
        data = uploaded_file.getbuffer()
    elif hasattr(uploaded_file, "read"):
        uploaded_file.seek(0)
        data = uploaded_file.read()
    else:
        data = uploaded_file
    with open(full_path, "wb") as f:
        f.write(data)
    relative_path = os.path.join("resumes", filename)
    resume_link = f"{base_url.rstrip('/')}/resumes/{filename}" if base_url else f"/resumes/{filename}"
    return relative_path, resume_link


def resume_full_path(relative_path) -> str:
    if not relative_path or pd.isna(relative_path):
        return None
    return os.path.join(DATA_DIR, relative_path)


# ---------- Scientists ----------

def load_scientists() -> pd.DataFrame:
    return _load_sheet("Scientists")


def save_scientists(df: pd.DataFrame):
    _save_sheet("Scientists", df)


def next_scientist_id(df: pd.DataFrame) -> str:
    if df.empty:
        return "S001"
    nums = df["scientist_id"].astype(str).str.extract(r"(\d+)").astype(float)[0]
    return f"S{int(nums.max()) + 1:03d}"


def upsert_scientist(record: dict) -> str:
    df = load_scientists()
    sid = record.get("scientist_id")
    if sid and sid in df["scientist_id"].values:
        for k, v in record.items():
            df.loc[df["scientist_id"] == sid, k] = v
    else:
        sid = next_scientist_id(df)
        record["scientist_id"] = sid
        df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    save_scientists(df)
    return sid


def get_scientist(scientist_id: str):
    df = load_scientists()
    match = df[df["scientist_id"] == scientist_id]
    return row_to_dict(match.iloc[0]) if not match.empty else None


def scientist_has_login(scientist_id: str) -> bool:
    users = load_users()
    if users.empty or "scientist_id" not in users.columns:
        return False
    return (users["scientist_id"] == scientist_id).any()


# ---------- Vacancies (scientist-posted openings) ----------

def load_vacancies() -> pd.DataFrame:
    return _load_sheet("Vacancies")


def save_vacancies(df: pd.DataFrame):
    _save_sheet("Vacancies", df)


def next_vacancy_id(df: pd.DataFrame) -> str:
    if df.empty:
        return "V001"
    nums = df["vacancy_id"].astype(str).str.extract(r"(\d+)").astype(float)[0]
    return f"V{int(nums.max()) + 1:03d}"


def create_vacancy(record: dict) -> str:
    df = load_vacancies()
    vid = next_vacancy_id(df)
    record["vacancy_id"] = vid
    record["created_at"] = datetime.now().isoformat(timespec="seconds")
    record.setdefault("status", "Open")
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    save_vacancies(df)
    return vid


def update_vacancy(vacancy_id: str, updates: dict):
    df = load_vacancies()
    for k, v in updates.items():
        df.loc[df["vacancy_id"] == vacancy_id, k] = v
    save_vacancies(df)


def get_vacancies_by_scientist(scientist_id: str) -> pd.DataFrame:
    df = load_vacancies()
    if df.empty:
        return df
    return df[df["scientist_id"] == scientist_id]


def get_vacancy(vacancy_id: str):
    df = load_vacancies()
    match = df[df["vacancy_id"] == vacancy_id]
    return row_to_dict(match.iloc[0]) if not match.empty else None


# ---------- Users (authentication for HR + Scientist portals) ----------

def load_users() -> pd.DataFrame:
    return _load_sheet("Users")


def save_users(df: pd.DataFrame):
    _save_sheet("Users", df)


def row_to_dict(row) -> dict:
    """Convert a pandas Series to a plain dict, turning NaN/NaT into None.

    Pandas represents empty Excel cells as float('nan'), and `bool(float('nan'))`
    is True in Python. Any code that does `if not record.get('some_id')` to test
    for "not set yet" will silently treat a NaN as truthy and skip the branch.
    Cleaning NaN -> None here (once, at the data-access boundary) keeps that a
    non-issue everywhere else in the app.
    """
    d = row.to_dict()
    return {k: (None if pd.isna(v) else v) for k, v in d.items()}


def get_user(username: str):
    df = load_users()
    match = df[df["username"].astype(str) == str(username)]
    return row_to_dict(match.iloc[0]) if not match.empty else None


def username_taken(username: str) -> bool:
    df = load_users()
    return str(username).strip() in df["username"].astype(str).str.strip().values


def add_user(record: dict):
    df = load_users()
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    save_users(df)


def update_user_password(username: str, password_hash: str, salt: str):
    df = load_users()
    df.loc[df["username"] == username, "password_hash"] = password_hash
    df.loc[df["username"] == username, "salt"] = salt
    save_users(df)


def link_scientist_to_user(username: str, scientist_id: str):
    df = load_users()
    df["scientist_id"] = df["scientist_id"].astype("object")  # Allow string IDs (not just float NaN)
    df.loc[df["username"] == username, "scientist_id"] = scientist_id
    save_users(df)


# ---------- Scientist feedback (approve / reject) ----------

def load_feedback() -> pd.DataFrame:
    return _load_sheet("Feedback")


def save_feedback(df: pd.DataFrame):
    _save_sheet("Feedback", df)


HR_FEEDBACK_ID = "HR"  # sentinel scientist_id used when HR (not a scientist) records a decision


def record_feedback(scientist_id: str, candidate_id: str, decision: str):
    """decision must be 'Approved' or 'Rejected'. Overwrites any prior
    decision for the same (scientist_id, candidate_id) pair. HR uses
    scientist_id=HR_FEEDBACK_ID to mark a candidate "Not Selected" directly,
    independent of any specific scientist's review — the Candidate Portal's
    status check already looks across ALL feedback rows for a rejection, so
    this is picked up automatically without any other code changes."""
    df = load_feedback()
    mask = (df["scientist_id"] == scientist_id) & (df["candidate_id"] == candidate_id)
    df = df[~mask]
    new_row = {
        "scientist_id": scientist_id,
        "candidate_id": candidate_id,
        "decision": decision,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    save_feedback(df)


def remove_feedback(scientist_id: str, candidate_id: str):
    """Clears a specific feedback decision (e.g. undoing an HR rejection)."""
    df = load_feedback()
    mask = (df["scientist_id"] == scientist_id) & (df["candidate_id"] == candidate_id)
    df = df[~mask]
    save_feedback(df)


# ---------- Allocation result ----------

def load_allocation() -> pd.DataFrame:
    return _load_sheet("Allocation")


def save_allocation(df: pd.DataFrame):
    """Full overwrite — used by HR's bulk Hungarian-algorithm auto-run."""
    df = df.copy()
    for c in ALLOCATION_COLS:
        if c not in df.columns:
            df[c] = None
    df["timestamp"] = datetime.now().isoformat(timespec="seconds")
    if df.empty or "allocation_type" not in df.columns:
        df["allocation_type"] = "Auto"
    else:
        df["allocation_type"] = df["allocation_type"].fillna("Auto")
    _save_sheet("Allocation", df[ALLOCATION_COLS])


def upsert_allocation_record(record: dict):
    """Add/replace a single allocation — used when HR manually allocates one
    candidate to a scientist from the Filter & Rank tab. Any prior
    allocation for the same candidate is replaced (a candidate can only be
    allocated to one scientist at a time)."""
    df = load_allocation()
    df = df[df["candidate_id"] != record["candidate_id"]]
    record = dict(record)
    record.setdefault("allocation_type", "Manual")
    record["timestamp"] = datetime.now().isoformat(timespec="seconds")
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    _save_sheet("Allocation", df)


def remove_allocation(candidate_id: str):
    df = load_allocation()
    df = df[df["candidate_id"] != candidate_id]
    _save_sheet("Allocation", df)
