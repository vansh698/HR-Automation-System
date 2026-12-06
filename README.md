# HR Automation & Candidate Allocation System

A complete web portal for intern/candidate recruitment with three role-based dashboards.

## 🎥 Demo Video

Click below to watch the full project demo:

👉 **Demo Video:** https://drive.google.com/file/d/1wdRSZ1pfqULXCfFOAeHZoKlOo1Vn1y0a/view?usp=sharing

This video covers:

- Complete frontend walkthrough
- Candidate registration and application submission
- Scientist registration and login
- HR dashboard and candidate management
- AI-based candidate scoring and ranking
- Candidate review and approval/rejection workflow
- Scientist allocation and intern assignment
- Candidate application status tracking

The demo showcases how the HR Automation System simplifies recruitment, automates candidate evaluation, and streamlines the overall hiring workflow.

## Features

- **Candidate Portal** (public): Apply with resume upload, check status by name + mobile
- **HR Dashboard** (authenticated): Simple "Review Applications" worklist for day-to-day approve/reject/allot, plus an advanced "AI Rank & Assign" page, scientist management (manually or via bulk file upload), and bulk auto-allocation
- **Scientist Portal** (authenticated): Post vacancies, and view **only the candidates HR has assigned to them** — never the full applicant pool. Scientists are view-only: all approve/reject and allocation decisions are made by HR.
- **Excel data storage**: All data in `data/hr_database.xlsx` (6 sheets)
- **Resume links**: Resumes stored as files; downloadable links saved in Excel

## Workflow

1. **Candidate applies** through the public Candidate Portal (resume + profile).
2. **HR reviews every application** in "Review Applications" — a simple, no-jargon worklist. For each candidate: **Approve** or **Reject**. (The advanced "AI Rank & Assign" page is also available for filtering/ranking against specific vacancies.)
3. **Once approved, HR allots a scientist** to the candidate from a dropdown of genuinely matching scientists — either one at a time from "Review Applications" / "AI Rank & Assign", or in bulk via "Bulk Allocation" (Hungarian algorithm).
4. **The scientist logs in and sees only the candidates HR assigned to them** (under "My Candidates" / "Assigned Interns") — they cannot browse the full applicant pool, and have no approve/reject option; that decision stays with HR.

## Managing Scientists (HR)

HR can add scientists from **Manage Scientists** in the sidebar, two ways:
- **Manually**: fill in name, department, and required skills, and optionally a login username/password right away.
- **Bulk upload**: upload a `.xlsx` or `.csv` file with columns `name, department, required_skills` (required) and `username, password` (optional) to add many scientists at once.

The same page shows every scientist alongside how many interns are currently assigned to them, with a "View" button to see exactly who those candidates are.

## Quick Start

```bash
cd hr_automation
pip install -r requirements.txt
python app.py
```

Open **http://localhost:5000** in your browser.

### Default HR Login
- Username: `hr_admin`
- Password: `ChangeMe@123` (change immediately in Settings)

### Scientist Access
Register a new account from the Scientist Portal login page.

## Excel Database Sheets

| Sheet | Purpose |
|---|---|
| Candidates | Applications with resume links |
| Scientists | Scientist profiles & requirements |
| Vacancies | Posted job openings |
| Users | HR & Scientist login accounts |
| Feedback | Approve/reject decisions |
| Allocation | Final assignments |

## AI Ranking

Candidates are scored using:
- Domain/department match (hard gate)
- Skill overlap (fuzzy matching)
- Academic score (GPA vs minimum)
- Project relevance (TF-IDF + cosine similarity)

HR can tune weights in Settings. Bulk allocation uses the Hungarian algorithm.
