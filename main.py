import argparse
import hashlib
import json
import os
import re
import smtplib
import subprocess
import time
from datetime import datetime, timezone
from email.message import EmailMessage

import pymupdf
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

RAPIDAPI_KEY = os.getenv("RAPIDAPI_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3-flash-preview"
MIN_MATCH_SCORE = int(os.getenv("MIN_MATCH_SCORE") or "75")
GMAIL_USER = os.getenv("GMAIL_USER")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")

CV_BASE_NAME = "KaushalBaid_Software_Engineer"
CL_BASE_NAME = "KaushalBaid_Cover_Letter"
SEEN_JOBS_FILE = "seen_jobs.json"
MAX_SEEN_JOBS = 1000


class JobEvaluationResult(BaseModel):
    is_match: bool = Field(description="True if candidate is a strong fit and passes all rejection criteria")
    match_score: int = Field(ge=0, le=100, description="Candidate fit score from 0 to 100")
    summary: str = Field(description="2-sentence summary explaining why the candidate aligns or why rejected")
    matching_skills: list[str] = Field(default_factory=list, description="Key JD skills the candidate already has")
    missing_keywords: list[str] = Field(default_factory=list, description="JD keywords/skills to brush up on")
    cv_latex: str = Field(default="", description="Full tailored LaTeX CV from \\documentclass to \\end{document}, or empty if not a match")
    cover_letter_latex: str = Field(default="", description="Full tailored LaTeX Cover Letter from \\documentclass to \\end{document}, or empty if not a match")


def build_org_filter(filepath="excluded_companies.txt"):
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            companies = [line.strip() for line in f if line.strip() and not line.startswith("#")]

        if not companies:
            return ""

        formatted_companies = [f"'{comp}'" for comp in companies]
        return f"! ({' | '.join(formatted_companies)})"
    except FileNotFoundError:
        print(f"   ↳ Notice: '{filepath}' not found. Falling back to hardcoded company exclusions.")
        return ""


def get_job_key(job):
    raw_id = job.get("id") or job.get("url")
    if raw_id:
        return str(raw_id)
    return f"{job.get('organization', '')}::{job.get('title', '')}"


def load_seen_jobs(filepath=SEEN_JOBS_FILE):
    if not os.path.exists(filepath):
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"   ↳ Warning: Could not load '{filepath}' ({e}). Starting fresh.")
        return {}


def save_seen_jobs(seen_jobs, filepath=SEEN_JOBS_FILE):
    if len(seen_jobs) > MAX_SEEN_JOBS:
        trimmed_items = list(seen_jobs.items())[-MAX_SEEN_JOBS:]
        seen_jobs = dict(trimmed_items)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(seen_jobs, f, indent=2)


def fetch_jobs():
    """Fetches targeted jobs using the RapidAPI LinkedIn endpoint with AI filters."""
    print("Fetching jobs from RapidAPI...")
    url = "https://linkedin-job-search-api.p.rapidapi.com/active-jb-24h"

    querystring = {
        "limit": "15",
        "offset": "0",
        "advanced_title_filter": "('Software Engineer' | 'Software Developer' | Backend | Java | SDE) & ! (Test | QA | SDET | Automation | Support | Intern | Trainee | Lead | Freelance | Contract | Mobile | Tutor | Staff | Principal | Architect | Manager | Director)",
        "advanced_organization_filter": "! ('Wells Fargo' | Infosys | TCS | 'Tata Consultancy Services' | Wipro | Cognizant | 'Tech Mahindra' | Accenture | Capgemini | HCL | IBM | LTIMindtree | Mindtree | Deloitte | PwC | EY | KPMG)",
        "location_filter": 'India -"Chennai"',
        "description_filter": "Java OR Python OR 'C++'",
        "description_type": "text",
        "agency": "false",
        "employees_gte": "10000",
        "include_ai": "true",
        "ai_experience_level_filter": "2-5",
    }

    org_filter = build_org_filter()
    if org_filter:
        querystring["advanced_organization_filter"] = org_filter

    headers = {
        "x-rapidapi-key": RAPIDAPI_KEY,
        "x-rapidapi-host": "linkedin-job-search-api.p.rapidapi.com",
    }

    try:
        response = requests.get(url, headers=headers, params=querystring, timeout=30)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        print(f"Error fetching jobs: {e}")
        return []


def clean_latex_output(raw_text):
    """Removes markdown code fences regardless of how the LLM formats them."""
    cleaned = re.sub(r"```(?:latex|tex)?\n?", "", raw_text, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "")
    return cleaned.strip()


def call_gemini_with_retry(client, contents, config=None, max_retries=3, base_delay=15):
    """Calls Gemini with exponential backoff on transient 429/503 errors."""
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=config,
            )
            if hasattr(response, "usage_metadata") and response.usage_metadata:
                print(
                    f"   ↳ Tokens Used: {response.usage_metadata.prompt_token_count} (In) / "
                    f"{response.usage_metadata.candidates_token_count} (Out)"
                )
            return response
        except Exception as e:
            error_msg = str(e).upper()
            if "503" in error_msg or "429" in error_msg or "UNAVAILABLE" in error_msg:
                if attempt < max_retries - 1:
                    sleep_time = base_delay * (2 ** attempt)
                    print(
                        f"   ↳ API Busy (503/429). Retrying in {sleep_time}s... "
                        f"(Attempt {attempt + 1}/{max_retries})"
                    )
                    time.sleep(sleep_time)
                    continue
            print(f"   ↳ Gemini API Error: {e}")
            return None
    return None


def evaluate_and_tailor(client, job, base_cv, base_cl):
    title = job.get("title", "Software Engineer")
    company = job.get("organization", "the company")
    reqs = job.get("ai_requirements_summary", "")
    resp = job.get("ai_core_responsibilities", "")

    prompt = f"""
    ROLE: You are an elite Technical Recruiter and Expert Resume Writer specializing in FAANG and High-Frequency Trading (HFT) placements.

    CANDIDATE CONTEXT:
    - Name: Kaushal
    - Target Role: Backend Software Engineer / Full Stack Engineer.
    - Current Experience: 2+ YOE Java Developer.

    VOICE & STYLE CONSTRAINTS:
    - Maintain the existing XYZ bullet point format (Action Verb + Quantifiable Metric + Technology Used).
    - Keep ALL bullet points in the past tense (e.g., "Architected", "Built"), even for the current role.
    - Maintain a highly technical, objective tone. No fluff or buzzwords.

    STRICT "DO NOT CHANGE" CONSTRAINTS (CRITICAL):
    1. NO HALLUCINATIONS: Do NOT invent, hallucinate, or add new experience, jobs, metrics, or degrees.
    2. SKILLS: Do NOT add skills the candidate does not have. You may ONLY reframe, reorder, or emphasize the candidate's existing skills to align with the JD.
    3. PREAMBLE: Do NOT alter a single character of the LaTeX preamble (everything before \\begin{{document}}). Return the ENTIRE document from \\documentclass to \\end{{document}}.
    4. FACTS: Do NOT alter employment dates, locations, company names, CGPA, or degree names.
    5. COMMENTS: Leave all commented-out lines (lines starting with %) exactly as they are. Do not un-comment them.
    6. LEADERSHIP SECTION: Do NOT change ANY text in the Leadership section or anything below it. Leave it exactly as provided.
    7. LENGTH LIMIT: Do NOT increase the word count of any existing bullet point by more than 4 words. Keep changes incredibly concise to ensure the CV remains concise.

    JOB DETAILS:
    - Title: {title}
    - Company: {company}
    - Responsibilities: {resp}
    - Requirements: {reqs}

    EVALUATION & REJECTION CRITERIA (CRITICAL):
    1. If the job title or description focuses heavily on QA, SDET (Software Development Engineer in Test), or Test Automation, set is_match=false and match_score <= 30.
    2. If the role requires 5+ years of experience, set is_match=false and match_score <= 40.
    3. Otherwise, score the fit from 0 to 100 in match_score. Set is_match=true if match_score >= {MIN_MATCH_SCORE}.

    BASE DOCUMENTS (LaTeX):
    --- BASE CV ---
    {base_cv}

    --- BASE COVER LETTER ---
    {base_cl}

    TASKS IF is_match IS TRUE:
    1. Write a compelling 2-sentence summary explaining why the candidate aligns with the role.
    2. List matching_skills (candidate skills present in JD) and missing_keywords (JD skills/tools not on the CV).
    3. Tailor the Base CV text to naturally incorporate keywords from the JD, adhering strictly to the constraints above.
    4. Tailor the Base Cover Letter to specifically address '{company}' and their requirements, keeping it concise enough to fit on a single page.

    CRITICAL LATEX INSTRUCTIONS:
    - ESCAPING: Escape special LaTeX characters (%, &, $, _, #) in newly generated prose text, while preserving LaTeX commands and table column separators (&) intact.
    - Return raw LaTeX in cv_latex and cover_letter_latex (no markdown code fences).
    """

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=JobEvaluationResult,
    )
    response = call_gemini_with_retry(client, prompt, config=config)
    if not response:
        return None

    try:
        result = response.parsed or JobEvaluationResult.model_validate_json(response.text)
    except Exception as e:
        print(f"   ↳ Error parsing structured Gemini output: {e}")
        return None

    if not result.is_match or result.match_score < MIN_MATCH_SCORE:
        print(f"   ↳ Rejected (is_match={result.is_match}, score={result.match_score}/{MIN_MATCH_SCORE}): {result.summary}")
        return None

    cv_latex = clean_latex_output(result.cv_latex)
    cl_latex = clean_latex_output(result.cover_letter_latex)
    if not cv_latex or not cl_latex:
        print("   ↳ Error: Matched job returned empty CV or Cover Letter LaTeX.")
        return None

    return {
        "score": result.match_score,
        "summary": result.summary.strip(),
        "matching_skills": result.matching_skills,
        "missing_keywords": result.missing_keywords,
        "cv": cv_latex,
        "cl": cl_latex,
    }


def fix_latex_with_gemini(client, tex_string, stderr_output, doc_label):
    """Asks Gemini to fix a LaTeX compilation error given tectonic's stderr."""
    print(f"   ↳ Attempting self-healing LaTeX fix for {doc_label}...")
    prompt = f"""
    The following {doc_label} LaTeX document failed to compile with Tectonic.
    Fix ONLY the LaTeX syntax / escaping errors reported below without altering the document structure or content meaning.
    Return ONLY the complete corrected LaTeX document from \\documentclass to \\end{{document}}, with no markdown code fences.

    TECTONIC ERROR:
    {stderr_output[:2000]}

    LATEX SOURCE:
    {tex_string}
    """
    response = call_gemini_with_retry(client, prompt)
    if not response or not response.text:
        return None
    return clean_latex_output(response.text)


def shorten_cover_letter_with_gemini(client, cl_tex, current_pages):
    """Tightens a cover letter that spilled past 1 page."""
    print(f"   ↳ Cover letter is {current_pages} pages. Asking Gemini to tighten to 1 page...")
    prompt = f"""
    The following LaTeX cover letter compiled to {current_pages} pages, but it MUST fit strictly on 1 page.
    Tighten and trim the body paragraphs by ~20-30% while keeping the company name, role alignment, and key achievements intact.
    Do NOT alter the preamble, header, or LaTeX macros.
    Return ONLY the complete LaTeX document from \\documentclass to \\end{{document}}, with no markdown code fences.

    LATEX SOURCE:
    {cl_tex}
    """
    response = call_gemini_with_retry(client, prompt)
    if not response or not response.text:
        return None
    return clean_latex_output(response.text)


def make_tectonic_compatible(tex_string):
    """Strips pdfTeX-only primitives (e.g. glyphtounicode) that fail under Tectonic/XeTeX."""
    tex_string = re.sub(r"^\s*\\input\{glyphtounicode(?:\.tex)?\}\s*\r?\n?", "", tex_string, flags=re.MULTILINE)
    tex_string = re.sub(r"^\s*\\pdfgentounicode\s*=\s*\d+\s*\r?\n?", "", tex_string, flags=re.MULTILINE)
    return tex_string


def compile_pdf(tex_string, filename_base):
    tex_filename = f"{filename_base}.tex"
    pdf_filename = f"{filename_base}.pdf"
    tex_string = make_tectonic_compatible(tex_string)

    with open(tex_filename, "w", encoding="utf-8") as f:
        f.write(tex_string)

    try:
        print(f"   ↳ Compiling {tex_filename}...")
        subprocess.run(
            ["tectonic", tex_filename],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return pdf_filename, None
    except FileNotFoundError:
        print("   ↳ System Error: 'tectonic' is not installed or not in PATH.")
        return None, "tectonic_not_found"
    except subprocess.CalledProcessError as e:
        print(f"   ↳ LaTeX Compilation Failed for {tex_filename}.")
        print(f"   ↳ Tectonic Error Output:\n{e.stderr}")
        return None, e.stderr


def compile_with_healing(client, tex_string, filename_base, doc_label):
    pdf_path, err = compile_pdf(tex_string, filename_base)
    if pdf_path:
        return tex_string, pdf_path

    if err and err != "tectonic_not_found":
        fixed_tex = fix_latex_with_gemini(client, tex_string, err, doc_label)
        if fixed_tex:
            pdf_path, _ = compile_pdf(fixed_tex, filename_base)
            return fixed_tex, pdf_path

    return tex_string, None


def get_pdf_page_count(pdf_path):
    if not pdf_path or not os.path.exists(pdf_path):
        return 0
    with pymupdf.open(pdf_path) as doc:
        return len(doc)


def send_email(job_title, company, apply_link, tailored_assets, cv_pdf, cl_pdf, cv_tex, cl_tex, cl_warning=""):
    if not GMAIL_USER or not GMAIL_APP_PASSWORD:
        print("   ↳ Skipping email: GMAIL_USER or GMAIL_APP_PASSWORD not set.")
        return False

    msg = EmailMessage()
    msg["Subject"] = f"[{tailored_assets['score']}/100] Job Match: {job_title} at {company}"
    msg["From"] = GMAIL_USER
    msg["To"] = GMAIL_USER

    matching = ", ".join(tailored_assets.get("matching_skills") or []) or "N/A"
    missing = ", ".join(tailored_assets.get("missing_keywords") or []) or "None"
    warning_block = f"\nNote: {cl_warning}\n" if cl_warning else ""

    body = f"""New Job Match Found!

Job Title: {job_title}
Company: {company}
Match Score: {tailored_assets['score']}/100
Apply Link: {apply_link}

Match Summary:
{tailored_assets['summary']}

Matching Skills: {matching}
Keywords to Brush Up On: {missing}
{warning_block}
The tailored CV and Cover Letter are attached.
Note: If a PDF is missing, compilation failed; use the provided .tex files to compile manually.
"""
    msg.set_content(body)

    for file_path in [cv_pdf, cl_pdf, cv_tex, cl_tex]:
        if file_path and os.path.exists(file_path):
            with open(file_path, "rb") as f:
                file_data = f.read()

            if file_path.endswith(".pdf"):
                msg.add_attachment(file_data, maintype="application", subtype="pdf", filename=os.path.basename(file_path))
            elif file_path.endswith(".tex"):
                msg.add_attachment(file_data, maintype="text", subtype="plain", filename=os.path.basename(file_path))

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(GMAIL_USER, GMAIL_APP_PASSWORD)
            smtp.send_message(msg)
        print(f"   ↳ Successfully emailed application assets for {job_title}")
        return True
    except Exception as e:
        print(f"   ↳ Failed to send email: {e}")
        return False


def send_digest_email(stats):
    if not GMAIL_USER or not GMAIL_APP_PASSWORD:
        return

    msg = EmailMessage()
    msg["Subject"] = (
        f"Job Scraper Run Digest: {stats['matched']} match(es) | "
        f"{stats['fetched']} fetched"
    )
    msg["From"] = GMAIL_USER
    msg["To"] = GMAIL_USER

    matches_text = "\n".join(
        f"- [{m['score']}/100] {m['title']} at {m['company']} -> {m['url']}"
        for m in stats["matches"]
    ) or "None this run."

    body = f"""Automated Job Scraper Run Summary

- Raw jobs fetched: {stats['fetched']}
- Skipped (already seen): {stats['skipped_seen']}
- Passed pre-filter: {stats['pre_filtered']}
- Evaluated by Gemini: {stats['evaluated']}
- Matches (>= {MIN_MATCH_SCORE}/100): {stats['matched']}
- PDF compile failures: {stats['compile_failures']}

Matched Roles:
{matches_text}
"""
    msg.set_content(body)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(GMAIL_USER, GMAIL_APP_PASSWORD)
            smtp.send_message(msg)
        print("Sent run digest email.")
    except Exception as e:
        print(f"Failed to send run digest email: {e}")


def load_base_templates():
    cv_content = os.getenv("BASE_CV_TEX")
    cl_content = os.getenv("BASE_CL_TEX")

    if not cv_content:
        try:
            with open("cv.tex", "r", encoding="utf-8") as f:
                cv_content = f.read()
        except FileNotFoundError:
            pass

    if not cl_content:
        try:
            with open("cl.tex", "r", encoding="utf-8") as f:
                cl_content = f.read()
        except FileNotFoundError:
            pass

    return cv_content, cl_content


def parse_args():
    parser = argparse.ArgumentParser(description="Automated AI Job Scraper & LaTeX Resume Pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and evaluate without compiling PDFs, emailing, or updating seen_jobs.json")
    parser.add_argument("--limit", type=int, default=0, help="Max number of candidate jobs to evaluate with Gemini (0 = no limit)")
    return parser.parse_args()


def main():
    args = parse_args()

    base_cv, base_cl = load_base_templates()
    if not base_cv or not base_cl:
        print("Error: Could not find base templates. Set BASE_CV_TEX/BASE_CL_TEX or ensure cv.tex and cl.tex exist locally.")
        raise SystemExit(1)

    if not RAPIDAPI_KEY or not GEMINI_API_KEY:
        print("Error: RAPIDAPI_KEY and GEMINI_API_KEY must be set.")
        raise SystemExit(1)

    client = genai.Client(api_key=GEMINI_API_KEY)
    seen_jobs = load_seen_jobs()

    raw_jobs = fetch_jobs()
    if isinstance(raw_jobs, dict):
        raw_jobs = raw_jobs.get("data", [])

    stats = {
        "fetched": len(raw_jobs),
        "skipped_seen": 0,
        "pre_filtered": 0,
        "evaluated": 0,
        "matched": 0,
        "compile_failures": 0,
        "matches": [],
    }

    print(f"Initial raw jobs fetched: {len(raw_jobs)}")
    print("-" * 50)

    candidate_jobs = []
    target_skills = ["java", "python", "c++"]

    for job in raw_jobs:
        job_key = get_job_key(job)
        job_title = job.get("title", "Unknown Role")
        org_name = job.get("organization", "Unknown Company")

        if job_key in seen_jobs:
            stats["skipped_seen"] += 1
            print(f"[DEDUP] Skipped already-seen: {job_title} at {org_name}")
            continue

        raw_skills = job.get("ai_key_skills") or []
        skills = [skill.lower() for skill in raw_skills]

        raw_exp = job.get("ai_experience_level") or ""
        exp_level = str(raw_exp)

        if "10+" in exp_level or "5-10" in exp_level:
            print(f"[PRE-FILTER] Dropped: {job_title} at {org_name} | Reason: Experience Level '{exp_level}' too high.")
            if not args.dry_run:
                seen_jobs[job_key] = {"title": job_title, "company": org_name, "seen_at": datetime.now(timezone.utc).isoformat()}
            continue

        if not any(target in skill for skill in skills for target in target_skills):
            print(f"[PRE-FILTER] Dropped: {job_title} at {org_name} | Reason: None of {target_skills} found in skills list ({skills}).")
            if not args.dry_run:
                seen_jobs[job_key] = {"title": job_title, "company": org_name, "seen_at": datetime.now(timezone.utc).isoformat()}
            continue

        candidate_jobs.append(job)
        print(f"[PRE-FILTER] Accepted: {job_title} at {org_name}")

    stats["pre_filtered"] = len(candidate_jobs)
    if args.limit > 0:
        candidate_jobs = candidate_jobs[:args.limit]

    print("-" * 50)
    print(f"Pre-filtering complete. {len(candidate_jobs)} targeted jobs to evaluate.\n")

    for job in candidate_jobs:
        job_key = get_job_key(job)
        title = job.get("title", "Unknown Role")
        org = job.get("organization", "Unknown Company")
        url = job.get("url", "No link provided")

        print(f"Evaluating: {title} at {org}...")
        stats["evaluated"] += 1
        tailored_assets = evaluate_and_tailor(client, job, base_cv, base_cl)

        if not args.dry_run:
            seen_jobs[job_key] = {"title": title, "company": org, "seen_at": datetime.now(timezone.utc).isoformat()}

        if tailored_assets:
            stats["matched"] += 1
            stats["matches"].append({
                "title": title,
                "company": org,
                "score": tailored_assets["score"],
                "url": url,
            })
            print(f"   ↳ Match confirmed ({tailored_assets['score']}/100)!")

            if args.dry_run:
                print(f"   ↳ [DRY RUN] Summary: {tailored_assets['summary']}")
                print(f"   ↳ [DRY RUN] Matching: {tailored_assets['matching_skills']}")
                print(f"   ↳ [DRY RUN] Missing: {tailored_assets['missing_keywords']}")
            else:
                safe_org = re.sub(r"[^a-zA-Z0-9]+", "_", org).strip("_")[:30] or "Company"
                job_hash = hashlib.sha1(job_key.encode("utf-8")).hexdigest()[:6]
                current_cv_name = f"{CV_BASE_NAME}_{safe_org}_{job_hash}"
                current_cl_name = f"{CL_BASE_NAME}_{safe_org}_{job_hash}"

                _, cv_pdf = compile_with_healing(client, tailored_assets["cv"], current_cv_name, "CV")
                cl_tex, cl_pdf = compile_with_healing(client, tailored_assets["cl"], current_cl_name, "Cover Letter")

                cl_warning = ""
                if cl_pdf:
                    cl_pages = get_pdf_page_count(cl_pdf)
                    if cl_pages > 1:
                        tightened_cl = shorten_cover_letter_with_gemini(client, cl_tex, cl_pages)
                        if tightened_cl:
                            _, cl_pdf_new = compile_with_healing(client, tightened_cl, current_cl_name, "Cover Letter")
                            if cl_pdf_new:
                                cl_pdf = cl_pdf_new
                                cl_pages = get_pdf_page_count(cl_pdf)
                        if cl_pages > 1:
                            cl_warning = f"Cover letter compiled to {cl_pages} pages (exceeds 1-page target)."
                            print(f"   ↳ Notice: {cl_warning}")

                if not cv_pdf or not cl_pdf:
                    stats["compile_failures"] += 1
                    print("   ↳ Notice: PDF compilation failed, but .tex files will be emailed.")

                send_email(
                    title,
                    org,
                    url,
                    tailored_assets,
                    cv_pdf,
                    cl_pdf,
                    f"{current_cv_name}.tex",
                    f"{current_cl_name}.tex",
                    cl_warning=cl_warning,
                )

        print("-" * 40)
        time.sleep(4)

    if not args.dry_run:
        save_seen_jobs(seen_jobs)
        send_digest_email(stats)
    else:
        print("\n[DRY RUN] Complete. Stats:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
