"""Core utilities: PDF, Ollama AI, ATS scoring, analyzers, and export."""

from __future__ import annotations

import io
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.metrics.pairwise import cosine_similarity

import config

# Lazy-loaded embedding model (downloaded once, runs offline)
_embedding_model = None

OLLAMA_NOT_RUNNING_MSG = "Please start Ollama server: ollama serve"


# ---------------------------------------------------------------------------
# JSON helpers
# ---------------------------------------------------------------------------

def to_json_str(data: list[Any] | dict[str, Any]) -> str:
    """Serialize data to a JSON string for database storage."""
    return json.dumps(data, ensure_ascii=False)


def from_json_str(raw: str) -> list[Any]:
    """Deserialize a JSON array string from the database."""
    try:
        result = json.loads(raw)
        return result if isinstance(result, list) else [str(result)]
    except (json.JSONDecodeError, TypeError):
        return []


def score_badge_color(score: float) -> str:
    """Return a hex color for score-based UI badges."""
    if score >= config.SCORE_HIGH:
        return config.COLOR_SUCCESS
    if score >= config.SCORE_MEDIUM:
        return config.COLOR_WARNING
    return config.COLOR_DANGER


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF using PyPDF2 with pdfplumber fallback.

    Args:
        file_bytes: Raw PDF content.

    Returns:
        Extracted plain text.

    Raises:
        ValueError: If no text could be extracted.
    """
    text = _extract_with_pypdf2(file_bytes)
    if text.strip():
        return text.strip()
    text = _extract_with_pdfplumber(file_bytes)
    if text.strip():
        return text.strip()
    raise ValueError("Unable to extract text from PDF. The file may be scanned or empty.")


def _extract_with_pypdf2(file_bytes: bytes) -> str:
    """Attempt text extraction using PyPDF2."""
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""


def _extract_with_pdfplumber(file_bytes: bytes) -> str:
    """Attempt text extraction using pdfplumber as fallback."""
    try:
        import pdfplumber

        pages: list[str] = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                pages.append(page.extract_text() or "")
        return "\n".join(pages)
    except Exception:
        return ""


def validate_uploaded_file(filename: str, file_bytes: bytes) -> tuple[bool, str]:
    """Validate an uploaded file for type, size, and basic integrity."""
    if not filename:
        return False, "Filename is missing."
    ext = ("." + filename.rsplit(".", 1)[-1]).lower() if "." in filename else ""
    if ext not in config.ALLOWED_EXTENSIONS:
        return False, f"Invalid file type '{ext}'. Only PDF files are allowed."
    if len(file_bytes) == 0:
        return False, f"File '{filename}' is empty."
    if len(file_bytes) > config.MAX_FILE_SIZE_BYTES:
        return False, (
            f"File '{filename}' exceeds {config.MAX_FILE_SIZE_MB} MB limit."
        )
    if not file_bytes[:5].startswith(b"%PDF"):
        return False, f"File '{filename}' does not appear to be a valid PDF."
    return True, ""


# ---------------------------------------------------------------------------
# Ollama integration
# ---------------------------------------------------------------------------

def check_ollama_running() -> tuple[bool, str]:
    """Check whether the Ollama server is reachable.

    Returns:
        Tuple of (is_running, error_message).
    """
    try:
        resp = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=3)
        if resp.status_code == 200:
            return True, ""
        return False, OLLAMA_NOT_RUNNING_MSG
    except requests.RequestException:
        return False, OLLAMA_NOT_RUNNING_MSG


def ollama_chat(prompt: str, system: str | None = None) -> str:
    """Send a chat request to the local Ollama server.

    Args:
        prompt: User message content.
        system: Optional system prompt override.

    Returns:
        Raw text content from the model.

    Raises:
        RuntimeError: If Ollama is not running or the request fails.
    """
    import ollama

    is_running, err = check_ollama_running()
    if not is_running:
        raise RuntimeError(err)

    messages = [
        {
            "role": "system",
            "content": system or (
                "You are an expert HR recruiter and career advisor."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    try:
        response = ollama.chat(model=config.OLLAMA_MODEL, messages=messages)
        return response["message"]["content"]
    except Exception as exc:
        if "connection" in str(exc).lower() or "refused" in str(exc).lower():
            raise RuntimeError(OLLAMA_NOT_RUNNING_MSG) from exc
        raise RuntimeError(f"Ollama error: {exc}") from exc


def _clean_json(raw: str) -> str:
    """Strip markdown fences and whitespace from a JSON string."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        cleaned = "\n".join(
            lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        )
    return cleaned.strip()


def ollama_chat_json(prompt: str, system: str | None = None) -> dict[str, Any]:
    """Call Ollama and parse a JSON response, retrying once on failure.

    Args:
        prompt: User message (should request JSON output).
        system: Optional system prompt override.

    Returns:
        Parsed JSON dictionary.

    Raises:
        RuntimeError: If Ollama fails or JSON cannot be parsed after retry.
    """
    json_prompt = (
        f"{prompt}\n\n"
        "IMPORTANT: Respond with ONLY valid JSON. No markdown, no extra text."
    )
    last_error: Exception | None = None

    for attempt in range(2):
        try:
            raw = ollama_chat(json_prompt, system=system)
            return json.loads(_clean_json(raw))
        except json.JSONDecodeError as exc:
            last_error = exc
            json_prompt = (
                f"{prompt}\n\n"
                "Your previous response was invalid JSON. "
                "Return ONLY a valid JSON object, nothing else."
            )
        except RuntimeError:
            raise

    raise RuntimeError(f"Failed to parse Ollama JSON response: {last_error}")


# ---------------------------------------------------------------------------
# Embeddings (sentence-transformers — offline after first download)
# ---------------------------------------------------------------------------

def _get_embedding_model():
    """Lazy-load the sentence-transformers model."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _embed(texts: list[str]) -> np.ndarray:
    """Generate embeddings for a list of texts."""
    model = _get_embedding_model()
    return model.encode(texts, show_progress_bar=False)


def _extract_keywords(text: str) -> list[str]:
    """Extract likely skill/keyword tokens from text."""
    # Common tech and professional terms
    pattern = r"\b(?:Python|Java|JavaScript|TypeScript|React|Node|SQL|AWS|Azure|"
    pattern += r"Docker|Kubernetes|Git|Agile|Scrum|ML|AI|Data|Cloud|DevOps|"
    pattern += r"C\+\+|C#|Ruby|Go|Rust|PHP|HTML|CSS|MongoDB|PostgreSQL|"
    pattern += r"TensorFlow|PyTorch|Linux|API|REST|GraphQL|Microservices|"
    pattern += r"Leadership|Management|Communication|Analytics|Excel|Tableau|"
    pattern += r"Project Management|Machine Learning|Deep Learning|NLP|"
    pattern += r"Spring|Django|Flask|FastAPI|Streamlit|Ollama|CI/CD|"
    pattern += r"Bachelor|Master|PhD|MBA|Certified|Engineering|Developer|"
    pattern += r"Senior|Junior|Intern|Architect|Designer|Analyst)\b"
    found = re.findall(pattern, text, re.IGNORECASE)
    # Also grab capitalized multi-word phrases
    words = re.findall(r"\b[A-Z][a-zA-Z\+#\.]{2,}\b", text)
    combined = list({w.lower() if w.isupper() else w for w in found + words[:30]})
    return combined[:50]


# ---------------------------------------------------------------------------
# ATS score
# ---------------------------------------------------------------------------

def calculate_ats_score(
    resume_text: str,
    job_description: str,
    experience_years: float = 0.0,
    required_experience: float = 3.0,
) -> float:
    """Compute ATS compatibility score using the weighted formula.

    ATS = (Skill Match * 0.4 + Experience Match * 0.3
           + Keyword Density * 0.2 + Format Score * 0.1) * 100

    Args:
        resume_text: Full resume plain text.
        job_description: Job description text.
        experience_years: Detected years of experience.
        required_experience: Expected years for the role.

    Returns:
        ATS score between 0 and 100.
    """
    job_keywords = _extract_keywords(job_description)
    resume_keywords = _extract_keywords(resume_text)

    # Skill Match via embedding cosine similarity
    if job_keywords and resume_keywords:
        job_emb = _embed([" ".join(job_keywords[:20])])
        resume_emb = _embed([" ".join(resume_keywords[:20])])
        skill_match = float(cosine_similarity(job_emb, resume_emb)[0][0])
        skill_match = max(0.0, min(1.0, skill_match))
    else:
        skill_match = 0.3

    # Experience Match
    if required_experience > 0:
        exp_ratio = experience_years / required_experience
        experience_match = max(0.0, min(1.0, exp_ratio))
    else:
        experience_match = 0.5

    # Keyword Density
    if job_keywords:
        job_lower = {k.lower() for k in job_keywords}
        resume_lower = resume_text.lower()
        hits = sum(1 for k in job_lower if k in resume_lower)
        keyword_density = min(1.0, hits / max(len(job_lower), 1))
    else:
        keyword_density = 0.4

    # Format Score (heuristic)
    format_score = _format_score(resume_text)

    ats = (
        skill_match * config.ATS_WEIGHT_SKILL
        + experience_match * config.ATS_WEIGHT_EXPERIENCE
        + keyword_density * config.ATS_WEIGHT_KEYWORD
        + format_score * config.ATS_WEIGHT_FORMAT
    ) * 100

    return round(max(0.0, min(100.0, ats)), 1)


def _format_score(resume_text: str) -> float:
    """Heuristic format quality score between 0 and 1."""
    score = 0.0
    text_lower = resume_text.lower()

    sections = ["experience", "education", "skills", "summary", "objective"]
    section_hits = sum(1 for s in sections if s in text_lower)
    score += min(0.4, section_hits * 0.08)

    if re.search(r"[\•\-\*]\s", resume_text):
        score += 0.2
    if re.search(r"\b\d{4}\b", resume_text):
        score += 0.15
    word_count = len(resume_text.split())
    if 200 <= word_count <= 1200:
        score += 0.25
    elif word_count > 50:
        score += 0.1

    return min(1.0, score)


def extract_experience_years(text: str) -> float:
    """Estimate years of experience from resume text using regex patterns."""
    patterns = [
        r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:experience|exp)",
        r"(?:experience|exp)[:\s]+(\d+)\+?\s*(?:years?|yrs?)",
        r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:in|working)",
    ]
    years: list[float] = []
    for pat in patterns:
        for match in re.finditer(pat, text, re.IGNORECASE):
            years.append(float(match.group(1)))

    if years:
        return max(years)

    # Fallback: count year ranges like 2018-2023
    ranges = re.findall(r"(\d{4})\s*[-–]\s*(\d{4}|present|current)", text, re.I)
    if ranges:
        from datetime import datetime

        current_year = datetime.now().year
        total = 0.0
        for start, end in ranges:
            end_year = current_year if end.lower() in ("present", "current") else int(end)
            total += max(0, end_year - int(start))
        return min(total, 40.0)

    return 0.0


def extract_location(text: str) -> str:
    """Attempt to extract a location string from resume text."""
    patterns = [
        r"(?:location|address|based in|city)[:\s]+([A-Za-z\s,]+(?:,\s*[A-Z]{2})?)",
        r"\b([A-Z][a-z]+(?:,\s*[A-Z]{2})?)\b",
    ]
    for pat in patterns:
        match = re.search(pat, text[:500], re.IGNORECASE)
        if match:
            loc = match.group(1).strip()
            if 3 < len(loc) < 60:
                return loc
    return "Unknown"


# ---------------------------------------------------------------------------
# Recruiter: AI resume scoring
# ---------------------------------------------------------------------------

def score_resume_recruiter(
    job_title: str,
    job_description: str,
    resume_text: str,
) -> dict[str, Any]:
    """Score a resume for a recruiter screening session using Ollama.

    Args:
        job_title: Target job title.
        job_description: Full job description.
        resume_text: Extracted resume text.

    Returns:
        Dictionary with score, recommendation, strengths, weaknesses, skills.
    """
    truncated = resume_text[: config.RESUME_TEXT_MAX_CHARS]
    experience_years = extract_experience_years(truncated)
    location = extract_location(truncated)
    ats_score = calculate_ats_score(truncated, job_description, experience_years)
    predicted_salary = predict_salary_hybrid(truncated, experience_years)

    prompt = f"""Evaluate this resume for the job below. Return JSON with these exact keys:
{{
  "score": <float 0-100>,
  "recommendation": "<Strong Match|Good Match|Maybe|No Match>",
  "strengths": ["..."],
  "weaknesses": ["..."],
  "skills_found": ["..."]
}}

JOB TITLE: {job_title}
JOB DESCRIPTION:
{job_description}

RESUME:
{truncated}
"""
    ai = ollama_chat_json(prompt)

    score = float(max(0, min(100, ai.get("score", 50))))
    return {
        "score": round(score, 1),
        "ats_score": ats_score,
        "experience_years": experience_years,
        "location": location,
        "predicted_salary": predicted_salary.get("estimated_salary_range", "N/A"),
        "recommendation": ai.get("recommendation", "Maybe"),
        "strengths": ai.get("strengths", []) if isinstance(ai.get("strengths"), list) else [],
        "weaknesses": ai.get("weaknesses", []) if isinstance(ai.get("weaknesses"), list) else [],
        "skills_found": ai.get("skills_found", []) if isinstance(ai.get("skills_found"), list) else [],
    }


# ---------------------------------------------------------------------------
# Student: Resume analysis
# ---------------------------------------------------------------------------

def analyze_resume_student(resume_text: str, target_role: str = "") -> dict[str, Any]:
    """Analyze a student resume for ATS and improvement suggestions.

    Args:
        resume_text: Extracted resume text.
        target_role: Optional target job role for keyword matching.

    Returns:
        Dictionary with ATS score, missing keywords, and suggestions.
    """
    truncated = resume_text[: config.RESUME_TEXT_MAX_CHARS]
    job_desc = target_role or "general professional role"
    experience = extract_experience_years(truncated)
    ats = calculate_ats_score(truncated, job_desc, experience)

    prompt = f"""Analyze this resume for a student/job seeker. Return JSON:
{{
  "missing_keywords": ["keyword1", "keyword2"],
  "suggestions": ["suggestion1", "suggestion2"],
  "summary": "brief overall assessment"
}}

TARGET ROLE: {target_role or "General"}
RESUME:
{truncated}
"""
    ai = ollama_chat_json(prompt)

    return {
        "ats_score": ats,
        "experience_years": experience,
        "missing_keywords": ai.get("missing_keywords", []),
        "suggestions": ai.get("suggestions", []),
        "summary": ai.get("summary", ""),
    }


# ---------------------------------------------------------------------------
# Salary prediction (hybrid rule + Ollama)
# ---------------------------------------------------------------------------

def _rule_based_salary(experience_years: float, skills: list[str]) -> dict[str, str]:
    """Compute a baseline salary range using simple rules."""
    base = 45000
    base += experience_years * 8000
    premium_skills = {
        "python", "aws", "machine learning", "react", "kubernetes",
        "tensorflow", "pytorch", "docker", "java", "cloud",
    }
    skill_bonus = sum(
        3000 for s in skills if s.lower() in premium_skills
        or any(p in s.lower() for p in premium_skills)
    )
    mid = base + skill_bonus
    low = int(mid * 0.85)
    high = int(mid * 1.15)
    level = "Entry" if experience_years < 2 else "Mid" if experience_years < 5 else "Senior"
    return {
        "estimated_salary_range": f"${low:,} - ${high:,}",
        "market_level": level,
        "reasoning": (
            f"Rule-based estimate: {experience_years:.1f} years experience, "
            f"{len(skills)} skills detected."
        ),
    }


def predict_salary_hybrid(resume_text: str, experience_years: float | None = None) -> dict[str, str]:
    """Predict salary using rules refined by Ollama.

    Args:
        resume_text: Resume plain text.
        experience_years: Pre-computed experience or None to auto-detect.

    Returns:
        Dictionary with estimated_salary_range, market_level, reasoning.
    """
    exp = experience_years if experience_years is not None else extract_experience_years(resume_text)
    skills = _extract_keywords(resume_text)
    baseline = _rule_based_salary(exp, skills)

    prompt = f"""Refine this salary estimate based on the resume. Return JSON:
{{
  "estimated_salary_range": "{baseline['estimated_salary_range']}",
  "market_level": "{baseline['market_level']}",
  "reasoning": "your refined reasoning"
}}

EXPERIENCE: {exp} years
SKILLS: {', '.join(skills[:15])}
BASELINE: {baseline['estimated_salary_range']} ({baseline['market_level']})

RESUME (excerpt):
{resume_text[:3000]}
"""
    try:
        refined = ollama_chat_json(prompt)
        return {
            "estimated_salary_range": refined.get(
                "estimated_salary_range", baseline["estimated_salary_range"]
            ),
            "market_level": refined.get("market_level", baseline["market_level"]),
            "reasoning": refined.get("reasoning", baseline["reasoning"]),
        }
    except RuntimeError:
        return baseline


# ---------------------------------------------------------------------------
# GitHub analyzer
# ---------------------------------------------------------------------------

def analyze_github(url: str) -> dict[str, Any]:
    """Analyze a GitHub profile using the public API and Ollama evaluation.

    Args:
        url: GitHub profile URL (e.g. https://github.com/username).

    Returns:
        Dictionary with repo stats, languages, and LLM evaluation.
    """
    username_match = re.search(r"github\.com/([A-Za-z0-9_-]+)", url)
    if not username_match:
        raise ValueError("Invalid GitHub URL. Use format: https://github.com/username")

    username = username_match.group(1)
    api_base = "https://api.github.com"

    user_resp = requests.get(f"{api_base}/users/{username}", timeout=10)
    if user_resp.status_code == 404:
        raise ValueError(f"GitHub user '{username}' not found.")
    user_resp.raise_for_status()
    user_data = user_resp.json()

    repos_resp = requests.get(
        f"{api_base}/users/{username}/repos",
        params={"per_page": 100, "sort": "updated"},
        timeout=10,
    )
    repos_resp.raise_for_status()
    repos = repos_resp.json()

    languages: dict[str, int] = {}
    for repo in repos:
        lang = repo.get("language")
        if lang:
            languages[lang] = languages.get(lang, 0) + 1

    profile_summary = {
        "username": username,
        "public_repos": user_data.get("public_repos", len(repos)),
        "followers": user_data.get("followers", 0),
        "top_languages": dict(sorted(languages.items(), key=lambda x: x[1], reverse=True)[:8]),
        "bio": user_data.get("bio") or "",
    }

    prompt = f"""Evaluate this GitHub profile for hiring potential. Return JSON:
{{
  "overall_rating": "<Excellent|Good|Average|Needs Improvement>",
  "strengths": ["..."],
  "weaknesses": ["..."],
  "recommendations": ["..."],
  "summary": "brief evaluation"
}}

PROFILE DATA:
{json.dumps(profile_summary, indent=2)}
"""
    evaluation = ollama_chat_json(prompt)
    return {**profile_summary, "evaluation": evaluation}


# ---------------------------------------------------------------------------
# LinkedIn analyzer
# ---------------------------------------------------------------------------

def analyze_linkedin(profile_text: str) -> dict[str, Any]:
    """Improve a LinkedIn headline and summary using Ollama.

    Args:
        profile_text: Pasted LinkedIn profile text.

    Returns:
        Dictionary with improved headline, summary, and tips.
    """
    if not profile_text.strip():
        raise ValueError("Please paste your LinkedIn profile text.")

    prompt = f"""Improve this LinkedIn profile. Return JSON:
{{
  "current_headline": "extracted or inferred headline",
  "improved_headline": "better headline",
  "current_summary": "extracted or inferred summary",
  "improved_summary": "better summary",
  "tips": ["tip1", "tip2"]
}}

PROFILE TEXT:
{profile_text[:5000]}
"""
    return ollama_chat_json(prompt)


# ---------------------------------------------------------------------------
# Career coach chat
# ---------------------------------------------------------------------------

def career_coach_chat(user_message: str, history: list[dict[str, str]]) -> str:
    """Send a career coaching message to Ollama with conversation history.

    Args:
        user_message: The student's message.
        history: Prior messages as list of {role, content} dicts.

    Returns:
        Assistant reply text.
    """
    import ollama

    is_running, err = check_ollama_running()
    if not is_running:
        raise RuntimeError(err)

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are a friendly, expert career coach. Give practical, "
                "actionable advice on resumes, interviews, job search, and skills."
            ),
        },
        *history,
        {"role": "user", "content": user_message},
    ]

    try:
        response = ollama.chat(model=config.OLLAMA_MODEL, messages=messages)
        return response["message"]["content"]
    except Exception as exc:
        raise RuntimeError(
            OLLAMA_NOT_RUNNING_MSG if "connection" in str(exc).lower() else str(exc)
        ) from exc


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def candidates_to_csv(candidates: list[Any], shortlisted_only: bool = False) -> bytes:
    """Convert candidate records to CSV bytes.

    Args:
        candidates: List of Candidate ORM objects.
        shortlisted_only: If True, include only shortlisted candidates.

    Returns:
        UTF-8 encoded CSV bytes.
    """
    rows = []
    for c in candidates:
        if shortlisted_only and not c.shortlisted:
            continue
        rows.append(
            {
                "filename": c.filename,
                "score": c.score,
                "ats_score": c.ats_score,
                "experience_years": c.experience_years,
                "location": c.location,
                "predicted_salary": c.predicted_salary,
                "recommendation": c.recommendation,
                "shortlisted": c.shortlisted,
                "strengths": "; ".join(from_json_str(c.strengths)),
                "weaknesses": "; ".join(from_json_str(c.weaknesses)),
                "skills_found": "; ".join(from_json_str(c.skills_found)),
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
