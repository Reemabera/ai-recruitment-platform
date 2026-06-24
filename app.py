"""AI Recruitment & Career Intelligence Platform — main Streamlit app."""

from __future__ import annotations

from typing import Any

import streamlit as st
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import joinedload

import config
from analytics import (
    build_ats_histogram,
    build_experience_chart,
    build_score_histogram,
    build_shortlisted_pie,
    build_top_skills_chart,
    compute_recruiter_metrics,
)
from database import Candidate, Screening, SessionLocal, init_db
from utils import (
    OLLAMA_NOT_RUNNING_MSG,
    analyze_github,
    analyze_linkedin,
    analyze_resume_student,
    candidates_to_csv,
    career_coach_chat,
    check_ollama_running,
    extract_text_from_pdf,
    from_json_str,
    predict_salary_hybrid,
    score_badge_color,
    score_resume_recruiter,
    to_json_str,
    validate_uploaded_file,
)

# ---------------------------------------------------------------------------
# Page config & global CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Recruitment Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .main-header {{
        color: {config.COLOR_PRIMARY};
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }}
    .score-badge {{
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        color: white;
        font-weight: 700;
        font-size: 1rem;
    }}
    .card-container {{
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }}
    div[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #eff6ff 0%, #f8fafc 100%);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state() -> None:
    """Initialize Streamlit session state defaults."""
    defaults: dict[str, Any] = {
        "portal": "Recruiter",
        "active_screening_id": None,
        "active_candidates": [],
        "active_job_title": "",
        "active_job_description": "",
        "coach_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_resource
def _init_db() -> bool:
    """Initialize database once per app lifecycle."""
    init_db()
    return True


def _session() -> Any:
    """Return a new DB session."""
    return SessionLocal()


# ---------------------------------------------------------------------------
# Database operations
# ---------------------------------------------------------------------------

def fetch_recent_screenings(limit: int = config.SIDEBAR_SCREENINGS_LIMIT) -> list[Screening]:
    """Fetch recent screening sessions."""
    session = _session()
    try:
        return (
            session.query(Screening)
            .order_by(Screening.created_at.desc())
            .limit(limit)
            .all()
        )
    finally:
        session.close()


def fetch_screening(screening_id: int) -> Screening | None:
    """Load a screening with its candidates."""
    session = _session()
    try:
        return (
            session.query(Screening)
            .options(joinedload(Screening.candidates))
            .filter(Screening.id == screening_id)
            .first()
        )
    finally:
        session.close()


def save_screening(
    job_title: str,
    job_description: str,
    results: list[dict[str, Any]],
) -> int | None:
    """Persist a screening and all candidate results."""
    session = _session()
    try:
        screening = Screening(job_title=job_title, job_description=job_description)
        session.add(screening)
        session.flush()

        for r in results:
            ai = r["ai_result"]
            session.add(
                Candidate(
                    screening_id=screening.id,
                    filename=r["filename"],
                    text=r["text"],
                    score=ai["score"],
                    ats_score=ai["ats_score"],
                    experience_years=ai["experience_years"],
                    location=ai["location"],
                    predicted_salary=ai["predicted_salary"],
                    recommendation=ai["recommendation"],
                    strengths=to_json_str(ai["strengths"]),
                    weaknesses=to_json_str(ai["weaknesses"]),
                    skills_found=to_json_str(ai["skills_found"]),
                    shortlisted=False,
                )
            )
        session.commit()
        return screening.id
    except SQLAlchemyError as exc:
        session.rollback()
        st.error(f"Database error: {exc}")
        return None
    finally:
        session.close()


def toggle_shortlist(candidate_id: int, value: bool) -> None:
    """Update the shortlisted flag for a candidate."""
    session = _session()
    try:
        candidate = session.query(Candidate).filter(Candidate.id == candidate_id).first()
        if candidate:
            candidate.shortlisted = value
            session.commit()
    except SQLAlchemyError as exc:
        session.rollback()
        st.error(f"Database error: {exc}")
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> None:
    """Render sidebar navigation and Ollama status."""
    st.sidebar.markdown("## 🎯 AI Recruitment")
    st.sidebar.caption("Fully local · Powered by Ollama (llama3)")

    ollama_ok, ollama_err = check_ollama_running()
    if ollama_ok:
        st.sidebar.success("✅ Ollama is running")
    else:
        st.sidebar.error(f"❌ {ollama_err}")

    st.sidebar.divider()

    portal = st.sidebar.radio(
        "Select Portal",
        ["Recruiter", "Student"],
        index=0 if st.session_state.portal == "Recruiter" else 1,
    )
    st.session_state.portal = portal

    if portal == "Recruiter":
        st.sidebar.subheader("Past Screenings")
        screenings = fetch_recent_screenings()
        if not screenings:
            st.sidebar.info("No screenings yet.")
        else:
            for s in screenings:
                created = s.created_at
                if created and created.tzinfo:
                    created = created.replace(tzinfo=None)
                label = f"{s.job_title}\n{created.strftime('%Y-%m-%d %H:%M') if created else ''}"
                if st.sidebar.button(label, key=f"scr_{s.id}", use_container_width=True):
                    loaded = fetch_screening(s.id)
                    if loaded:
                        st.session_state.active_screening_id = loaded.id
                        st.session_state.active_job_title = loaded.job_title
                        st.session_state.active_job_description = loaded.job_description
                        st.session_state.active_candidates = list(loaded.candidates)
                        st.rerun()


# ---------------------------------------------------------------------------
# Recruiter Portal
# ---------------------------------------------------------------------------

def render_recruiter_portal() -> None:
    """Render the recruiter portal with screening, dashboard, and export."""
    st.markdown('<p class="main-header">Recruiter Portal</p>', unsafe_allow_html=True)
    st.caption("Screen resumes, rank candidates, and export shortlists.")

    tab_screen, tab_dash, tab_export = st.tabs(
        ["📋 Resume Screening", "📊 Dashboard", "📥 Export"]
    )

    with tab_screen:
        _render_recruiter_screening()
    with tab_dash:
        _render_recruiter_dashboard()
    with tab_export:
        _render_recruiter_export()


def _render_recruiter_screening() -> None:
    """Resume upload, AI scoring, ranking, and filtering."""
    col1, col2 = st.columns([1, 2])
    with col1:
        job_title = st.text_input("Job Title *", value=st.session_state.active_job_title)
    with col2:
        job_description = st.text_area(
            "Job Description *",
            value=st.session_state.active_job_description,
            height=120,
        )

    uploaded = st.file_uploader(
        "Upload Resumes (PDF, max 20 files, 10 MB each)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded and len(uploaded) > config.MAX_FILES:
        st.warning(f"Only the first {config.MAX_FILES} files will be processed.")
        uploaded = uploaded[: config.MAX_FILES]

    if st.button("🚀 Screen Resumes", type="primary"):
        _process_recruiter_screening(job_title, job_description, uploaded)

    candidates = st.session_state.active_candidates
    if not candidates:
        return

    st.divider()
    st.subheader(f"Results — {st.session_state.active_job_title}")

    # Filters & sort
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        min_score = st.slider("Min Score", 0, 100, 0)
    with fc2:
        min_exp = st.slider("Min Experience (yrs)", 0.0, 20.0, 0.0, 0.5)
    with fc3:
        skill_search = st.text_input("Skill Search", placeholder="e.g. Python")
    with fc4:
        sort_by = st.selectbox("Sort By", ["Score", "Experience", "ATS Score"])

    filtered = _filter_candidates(candidates, min_score, min_exp, skill_search)
    filtered = _sort_candidates(filtered, sort_by)

    st.caption(f"Showing {len(filtered)} of {len(candidates)} candidates")

    for rank, c in enumerate(filtered, 1):
        _render_candidate_card(rank, c)


def _process_recruiter_screening(
    job_title: str,
    job_description: str,
    uploaded: list | None,
) -> None:
    """Validate inputs and run the screening pipeline."""
    if not job_title.strip():
        st.error("Please enter a job title.")
        return
    if not job_description.strip():
        st.error("Please enter a job description.")
        return
    if not uploaded:
        st.error("Please upload at least one PDF resume.")
        return

    ollama_ok, ollama_err = check_ollama_running()
    if not ollama_ok:
        st.error(ollama_err)
        return

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    progress = st.progress(0, text="Starting…")

    for idx, file in enumerate(uploaded):
        progress.progress(idx / len(uploaded), text=f"Processing {file.name}…")
        try:
            data = file.read()
            ok, msg = validate_uploaded_file(file.name, data)
            if not ok:
                errors.append(msg)
                continue
            text = extract_text_from_pdf(data)
            if len(text.strip()) < 50:
                errors.append(f"'{file.name}': Text too short to analyze.")
                continue
            ai_result = score_resume_recruiter(
                job_title.strip(), job_description.strip(), text
            )
            results.append({"filename": file.name, "text": text, "ai_result": ai_result})
        except ValueError as exc:
            errors.append(f"'{file.name}': {exc}")
        except RuntimeError as exc:
            errors.append(f"'{file.name}': {exc}")
        except Exception as exc:
            errors.append(f"'{file.name}': Unexpected error — {exc}")

    progress.progress(1.0, text="Done!")

    if errors:
        with st.expander(f"⚠️ {len(errors)} issue(s)", expanded=not results):
            for e in errors:
                st.warning(e)

    if not results:
        st.error("No resumes were successfully processed.")
        return

    sid = save_screening(job_title.strip(), job_description.strip(), results)
    if sid is None:
        return

    loaded = fetch_screening(sid)
    st.session_state.active_screening_id = sid
    st.session_state.active_job_title = job_title.strip()
    st.session_state.active_job_description = job_description.strip()
    st.session_state.active_candidates = list(loaded.candidates) if loaded else []
    st.success(f"Screened {len(results)} candidate(s). Screening ID: {sid}")


def _filter_candidates(
    candidates: list[Candidate],
    min_score: int,
    min_exp: float,
    skill_search: str,
) -> list[Candidate]:
    """Apply score, experience, and skill filters."""
    out = candidates
    out = [c for c in out if c.score >= min_score]
    out = [c for c in out if c.experience_years >= min_exp]
    if skill_search.strip():
        needle = skill_search.strip().lower()
        out = [
            c for c in out
            if needle in " ".join(from_json_str(c.skills_found)).lower()
            or needle in c.text.lower()
        ]
    return out


def _sort_candidates(candidates: list[Candidate], sort_by: str) -> list[Candidate]:
    """Sort candidates by the selected field."""
    key_map = {
        "Score": lambda c: c.score,
        "Experience": lambda c: c.experience_years,
        "ATS Score": lambda c: c.ats_score,
    }
    return sorted(candidates, key=key_map.get(sort_by, lambda c: c.score), reverse=True)


def _render_candidate_card(rank: int, c: Candidate) -> None:
    """Render a single ranked candidate card with shortlist toggle."""
    color = score_badge_color(c.score)
    with st.container():
        cols = st.columns([0.4, 2.5, 0.8, 0.8, 0.8, 0.8, 0.8])
        cols[0].markdown(f"**#{rank}**")
        cols[1].markdown(f"**{c.filename}**")
        cols[2].markdown(
            f'<span class="score-badge" style="background:{color}">{c.score:.0f}</span>',
            unsafe_allow_html=True,
        )
        cols[3].caption(f"ATS: {c.ats_score:.0f}")
        cols[4].caption(f"Exp: {c.experience_years:.1f}y")
        cols[5].caption(c.recommendation)
        shortlist = cols[6].checkbox(
            "Shortlist",
            value=c.shortlisted,
            key=f"sl_{c.id}",
        )
        if shortlist != c.shortlisted:
            toggle_shortlist(c.id, shortlist)
            c.shortlisted = shortlist

        with st.expander(f"Details — {c.filename}"):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Score", f"{c.score:.1f}")
            m2.metric("ATS", f"{c.ats_score:.1f}")
            m3.metric("Experience", f"{c.experience_years:.1f} yrs")
            m4.metric("Salary Est.", c.predicted_salary)

            st.markdown(f"**Location:** {c.location}")
            st.markdown("**Strengths**")
            for s in from_json_str(c.strengths):
                st.markdown(f"- ✅ {s}")
            st.markdown("**Weaknesses**")
            for w in from_json_str(c.weaknesses):
                st.markdown(f"- ⚠️ {w}")
            st.markdown("**Skills**")
            skills = from_json_str(c.skills_found)
            if skills:
                st.markdown(" ".join(f"`{s}`" for s in skills))


def _render_recruiter_dashboard() -> None:
    """Render recruiter analytics dashboard."""
    candidates = st.session_state.active_candidates
    if not candidates:
        st.info("Run a screening or select a past screening from the sidebar.")
        return

    metrics = compute_recruiter_metrics(candidates)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Candidates", metrics["total"])
    m2.metric("Avg Score", f"{metrics['avg_score']:.1f}")
    m3.metric("Strong Match %", f"{metrics['strong_match_pct']:.1f}%")

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_score_histogram(metrics["scores"]), use_container_width=True)
    with c2:
        st.plotly_chart(build_ats_histogram(metrics["ats_scores"]), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            build_experience_chart(metrics["experience_years"]),
            use_container_width=True,
        )
    with c4:
        st.plotly_chart(
            build_shortlisted_pie(
                metrics["shortlisted_count"],
                metrics["not_shortlisted_count"],
            ),
            use_container_width=True,
        )

    st.plotly_chart(
        build_top_skills_chart(metrics["skills_count"], config.TOP_SKILLS_LIMIT),
        use_container_width=True,
    )


def _render_recruiter_export() -> None:
    """Render CSV export buttons."""
    candidates = st.session_state.active_candidates
    if not candidates:
        st.info("No candidates to export.")
        return

    job = st.session_state.active_job_title.replace(" ", "_") or "screening"
    sid = st.session_state.active_screening_id or "new"

    st.download_button(
        "📥 Export All (CSV)",
        data=candidates_to_csv(candidates, shortlisted_only=False),
        file_name=f"all_candidates_{sid}_{job}.csv",
        mime="text/csv",
    )
    st.download_button(
        "📥 Export Shortlisted (CSV)",
        data=candidates_to_csv(candidates, shortlisted_only=True),
        file_name=f"shortlisted_{sid}_{job}.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Student Portal
# ---------------------------------------------------------------------------

def render_student_portal() -> None:
    """Render the student career intelligence portal."""
    st.markdown('<p class="main-header">Student Portal</p>', unsafe_allow_html=True)
    st.caption("Analyze your resume, predict salary, and get AI career coaching.")

    tab_resume, tab_salary, tab_coach, tab_github, tab_linkedin = st.tabs(
        [
            "📄 Resume Analysis",
            "💰 Salary Prediction",
            "🤖 Career Coach",
            "🐙 GitHub Analyzer",
            "💼 LinkedIn Analyzer",
        ]
    )

    with tab_resume:
        _render_student_resume()
    with tab_salary:
        _render_student_salary()
    with tab_coach:
        _render_career_coach()
    with tab_github:
        _render_github_analyzer()
    with tab_linkedin:
        _render_linkedin_analyzer()


def _check_ollama_or_warn() -> bool:
    """Show error if Ollama is not running."""
    ok, err = check_ollama_running()
    if not ok:
        st.error(err)
    return ok


def _render_student_resume() -> None:
    """Student resume ATS analysis."""
    target_role = st.text_input("Target Role (optional)", placeholder="e.g. Data Analyst")
    uploaded = st.file_uploader("Upload Your Resume (PDF)", type=["pdf"], key="student_resume")

    if st.button("Analyze Resume", type="primary"):
        if not uploaded:
            st.error("Please upload a PDF resume.")
            return
        if not _check_ollama_or_warn():
            return
        try:
            data = uploaded.read()
            ok, msg = validate_uploaded_file(uploaded.name, data)
            if not ok:
                st.error(msg)
                return
            text = extract_text_from_pdf(data)
            result = analyze_resume_student(text, target_role)
            color = score_badge_color(result["ats_score"])
            st.markdown(
                f'ATS Score: <span class="score-badge" style="background:{color}">'
                f'{result["ats_score"]:.0f}</span>',
                unsafe_allow_html=True,
            )
            st.metric("Experience Detected", f"{result['experience_years']:.1f} years")
            st.markdown(f"**Summary:** {result['summary']}")
            st.markdown("**Missing Keywords**")
            for kw in result["missing_keywords"]:
                st.markdown(f"- ❌ {kw}")
            st.markdown("**Improvement Suggestions**")
            for tip in result["suggestions"]:
                st.markdown(f"- 💡 {tip}")
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


def _render_student_salary() -> None:
    """Salary prediction from resume."""
    uploaded = st.file_uploader("Upload Resume for Salary Estimate (PDF)", type=["pdf"], key="salary_resume")

    if st.button("Predict Salary", type="primary"):
        if not uploaded:
            st.error("Please upload a PDF resume.")
            return
        if not _check_ollama_or_warn():
            return
        try:
            data = uploaded.read()
            ok, msg = validate_uploaded_file(uploaded.name, data)
            if not ok:
                st.error(msg)
                return
            text = extract_text_from_pdf(data)
            result = predict_salary_hybrid(text)
            st.metric("Estimated Range", result["estimated_salary_range"])
            st.metric("Market Level", result["market_level"])
            st.info(result["reasoning"])
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


def _render_career_coach() -> None:
    """AI career coach chat interface."""
    st.markdown("Ask anything about careers, interviews, resumes, or skills.")

    for msg in st.session_state.coach_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask your career coach…"):
        if not _check_ollama_or_warn():
            return
        st.session_state.coach_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        try:
            history = [
                m for m in st.session_state.coach_history[:-1]
                if m["role"] in ("user", "assistant")
            ]
            reply = career_coach_chat(prompt, history)
            st.session_state.coach_history.append({"role": "assistant", "content": reply})
            with st.chat_message("assistant"):
                st.markdown(reply)
        except RuntimeError as exc:
            st.error(str(exc))

    if st.session_state.coach_history and st.button("Clear Chat"):
        st.session_state.coach_history = []
        st.rerun()


def _render_github_analyzer() -> None:
    """GitHub profile analyzer."""
    url = st.text_input("GitHub Profile URL", placeholder="https://github.com/username")

    if st.button("Analyze GitHub", type="primary"):
        if not url.strip():
            st.error("Please enter a GitHub URL.")
            return
        if not _check_ollama_or_warn():
            return
        try:
            result = analyze_github(url.strip())
            c1, c2, c3 = st.columns(3)
            c1.metric("Public Repos", result["public_repos"])
            c2.metric("Followers", result["followers"])
            c3.metric("Rating", result["evaluation"].get("overall_rating", "N/A"))

            st.markdown("**Top Languages**")
            for lang, count in result.get("top_languages", {}).items():
                st.markdown(f"- `{lang}`: {count} repos")

            ev = result["evaluation"]
            st.markdown(f"**Summary:** {ev.get('summary', '')}")
            st.markdown("**Strengths**")
            for s in ev.get("strengths", []):
                st.markdown(f"- ✅ {s}")
            st.markdown("**Recommendations**")
            for r in ev.get("recommendations", []):
                st.markdown(f"- 💡 {r}")
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


def _render_linkedin_analyzer() -> None:
    """LinkedIn profile text analyzer."""
    profile_text = st.text_area(
        "Paste Your LinkedIn Profile Text",
        height=200,
        placeholder="Copy and paste your headline, summary, experience…",
    )

    if st.button("Improve LinkedIn Profile", type="primary"):
        if not profile_text.strip():
            st.error("Please paste your LinkedIn profile text.")
            return
        if not _check_ollama_or_warn():
            return
        try:
            result = analyze_linkedin(profile_text)
            st.markdown("**Improved Headline**")
            st.success(result.get("improved_headline", ""))
            st.markdown("**Improved Summary**")
            st.success(result.get("improved_summary", ""))
            st.markdown("**Tips**")
            for tip in result.get("tips", []):
                st.markdown(f"- 💡 {tip}")
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Application entry point."""
    _init_db()
    _init_state()
    render_sidebar()

    if st.session_state.portal == "Recruiter":
        render_recruiter_portal()
    else:
        render_student_portal()


if __name__ == "__main__":
    main()
