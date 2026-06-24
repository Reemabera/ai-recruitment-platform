"""Analytics dashboard helpers and Plotly chart builders."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config
from utils import from_json_str


def compute_recruiter_metrics(candidates: list[Any]) -> dict[str, Any]:
    """Compute summary metrics for the recruiter dashboard.

    Args:
        candidates: List of Candidate ORM objects.

    Returns:
        Dictionary with total, avg_score, strong_match_pct, and raw data lists.
    """
    if not candidates:
        return {
            "total": 0,
            "avg_score": 0.0,
            "strong_match_pct": 0.0,
            "scores": [],
            "ats_scores": [],
            "experience_years": [],
            "skills_count": {},
            "shortlisted_count": 0,
            "not_shortlisted_count": 0,
        }

    scores = [c.score for c in candidates]
    ats_scores = [c.ats_score for c in candidates]
    exp_years = [c.experience_years for c in candidates]
    strong = sum(
        1 for c in candidates
        if c.recommendation in ("Strong Match", "Strong Hire") or c.score >= 80
    )
    skills_count: dict[str, int] = {}
    shortlisted = sum(1 for c in candidates if c.shortlisted)

    for c in candidates:
        for skill in from_json_str(c.skills_found):
            key = str(skill).strip()
            if key:
                skills_count[key] = skills_count.get(key, 0) + 1

    return {
        "total": len(candidates),
        "avg_score": round(sum(scores) / len(scores), 1),
        "strong_match_pct": round(strong / len(candidates) * 100, 1),
        "scores": scores,
        "ats_scores": ats_scores,
        "experience_years": exp_years,
        "skills_count": skills_count,
        "shortlisted_count": shortlisted,
        "not_shortlisted_count": len(candidates) - shortlisted,
    }


def build_score_histogram(scores: list[float]) -> go.Figure:
    """Build a score distribution histogram."""
    if not scores:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False)
        return fig

    fig = px.histogram(
        x=scores,
        nbins=min(20, max(5, len(scores))),
        labels={"x": "Score", "y": "Count"},
        color_discrete_sequence=[config.COLOR_PRIMARY],
    )
    fig.update_layout(
        showlegend=False,
        xaxis_range=[0, 100],
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="white",
    )
    return fig


def build_ats_histogram(ats_scores: list[float]) -> go.Figure:
    """Build an ATS score distribution chart."""
    if not ats_scores:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False)
        return fig

    fig = px.histogram(
        x=ats_scores,
        nbins=min(20, max(5, len(ats_scores))),
        labels={"x": "ATS Score", "y": "Count"},
        color_discrete_sequence=[config.COLOR_SUCCESS],
    )
    fig.update_layout(
        showlegend=False,
        xaxis_range=[0, 100],
        margin=dict(l=20, r=20, t=30, b=20),
        plot_bgcolor="white",
    )
    return fig


def build_experience_chart(experience_years: list[float]) -> go.Figure:
    """Build an experience years bar chart."""
    if not experience_years:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False)
        return fig

    df = pd.DataFrame({"Experience (years)": experience_years})
    fig = px.histogram(
        df,
        x="Experience (years)",
        nbins=min(15, max(5, len(experience_years))),
        color_discrete_sequence=[config.COLOR_WARNING],
    )
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=20), plot_bgcolor="white")
    return fig


def build_top_skills_chart(skills_count: dict[str, int], limit: int = 15) -> go.Figure:
    """Build a horizontal bar chart of top skills."""
    if not skills_count:
        fig = go.Figure()
        fig.add_annotation(text="No skills data", showarrow=False)
        return fig

    top = sorted(skills_count.items(), key=lambda x: x[1], reverse=True)[:limit]
    df = pd.DataFrame(top, columns=["Skill", "Count"])
    fig = px.bar(
        df,
        x="Count",
        y="Skill",
        orientation="h",
        color="Count",
        color_continuous_scale=["#dbeafe", config.COLOR_PRIMARY],
    )
    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        margin=dict(l=20, r=20, t=30, b=20),
        showlegend=False,
        plot_bgcolor="white",
    )
    return fig


def build_shortlisted_pie(shortlisted: int, not_shortlisted: int) -> go.Figure:
    """Build a pie chart of shortlisted vs not shortlisted candidates."""
    if shortlisted + not_shortlisted == 0:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False)
        return fig

    fig = px.pie(
        names=["Shortlisted", "Not Shortlisted"],
        values=[shortlisted, not_shortlisted],
        color_discrete_sequence=[config.COLOR_SUCCESS, "#94a3b8"],
        hole=0.4,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=30, b=20))
    return fig
