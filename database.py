"""SQLAlchemy ORM models and database session management."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from config import DATABASE_URL


def _utcnow() -> datetime:
    """Return the current UTC datetime (timezone-aware)."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Screening(Base):
    """A recruiter screening session tied to a job posting."""

    __tablename__ = "screenings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_title = Column(String(255), nullable=False)
    job_description = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    candidates = relationship(
        "Candidate",
        back_populates="screening",
        cascade="all, delete-orphan",
        order_by="Candidate.score.desc()",
    )


class Candidate(Base):
    """A candidate resume evaluated within a screening session."""

    __tablename__ = "candidates"

    id = Column(Integer, primary_key=True, autoincrement=True)
    screening_id = Column(
        Integer,
        ForeignKey("screenings.id", ondelete="CASCADE"),
        nullable=False,
    )
    filename = Column(String(512), nullable=False)
    text = Column(Text, nullable=False)
    score = Column(Float, nullable=False, default=0.0)
    ats_score = Column(Float, nullable=False, default=0.0)
    experience_years = Column(Float, nullable=False, default=0.0)
    location = Column(String(255), nullable=False, default="Unknown")
    predicted_salary = Column(String(128), nullable=False, default="N/A")
    recommendation = Column(String(64), nullable=False, default="Maybe")
    strengths = Column(Text, nullable=False, default="[]")
    weaknesses = Column(Text, nullable=False, default="[]")
    skills_found = Column(Text, nullable=False, default="[]")
    shortlisted = Column(Boolean, nullable=False, default=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    screening = relationship("Screening", back_populates="candidates")

    __table_args__ = (
        Index("ix_candidates_score_desc", score.desc()),
        Index("ix_candidates_ats_score_desc", ats_score.desc()),
        Index("ix_candidates_shortlisted", "shortlisted"),
        Index("ix_candidates_screening_id", "screening_id"),
    )


engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
    pool_pre_ping=True,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    """Enable WAL mode and foreign keys for SQLite."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_db() -> None:
    """Create all database tables if they do not exist."""
    Base.metadata.create_all(bind=engine)


def get_session() -> Generator[Session, None, None]:
    """Yield a database session and ensure it is closed afterward."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
