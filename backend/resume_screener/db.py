"""Tables: jobs, candidates, entities, fit_reports, recruiter_actions, agent_runs.
Postgres (Neon) in production, SQLite in tests."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    required_skills: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    candidates: Mapped[list["Candidate"]] = relationship(
        back_populates="job", cascade="all, delete-orphan", order_by="Candidate.id"
    )


class Candidate(Base):
    __tablename__ = "candidates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(100))
    source: Mapped[str] = mapped_column(String(10), default="paste")  # paste | pdf
    resume_text: Mapped[str] = mapped_column(Text)
    # new | shortlisted | invited | rejected. invited/rejected are set only when the recruiter
    # confirms a drafted action in the UI, never by the agent.
    status: Mapped[str] = mapped_column(String(20), default="new")
    github_url: Mapped[str | None] = mapped_column(String(200), nullable=True)
    s3_key: Mapped[str | None] = mapped_column(String(300), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    job: Mapped[Job] = relationship(back_populates="candidates")
    entities: Mapped[list["Entity"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan", order_by="Entity.start"
    )
    fit_reports: Mapped[list["FitReport"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan", order_by="FitReport.id"
    )


class Entity(Base):
    __tablename__ = "entities"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(20))
    text: Mapped[str] = mapped_column(String(300))
    start: Mapped[int] = mapped_column(Integer)
    end: Mapped[int] = mapped_column(Integer)
    candidate: Mapped[Candidate] = relationship(back_populates="entities")


class FitReport(Base):
    """Cached LLM answer. input_hash covers the model and the full prompt."""
    __tablename__ = "fit_reports"
    __table_args__ = (UniqueConstraint("candidate_id", "input_hash"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    input_hash: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(String(100))
    summary: Mapped[str] = mapped_column(Text)
    questions: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    candidate: Mapped[Candidate] = relationship(back_populates="fit_reports")


class RecruiterAction(Base):
    """An outreach email drafted by the agent. Nothing is sent and the candidate's status does
    not change until the recruiter confirms it."""
    __tablename__ = "recruiter_actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    candidate_id: Mapped[int] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    action_type: Mapped[str] = mapped_column(String(30))  # interview_invite | rejection
    subject: Mapped[str] = mapped_column(String(300))
    body: Mapped[str] = mapped_column(Text)
    slots: Mapped[list] = mapped_column(JSON, default=list)
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft | confirmed | discarded
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    candidate: Mapped[Candidate] = relationship()


class AgentRun(Base):
    """One recruiter question to the agent, with its tool trace. Also the answer cache:
    input_hash covers the model, the question and a fingerprint of the job's pool."""
    __tablename__ = "agent_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)
    trace: Mapped[list] = mapped_column(JSON, default=list)
    steps: Mapped[int] = mapped_column(Integer)
    stopped_reason: Mapped[str] = mapped_column(String(20))
    input_hash: Mapped[str] = mapped_column(String(64), index=True)
    model: Mapped[str] = mapped_column(String(100))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


# Columns added after the first release. create_all() does not alter existing tables,
# so a database made by an older version gets them here.
_NEW_COLUMNS = {
    "candidates": {
        "status": "VARCHAR(20) NOT NULL DEFAULT 'new'",
        "github_url": "VARCHAR(200)",
        "s3_key": "VARCHAR(300)",
    },
}


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(engine)
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, columns in _NEW_COLUMNS.items():
            have = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in columns.items():
                if name not in have:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
