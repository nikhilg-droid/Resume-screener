"""HTTP API. Every route is under /api. In production it runs on AWS Lambda behind a Function
URL (lambda_handler.py) and the React app on Vercel calls it cross-origin, so CORS allows only
the configured front-end origins. It can also run as a Vercel function (api/index.py)."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from . import deps
from .agent.loop import MAX_STEPS, agent_input_hash, run_agent
from .agent.tools import ToolContext
from .config import get_settings, llm_model_name
from .db import AgentRun, Candidate, Entity, FitReport, Job, RecruiterAction
from .github import find_github_url
from .llm import LLMError, build_fit_messages, fit_input_hash, parse_fit_report
from .matching import job_skills, match_skills, normalize_skill
from .ner import WordTagger, extract_entities
from .pdf import PdfError, pdf_to_text
from .privacy import candidate_ref, scrub_pii
from .profiles import entity_groups, skills_from_text, years_experience
from .storage import MAX_S3_PDF_BYTES, StorageError, upload_key, valid_upload_key

app = FastAPI(title="Resume Screener API")

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.allowed_origins,
    allow_origin_regex=_settings.allowed_origin_regex,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
    max_age=600,
)

MAX_TEXT = 30_000


# ---------- request bodies ----------

def _not_blank(v: str) -> str:
    v = v.strip()
    if not v:
        raise ValueError("must not be blank")
    return v


class JobIn(BaseModel):
    title: str = Field(max_length=200)
    description: str = Field(max_length=MAX_TEXT)
    required_skills: list[str] | None = None

    _strip = field_validator("title", "description")(_not_blank)


class JobPatch(BaseModel):
    title: str | None = Field(default=None, max_length=200)
    required_skills: list[str] | None = None


class CandidateIn(BaseModel):
    resume_text: str = Field(max_length=MAX_TEXT)
    label: str | None = Field(default=None, max_length=100)

    _strip = field_validator("resume_text")(_not_blank)


class CandidatePatch(BaseModel):
    # invited / rejected come only from confirming a drafted action
    status: Literal["new", "shortlisted"]


class UploadFileIn(BaseModel):
    filename: str = Field(min_length=1, max_length=200)


class UploadsIn(BaseModel):
    files: list[UploadFileIn] = Field(min_length=1, max_length=50)


class S3FileIn(BaseModel):
    key: str = Field(max_length=300)
    filename: str = Field(min_length=1, max_length=200)


class S3BatchIn(BaseModel):
    # Small batches keep each request well inside the Lambda timeout; the UI sends several.
    files: list[S3FileIn] = Field(min_length=1, max_length=10)


class AgentIn(BaseModel):
    question: str = Field(max_length=2000)
    fresh: bool = False

    _strip = field_validator("question")(_not_blank)


class ActionPatch(BaseModel):
    subject: str | None = Field(default=None, max_length=300)
    body: str | None = Field(default=None, max_length=10_000)


# ---------- helpers ----------

def dedupe_skills(skills: list[str]) -> list[str]:
    out, seen = [], set()
    for s in skills:
        s = s.strip()
        key = normalize_skill(s)
        if key and key not in seen:
            seen.add(key)
            out.append(s)
    return out


def job_out(job: Job, candidate_count: int) -> dict:
    return {
        "id": job.id,
        "title": job.title,
        "description": job.description,
        "required_skills": job.required_skills,
        "created_at": job.created_at.isoformat(),
        "candidate_count": candidate_count,
    }


def fit_report_out(r: FitReport, cached: bool | None = None) -> dict:
    out = {"summary": r.summary, "questions": r.questions, "model": r.model,
           "created_at": r.created_at.isoformat()}
    if cached is not None:
        out["cached"] = cached
    return out


def candidate_summary(c: Candidate) -> dict:
    groups = entity_groups(c)
    m = match_skills(c.job.required_skills, groups["SKILL"])
    return {
        "id": c.id,
        "ref": candidate_ref(c.id),
        "job_id": c.job_id,
        "label": c.label,
        "source": c.source,
        "status": c.status,
        "github_url": c.github_url,
        "created_at": c.created_at.isoformat(),
        "entity_groups": groups,
        "years_experience": years_experience(groups),
        "match": {"score": m.score, "matched": m.matched, "missing": m.missing},
        "has_fit_report": bool(c.fit_reports),
        "skills_from_text": skills_from_text(c),  # found by the dictionary backstop, not the model
    }


def candidate_detail(c: Candidate) -> dict:
    return {
        **candidate_summary(c),
        "resume_text": c.resume_text,
        "entities": [{"label": e.label, "text": e.text, "start": e.start, "end": e.end} for e in c.entities],
        "fit_report": fit_report_out(c.fit_reports[-1]) if c.fit_reports else None,
    }


def get_job_or_404(db: Session, job_id: int) -> Job:
    job = db.get(Job, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


def get_candidate_or_404(db: Session, candidate_id: int) -> Candidate:
    c = db.get(Candidate, candidate_id)
    if c is None:
        raise HTTPException(404, "candidate not found")
    return c


def save_candidate(db: Session, job: Job, text: str, label: str | None, source: str,
                   tagger: WordTagger, s3_key: str | None = None) -> Candidate:
    spans = extract_entities(text, tagger)
    count = db.scalar(select(func.count()).select_from(Candidate).where(Candidate.job_id == job.id))
    c = Candidate(job=job, resume_text=text, source=source, status="new", s3_key=s3_key,
                  github_url=find_github_url(text),
                  label=(label or "").strip() or f"Candidate {count + 1}")
    c.entities = [Entity(label=s.label, text=s.text_in(text)[:300], start=s.start, end=s.end) for s in spans]
    db.add(c)
    db.commit()
    db.refresh(c)
    return c


def action_out(a: RecruiterAction) -> dict:
    return {"id": a.id, "job_id": a.job_id, "candidate_id": a.candidate_id, "ref": candidate_ref(a.candidate_id),
            "candidate_label": a.candidate.label, "action_type": a.action_type, "subject": a.subject,
            "body": a.body, "slots": a.slots, "status": a.status, "created_at": a.created_at.isoformat(),
            "decided_at": a.decided_at.isoformat() if a.decided_at else None}


def agent_run_out(r: AgentRun, cached: bool | None = None) -> dict:
    out = {"id": r.id, "question": r.question, "answer": r.answer, "trace": r.trace, "steps": r.steps,
           "stopped_reason": r.stopped_reason, "model": r.model,
           "usage": {"input_tokens": r.input_tokens, "output_tokens": r.output_tokens},
           "created_at": r.created_at.isoformat()}
    if cached is not None:
        out["cached"] = cached
    return out


def pdf_label(filename: str | None) -> str | None:
    return (filename or "").rsplit(".", 1)[0][:100] or None


# ---------- routes ----------

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def public_config():
    """Which features the server has switched on. No secrets."""
    s = get_settings()
    return {"llm_provider": s.llm_provider, "llm_model": llm_model_name(s), "s3_uploads": deps.s3_configured(),
            "agent": True, "max_agent_steps": MAX_STEPS}


@app.post("/api/jobs", status_code=201)
def create_job(body: JobIn, db: Session = Depends(deps.get_db),
               tagger: WordTagger = Depends(deps.get_tagger)):
    if body.required_skills is not None:
        skills = dedupe_skills(body.required_skills)
    else:
        spans = extract_entities(body.description, tagger)
        skills = job_skills(body.title, body.description,
                            [s.text_in(body.description) for s in spans if s.label == "SKILL"])
    job = Job(title=body.title, description=body.description, required_skills=skills)
    db.add(job)
    db.commit()
    db.refresh(job)
    return job_out(job, 0)


@app.get("/api/jobs")
def list_jobs(db: Session = Depends(deps.get_db)):
    rows = db.execute(
        select(Job, func.count(Candidate.id))
        .outerjoin(Candidate, Candidate.job_id == Job.id)
        .group_by(Job.id)
        .order_by(Job.id.desc())
    ).all()
    return [job_out(job, n) for job, n in rows]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: int, db: Session = Depends(deps.get_db)):
    job = get_job_or_404(db, job_id)
    return job_out(job, len(job.candidates))


@app.patch("/api/jobs/{job_id}")
def update_job(job_id: int, body: JobPatch, db: Session = Depends(deps.get_db)):
    job = get_job_or_404(db, job_id)
    if body.title is not None and body.title.strip():
        job.title = body.title.strip()
    if body.required_skills is not None:
        job.required_skills = dedupe_skills(body.required_skills)
    db.commit()
    return job_out(job, len(job.candidates))


@app.get("/api/jobs/{job_id}/candidates")
def shortlist(job_id: int, db: Session = Depends(deps.get_db)):
    job = get_job_or_404(db, job_id)
    rows = [candidate_summary(c) for c in job.candidates]
    return sorted(rows, key=lambda r: (-r["match"]["score"], r["id"]))


@app.post("/api/jobs/{job_id}/candidates", status_code=201)
def add_candidate(job_id: int, body: CandidateIn, db: Session = Depends(deps.get_db),
                  tagger: WordTagger = Depends(deps.get_tagger)):
    job = get_job_or_404(db, job_id)
    return candidate_detail(save_candidate(db, job, body.resume_text, body.label, "paste", tagger))


@app.post("/api/jobs/{job_id}/candidates/pdf", status_code=201)
async def upload_candidate_pdf(job_id: int, file: UploadFile = File(...),
                               db: Session = Depends(deps.get_db),
                               tagger: WordTagger = Depends(deps.get_tagger)):
    job = get_job_or_404(db, job_id)
    try:
        text = pdf_to_text(await file.read())
    except PdfError as e:
        raise HTTPException(400, str(e)) from e
    return candidate_detail(save_candidate(db, job, text[:MAX_TEXT], pdf_label(file.filename), "pdf", tagger))


@app.post("/api/jobs/{job_id}/uploads")
def presign_uploads(job_id: int, body: UploadsIn, db: Session = Depends(deps.get_db),
                    storage=Depends(deps.get_storage)):
    """Step 1 of a batch upload: one pre-signed S3 PUT URL per PDF. The browser uploads
    straight to S3, so big batches never pass through this function."""
    get_job_or_404(db, job_id)
    uploads = []
    for f in body.files:
        signed = storage.presign_upload(upload_key(job_id))
        uploads.append({**signed, "filename": f.filename})
    return {"uploads": uploads}


@app.post("/api/jobs/{job_id}/candidates/s3")
def process_uploads(job_id: int, body: S3BatchIn, db: Session = Depends(deps.get_db),
                    tagger: WordTagger = Depends(deps.get_tagger), storage=Depends(deps.get_storage)):
    """Step 2: parse each uploaded PDF with PyMuPDF, run NER, store the candidate.
    One bad file does not stop the batch; it is reported in errors."""
    job = get_job_or_404(db, job_id)
    created, errors = [], []
    for f in body.files:
        if not valid_upload_key(f.key, job_id):
            errors.append({"filename": f.filename, "error": "unknown upload key"})
            continue
        try:
            text = pdf_to_text(storage.read(f.key), max_bytes=MAX_S3_PDF_BYTES)
        except (StorageError, PdfError) as e:
            errors.append({"filename": f.filename, "error": str(e)})
            continue
        c = save_candidate(db, job, text[:MAX_TEXT], pdf_label(f.filename), "pdf", tagger, s3_key=f.key)
        created.append(candidate_summary(c))
    return {"created": created, "errors": errors}


@app.get("/api/candidates/{candidate_id}")
def get_candidate(candidate_id: int, db: Session = Depends(deps.get_db)):
    return candidate_detail(get_candidate_or_404(db, candidate_id))


@app.patch("/api/candidates/{candidate_id}")
def update_candidate(candidate_id: int, body: CandidatePatch, db: Session = Depends(deps.get_db)):
    c = get_candidate_or_404(db, candidate_id)
    c.status = body.status
    db.commit()
    return candidate_detail(c)


@app.delete("/api/candidates/{candidate_id}", status_code=204)
def delete_candidate(candidate_id: int, db: Session = Depends(deps.get_db)):
    db.delete(get_candidate_or_404(db, candidate_id))
    db.commit()
    return Response(status_code=204)


@app.post("/api/candidates/{candidate_id}/fit-report")
def create_fit_report(candidate_id: int, db: Session = Depends(deps.get_db), llm=Depends(deps.get_llm)):
    c = get_candidate_or_404(db, candidate_id)
    groups = entity_groups(c)
    match = match_skills(c.job.required_skills, groups["SKILL"])
    # Names, emails, phones and addresses never leave the server.
    resume = scrub_pii(c.resume_text, candidate_ref=candidate_ref(c.id), names=[c.label])
    messages = build_fit_messages(c.job.title, c.job.description, resume, groups, match)
    model = getattr(llm, "model", "unknown")
    key = fit_input_hash(model, messages)

    cached = db.scalar(select(FitReport).where(FitReport.candidate_id == c.id, FitReport.input_hash == key))
    if cached:
        return fit_report_out(cached, cached=True)

    try:
        report = parse_fit_report(llm.chat_json(messages))
    except LLMError as e:
        raise HTTPException(503, str(e)) from e
    row = FitReport(candidate=c, input_hash=key, model=model, **report)
    db.add(row)
    db.commit()
    db.refresh(row)
    return fit_report_out(row, cached=False)


# ---------- agent ----------

@app.post("/api/jobs/{job_id}/agent")
def ask_agent(job_id: int, body: AgentIn, db: Session = Depends(deps.get_db), llm=Depends(deps.get_llm),
              github=Depends(deps.get_github)):
    job = get_job_or_404(db, job_id)
    if not hasattr(llm, "converse"):
        raise HTTPException(503, "The agent needs a tool-calling model: set LLM_PROVIDER to bedrock, sarvam or groq (Amazon Bedrock is the default)")
    ctx = ToolContext(db=db, job=job, github=github)
    model = getattr(llm, "model", "unknown")
    key = agent_input_hash(model, ctx, body.question)
    if not body.fresh:
        cached = db.scalar(select(AgentRun).where(AgentRun.job_id == job.id, AgentRun.input_hash == key)
                           .order_by(AgentRun.id.desc()))
        if cached:
            return agent_run_out(cached, cached=True)
    try:
        result = run_agent(llm, ctx, body.question)
    except LLMError as e:
        db.rollback()
        raise HTTPException(503, str(e)) from e
    db.expire_all()  # tools may have written drafts
    run = AgentRun(job_id=job.id, question=body.question, answer=result.answer, trace=result.trace,
                   steps=result.steps, stopped_reason=result.stopped_reason,
                   input_hash=agent_input_hash(model, ToolContext(db=db, job=db.get(Job, job_id), github=github), body.question),
                   model=model, input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    db.add(run)
    db.commit()
    db.refresh(run)
    return agent_run_out(run, cached=False)


@app.get("/api/jobs/{job_id}/agent")
def agent_history(job_id: int, db: Session = Depends(deps.get_db)):
    get_job_or_404(db, job_id)
    rows = db.scalars(select(AgentRun).where(AgentRun.job_id == job_id).order_by(AgentRun.id.desc()).limit(20))
    return [agent_run_out(r) for r in rows]


# ---------- drafted recruiter actions ----------

def get_action_or_404(db: Session, action_id: int) -> RecruiterAction:
    a = db.get(RecruiterAction, action_id)
    if a is None:
        raise HTTPException(404, "action not found")
    return a


def require_draft(a: RecruiterAction) -> None:
    if a.status != "draft":
        raise HTTPException(409, f"action is already {a.status}")


@app.get("/api/jobs/{job_id}/actions")
def list_actions(job_id: int, db: Session = Depends(deps.get_db)):
    get_job_or_404(db, job_id)
    rows = db.scalars(select(RecruiterAction).where(RecruiterAction.job_id == job_id)
                      .order_by(RecruiterAction.id.desc()))
    return [action_out(a) for a in rows]


@app.patch("/api/actions/{action_id}")
def edit_action(action_id: int, body: ActionPatch, db: Session = Depends(deps.get_db)):
    a = get_action_or_404(db, action_id)
    require_draft(a)
    if body.subject is not None and body.subject.strip():
        a.subject = body.subject.strip()
    if body.body is not None and body.body.strip():
        a.body = body.body
    db.commit()
    return action_out(a)


@app.post("/api/actions/{action_id}/confirm")
def confirm_action(action_id: int, db: Session = Depends(deps.get_db)):
    """The recruiter's confirmation is the only thing that changes a candidate's status."""
    a = get_action_or_404(db, action_id)
    require_draft(a)
    a.status, a.decided_at = "confirmed", datetime.now(timezone.utc)
    a.candidate.status = "invited" if a.action_type == "interview_invite" else "rejected"
    db.commit()
    return action_out(a)


@app.post("/api/actions/{action_id}/discard")
def discard_action(action_id: int, db: Session = Depends(deps.get_db)):
    a = get_action_or_404(db, action_id)
    require_draft(a)
    a.status, a.decided_at = "discarded", datetime.now(timezone.utc)
    db.commit()
    return action_out(a)
