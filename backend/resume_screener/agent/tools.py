"""The agent's seven tools. The LLM only chooses which tool to call and with what input; all
filtering, scoring and GitHub checks run here, in Python.

Guardrails:
- every input is validated against the tool's JSON schema before anything runs;
- tools only see the job the recruiter opened the agent on;
- outputs name candidates by ID (C12), never by label, which may hold a file name or a name;
- draft_recruiter_action only drafts; the recruiter confirms in the UI.
"""
from __future__ import annotations

import re

from dataclasses import dataclass
from typing import Any, Callable

from jsonschema import Draft202012Validator
from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from ..db import Candidate, Entity, Job, RecruiterAction
from ..github import GitHubError, parse_github_url, verify_claims
from ..matching import is_known_variant, match_skills, normalize_skill, weighted_match
from ..privacy import candidate_ref
from ..profiles import entity_groups, has_skill, skill_in_text, years_experience

RARE_SHARE = 0.25
MAX_RESULTS = 20


class ToolError(Exception):
    """Reported back to the model as a failed tool result, not raised to the recruiter."""


@dataclass
class ToolContext:
    db: Session
    job: Job
    github: Any  # GitHubClient or a test fake
    question: str = ""  # the recruiter's question; drafting is allowed only when it asks for outreach
    drafts: int = 0  # drafts made while answering this question


MAX_DRAFTS_PER_QUESTION = 3
_OUTREACH_WORDS = re.compile(
    r"\b(invite|invites|invitation|interview|reject|rejects|rejection|rejections|draft|drafts|email|emails|"
    r"mail|outreach|schedule|reach out|contact|offer)\b", re.I)


# ---------- shared helpers ----------

def _check_job(ctx: ToolContext, args: dict) -> None:
    job_id = args.get("job_id", ctx.job.id)
    if job_id != ctx.job.id:
        raise ToolError(f"this session can only see job {ctx.job.id}")


def _pool(ctx: ToolContext) -> list[Candidate]:
    return list(ctx.job.candidates)


def ranked_pool(job: Job) -> list[tuple[Candidate, int]]:
    """The shortlist order the recruiter sees: baseline match score, then candidate ID."""
    rows = [(c, match_skills(job.required_skills, entity_groups(c)["SKILL"]).score) for c in job.candidates]
    return sorted(rows, key=lambda r: (-r[1], r[0].id))


def _profile(c: Candidate, required: list[str]) -> dict:
    groups = entity_groups(c)
    m = match_skills(required, groups["SKILL"])
    return {
        "candidate_id": c.id,
        "ref": candidate_ref(c.id),
        "status": c.status,
        "match_score": m.score,
        "matched_skills": m.matched,
        "missing_skills": m.missing,
        "years_experience": years_experience(groups),
        "degrees": groups["DEGREE"],
        "colleges": groups["COLLEGE"],
        "companies": groups["COMPANY"],
        "skills": groups["SKILL"][:25],
    }


def _candidate_in_job(ctx: ToolContext, candidate_id: int) -> Candidate:
    c = ctx.db.get(Candidate, candidate_id)
    if c is None or c.job_id != ctx.job.id:
        raise ToolError(f"candidate {candidate_id} is not in this job's pool")
    return c


_skill_list = {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 60}, "maxItems": 30}
_job_id = {"type": "integer", "description": "The job being screened."}


# ---------- the seven tools ----------

def compare_candidates(ctx: ToolContext, args: dict) -> dict:
    _check_job(ctx, args)
    required = ctx.job.required_skills
    ids = args.get("candidate_ids") or [c.id for c, _ in ranked_pool(ctx.job)[:args.get("top_n", 3)]]
    found, not_found = [], []
    for cid in dict.fromkeys(ids):
        c = ctx.db.get(Candidate, cid)
        (found if c is not None and c.job_id == ctx.job.id else not_found).append(c if c else cid)
    rows = [_profile(c, required) for c in found]
    for r in rows:
        r.pop("skills")
    matrix = {skill: {r["ref"]: skill in r["matched_skills"] for r in rows} for skill in required}
    return {"job_id": ctx.job.id, "required_skills": required, "candidates": rows, "matrix": matrix,
            "not_found": [x if isinstance(x, int) else x.id for x in not_found]}


def skill_gap_summary(ctx: ToolContext, args: dict) -> dict:
    _check_job(ctx, args)
    pool = _pool(ctx)
    skill_sets = [{normalize_skill(s) for s in entity_groups(c)["SKILL"]} for c in pool]
    rows = []
    for skill in ctx.job.required_skills:
        key = normalize_skill(skill)
        holders = sum(key in have for have in skill_sets)
        rows.append({"skill": skill, "holders": holders,
                     "share": round(holders / len(pool), 2) if pool else 0.0})
    rare_limit = max(1, RARE_SHARE * len(pool))
    return {
        "job_id": ctx.job.id,
        "pool_size": len(pool),
        "skills": rows,
        "rare_skills": [r["skill"] for r in sorted(rows, key=lambda r: r["holders"])
                        if 0 < r["holders"] <= rare_limit],
        "missing_everywhere": [r["skill"] for r in rows if r["holders"] == 0],
    }


def rerank(ctx: ToolContext, args: dict) -> dict:
    _check_job(ctx, args)
    must = args["weights"].get("must_have", [])
    nice = args["weights"].get("nice_to_have", [])
    if not must and not nice:
        raise ToolError("give at least one must_have or nice_to_have skill")
    rows = []
    for c in _pool(ctx):
        skills = entity_groups(c)["SKILL"]
        # Recruiter skills outside the job's list still count when the resume states them (dictionary backstop).
        skills = skills + [s for s in must + nice if skill_in_text(s, c.resume_text or "")]
        w = weighted_match(must, nice, skills)
        rows.append({
            "candidate_id": c.id, "ref": candidate_ref(c.id), "weighted_score": w.score,
            "baseline_score": match_skills(ctx.job.required_skills, skills).score,
            "matched_must": w.matched_must, "missing_must": w.missing_must, "matched_nice": w.matched_nice,
        })
    rows.sort(key=lambda r: (-r["weighted_score"], -len(r["matched_must"]), -r["baseline_score"], r["candidate_id"]))
    limit = args.get("limit", MAX_RESULTS)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return {
        "job_id": ctx.job.id,
        "weights_used": {"must_have": [normalize_skill(s) for s in must],
                         "nice_to_have": [normalize_skill(s) for s in nice],
                         "rule": "must-have skills count twice, nice-to-have once"},
        "ranking": rows[:limit],
        "pool_size": len(rows),
    }


def normalize_skill_tool(ctx: ToolContext, args: dict) -> dict:
    return {"input": args["name"], "canonical": normalize_skill(args["name"]),
            "known_variant": is_known_variant(args["name"])}


def search_candidate_pool(ctx: ToolContext, args: dict) -> dict:
    _check_job(ctx, args)
    q = select(Candidate).where(Candidate.job_id == ctx.job.id)
    # Degree and company are substring filters on the entity rows, done in the database.
    for label, key in (("DEGREE", "degree"), ("COMPANY", "company")):
        if args.get(key):
            q = q.where(exists().where(
                Entity.candidate_id == Candidate.id, Entity.label == label,
                Entity.text.ilike(f"%{args[key].strip()}%"),
            ))
    wanted = list(dict.fromkeys(args.get("skills", [])))
    min_exp = args.get("min_exp")
    rows, near = [], []
    for c in ctx.db.scalars(q.order_by(Candidate.id)):
        p = _profile(c, ctx.job.required_skills)
        groups = {"SKILL": p["skills"]}
        lacks = [w for w in wanted if not has_skill(c, w, groups)]
        short_exp = min_exp is not None and (p["years_experience"] is None or p["years_experience"] < min_exp)
        if not lacks and not short_exp:
            rows.append({k: p[k] for k in ("candidate_id", "ref", "status", "match_score", "years_experience",
                                           "degrees", "companies", "skills")})
        else:
            near.append({"candidate_id": c.id, "ref": p["ref"], "match_score": p["match_score"],
                         "years_experience": p["years_experience"], "lacks": lacks,
                         "below_min_exp": short_exp})
    rows.sort(key=lambda r: (-r["match_score"], r["candidate_id"]))
    out = {"job_id": ctx.job.id, "filters": {k: v for k, v in args.items() if k != "job_id"},
           "count": len(rows), "candidates": rows[:args.get("limit", MAX_RESULTS)]}
    if not rows:
        # Nobody matches: say who comes closest and what each one lacks, so the answer is still useful.
        near.sort(key=lambda r: (len(r["lacks"]) + r["below_min_exp"], -r["match_score"], r["candidate_id"]))
        out["closest"] = near[:3]
    return out


def verify_github_profile(ctx: ToolContext, args: dict) -> dict:
    out: dict = {}
    if args.get("candidate_id") is not None:
        c = _candidate_in_job(ctx, args["candidate_id"])
        if not c.github_url:
            raise ToolError(f"{candidate_ref(c.id)} has no GitHub link in the resume")
        url = c.github_url
        claimed = args.get("claimed_skills") or entity_groups(c)["SKILL"]
        out["candidate_id"], out["ref"] = c.id, candidate_ref(c.id)
    elif args.get("github_url"):
        url, claimed = args["github_url"], args.get("claimed_skills", [])
    else:
        raise ToolError("give github_url or candidate_id")
    try:
        username = parse_github_url(url)
    except ValueError as e:
        raise ToolError(str(e)) from e
    try:
        stats = ctx.github.profile_stats(username)
    except GitHubError as e:
        raise ToolError(str(e)) from e
    if "candidate_id" in out:
        stats = {k: v for k, v in stats.items() if k != "username"}
    out.update(profile=stats, verification=verify_claims(stats, claimed))
    return out


def _gap_questions(c: Candidate, missing: list[str]) -> list[str]:
    if c.fit_reports:
        return list(c.fit_reports[-1].questions)
    return [f"Tell us about a time you used or learned {s}, and what you would need to get productive with it."
            for s in missing[:5]] or ["Walk us through the project on your resume you are proudest of."]


def draft_recruiter_action(ctx: ToolContext, args: dict) -> dict:
    # Enforced here, not left to the prompt: a question never produces emails the recruiter did not ask for.
    if ctx.question and not _OUTREACH_WORDS.search(ctx.question):
        raise ToolError("drafts are allowed only when the recruiter asks for an invite or a rejection; "
                        "answer the question instead")
    if ctx.drafts >= MAX_DRAFTS_PER_QUESTION:
        raise ToolError(f"at most {MAX_DRAFTS_PER_QUESTION} drafts per question; tell the recruiter to ask again for more")
    ctx.drafts += 1
    c = _candidate_in_job(ctx, args["candidate_id"])
    kind, slots = args["action_type"], args.get("slots", [])
    title = ctx.job.title
    if kind == "interview_invite":
        if not slots:
            raise ToolError("an interview invite needs at least one slot")
        missing = match_skills(ctx.job.required_skills, entity_groups(c)["SKILL"]).missing
        questions = _gap_questions(c, missing)
        subject = f"Interview invitation: {title}"
        body = (
            "Hello [Candidate name],\n\n"
            f"Thank you for applying for the {title} role. We would like to invite you to an interview. "
            "Please reply with the slot that suits you:\n"
            + "".join(f"  - {s}\n" for s in slots)
            + "\nRegards,\n[Recruiter name]\n\n"
            "--- For the interview panel (remove before sending) ---\n"
            + "".join(f"{i}. {q}\n" for i, q in enumerate(questions, 1))
        )
    else:
        subject = f"Your application for {title}"
        body = (
            "Hello [Candidate name],\n\n"
            f"Thank you for your interest in the {title} role and for the time you put into your application. "
            "After careful review we will not be moving forward with your application at this stage. "
            "We will keep your details on file for future openings.\n\n"
            "Regards,\n[Recruiter name]\n"
        )
    action = RecruiterAction(job_id=ctx.job.id, candidate_id=c.id, action_type=kind,
                             subject=subject, body=body, slots=slots)
    ctx.db.add(action)
    ctx.db.commit()
    return {"action_id": action.id, "candidate_id": c.id, "ref": candidate_ref(c.id), "action_type": kind,
            "status": "draft", "subject": subject, "body": body,
            "note": "Draft only. Nothing was sent; the recruiter must review and confirm it in the UI."}


# ---------- registry ----------

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict
    run: Callable[[ToolContext, dict], dict]


def _obj(properties: dict, required: list[str], **extra) -> dict:
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False, **extra}


TOOLS: list[Tool] = [
    Tool("compare_candidates",
         "Side-by-side matrix of matched skills, gaps, experience, degrees and companies against the job. "
         "Give candidate_ids, or top_n to compare the top of the current shortlist (default 3).",
         _obj({"candidate_ids": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 10},
               "top_n": {"type": "integer", "minimum": 1, "maximum": 10},
               "job_id": _job_id}, ["job_id"]),
         compare_candidates),
    Tool("skill_gap_summary",
         "Counts how many candidates in the pool hold each required skill and lists the rare ones, so the recruiter sees where the pool is thin.",
         _obj({"job_id": _job_id}, ["job_id"]),
         skill_gap_summary),
    Tool("rerank",
         "Recomputes weighted match scores from recruiter priorities (must-have skills count twice, nice-to-have once) and returns the new ranking.",
         _obj({"job_id": _job_id,
               "weights": _obj({"must_have": _skill_list, "nice_to_have": _skill_list}, []),
               "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS}},
              ["job_id", "weights"]),
         rerank),
    Tool("normalize_skill",
         "Maps a spelling variant such as ReactJS, React.js or react to one canonical skill name.",
         _obj({"name": {"type": "string", "minLength": 1, "maxLength": 60}}, ["name"]),
         normalize_skill_tool),
    Tool("search_candidate_pool",
         "Boolean filters over the extracted entities: candidates holding ALL given skills, with at least min_exp years, "
         "a degree containing the text, and a past company containing the text. Returns IDs, metadata and baseline scores.",
         _obj({"job_id": _job_id, "skills": _skill_list,
               "min_exp": {"type": "number", "minimum": 0, "maximum": 60},
               "degree": {"type": "string", "minLength": 1, "maxLength": 80},
               "company": {"type": "string", "minLength": 1, "maxLength": 80},
               "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RESULTS}}, []),
         search_candidate_pool),
    Tool("verify_github_profile",
         "Checks a public GitHub profile: repository count, top languages and recent commit activity, compared with claimed skills. "
         "Pass candidate_id to use the GitHub link from that candidate's resume (preferred), or a github.com profile URL.",
         _obj({"github_url": {"type": "string", "maxLength": 200},
               "candidate_id": {"type": "integer"},
               "claimed_skills": _skill_list}, []),
         verify_github_profile),
    Tool("draft_recruiter_action",
         "Drafts an interview invite (with gap-targeted panel questions) or a rejection email for one candidate. "
         "It only drafts: nothing is sent and the status changes only after the recruiter confirms in the UI.",
         _obj({"candidate_id": {"type": "integer"},
               "action_type": {"type": "string", "enum": ["interview_invite", "rejection"]},
               "slots": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 80}, "maxItems": 5}},
              ["candidate_id", "action_type"]),
         draft_recruiter_action),
]
_BY_NAME = {t.name: t for t in TOOLS}
_VALIDATORS = {t.name: Draft202012Validator(t.schema) for t in TOOLS}

TOOL_SPECS = [{"name": t.name, "description": t.description, "inputSchema": {"json": t.schema}} for t in TOOLS]


def run_tool(ctx: ToolContext, name: str, args: Any) -> dict:
    tool = _BY_NAME.get(name)
    if tool is None:
        raise ToolError(f"unknown tool {name!r}")
    errors = sorted(_VALIDATORS[name].iter_errors(args), key=lambda e: list(e.path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.path) or "input"
        raise ToolError(f"invalid input for {name}: {where}: {e.message}")
    return tool.run(ctx, args)
