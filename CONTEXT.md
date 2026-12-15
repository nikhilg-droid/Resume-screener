# Context: Resume Screener

The words this app uses, in code, UI and docs. One meaning each.

| Term | Meaning | In code |
|---|---|---|
| **Recruiter** | The one demo user. Opens a job, adds candidates, reads fit reports, asks the agent. | — |
| **Job** | One opening: a title and a job description (JD) text. | `Job`, `jobs` table |
| **Job description (JD)** | The free text of a job. | `Job.description` |
| **Required skills** | The skills a job asks for. Pulled from the JD by the NER model, editable by the recruiter. | `Job.required_skills` |
| **Candidate** | One resume submitted against one job. The same person applying to two jobs is two candidates. | `Candidate` |
| **Candidate ID** | `C` + the candidate's id (C12). The only way the LLM ever refers to a candidate. | `candidate_ref` |
| **Status** | `new`, `shortlisted`, `invited` or `rejected`. Invited/rejected are set only when the recruiter confirms a drafted action. | `Candidate.status` |
| **Resume text** | Plain text of the resume, pasted or extracted from a PDF with PyMuPDF. | `Candidate.resume_text` |
| **Entity** | A span of resume text with a label. | `Entity` |
| **Label** | One of `SKILL`, `DEGREE`, `COLLEGE`, `COMPANY`, `YEARS_EXP`. | `LABELS` |
| **Tag** | A per-word BIO tag the model predicts (`B-SKILL`, `I-SKILL`, `O`…). Tags become entities. | `bio_to_spans` |
| **Chunk** | A piece of resume text short enough for BERT (≤ 512 tokens). | `chunk_text` |
| **Canonical skill** | One spelling for a skill's variants (ReactJS, React.js, react → react). | `normalize_skill` |
| **Match score** | Share of required skills found among the candidate's SKILL entities, 0–100. Computed in Python, not by the LLM. | `match_skills` |
| **Weighted score** | Re-ranking score from recruiter weights: must-have skills count twice, nice-to-have once. | `weighted_match` |
| **Matched / missing skills** | Required skills the candidate has / does not have. | `SkillMatch` |
| **Fit report** | LLM output for one candidate against its job: a short summary and exactly five interview questions aimed at the missing skills. Cached. | `FitReport` |
| **Shortlist** | A job's candidates sorted by match score, highest first. | `GET /api/jobs/{id}/candidates` |
| **Scrubbing** | Masking emails, phones, addresses and profile links, and replacing the name with the candidate ID, before text goes to an LLM. | `scrub_pii` |
| **Agent** | The Bedrock model that plans tool calls to answer a recruiter's question. At most 5 steps. | `run_agent` |
| **Tool** | One of seven Python functions the agent can call. Inputs are checked against a JSON schema. | `agent/tools.py` |
| **Step** | One model call in the agent loop. | `AgentResult.steps` |
| **Tool trace** | The tools an agent run called, with inputs, outputs and errors. Shown in the UI. | `AgentRun.trace` |
| **Drafted action** | An interview invite or rejection email the agent drafted. Never sent; the recruiter confirms or discards it. | `RecruiterAction` |

## Not in scope
Names, emails, phone numbers and locations are never extracted or stored as entities, and never sent to an LLM.
