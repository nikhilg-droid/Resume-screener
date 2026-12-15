# PRD: Resume Screener

## Problem
A recruiter has around 200 resumes for one opening. Reading each one to find skills, degree,
college, past employers and experience takes hours. Comparing each against the job description is
inconsistent from one resume to the next.

## User
One recruiter (the demo user). No login.

## Goals
1. Pull **skills, degree, college, companies and years of experience** out of each resume with a
   fine-tuned DistilBERT NER model that runs inside our back end.
2. Rank candidates for a job by a transparent **match score**: the share of required skills found.
3. Write a **fit report** for any candidate with Amazon Bedrock (Nova Lite; Groq optional): a short summary
   and five interview questions aimed at the gaps.
4. Show, with numbers, whether the fine-tuned BERT or a zero-shot LLM is better at the extraction.
5. Let the recruiter **question the pool in plain English** through a Bedrock tool-calling agent with seven
   tools (compare, skill gaps, rerank, normalise, search, GitHub check, draft outreach), capped at 5 steps.
6. Handle batch PDF uploads of 200+ resumes through pre-signed S3 uploads, on an AWS Lambda container.
7. Never send personal data to an LLM: scrub emails, phones, addresses and names first.

## Non-goals
Login, multiple users, actually sending emails (the agent only drafts), extracting names or contact details,
OCR of scanned PDFs.

## User stories
1. As a recruiter, I create a job from a title and a JD, and the app pulls the required skills out of the JD.
2. As a recruiter, I can edit the required skills, and every candidate's score updates.
3. As a recruiter, I paste a resume, or upload a text PDF, and see the details pulled out of it,
   highlighted in the resume text.
4. As a recruiter, I see a shortlist sorted by match score, with matched and missing skills, years and degree.
5. As a recruiter, I generate a fit report for a candidate. Asking again gives the same report
   instantly, without a second LLM call.
6. As a recruiter, I can delete a candidate.
7. As a recruiter, I select many PDFs at once; they go straight to S3 and are processed in small batches.
8. As a recruiter, I ask "who has Python and AWS with 3+ years?" or "where is the pool thin?" and see the
   answer with an expandable trace of the tools the agent called.
9. As a recruiter, I ask the agent to draft an invite or rejection, edit it, and confirm or discard it;
   only my confirmation changes the candidate's status.

## Design decisions
| Decision | Choice | Why |
|---|---|---|
| Labels | SKILL, DEGREE, COLLEGE, COMPANY, YEARS_EXP (BIO, 11 tags) | The five details in the brief; no personal data |
| Base model | `distilbert-base-cased` | Small and fast; capital letters help with org names |
| Training data | Made-up resumes and JDs written and labelled by a large Groq model | Public resume NER sets contain real names and emails |
| Test set | 150–200 chunks from a separate, messier generation run, checked by hand | Never trained on; tests robustness to messy formats |
| Long resumes | Split into chunks of ≤ 200 words along line breaks | BERT reads at most 512 sub-word tokens |
| Serving | ONNX int8 + `onnxruntime` + `tokenizers`; model baked into the Lambda image (downloaded from the Hub at cold start on Vercel) | No PyTorch |
| Match score | Python set overlap with alias normalisation, computed when read | Explainable, testable, never stale after skill edits |
| LLM | Amazon Bedrock Nova Lite (`amazon.nova-lite-v1:0`, APAC profile if needed); Haiku 4.5 optional; Groq kept as an option | ap-south-1, ~$0.06/M input tokens, tool calling via Converse |
| Agent | Bedrock Converse loop, 7 tools, JSON-schema validation, 5-step cap, tools scoped to one job | Python does all filtering and scoring; LLM only plans |
| Privacy | Regex scrubber (emails, phones, addresses, profile links) + name → candidate ID before every LLM call | No personal data leaves the server |
| Hosting | React on Vercel; FastAPI + ONNX as a Lambda container behind a Function URL; CORS for the Vercel origin | Batch headroom (3 GB, 300 s); Vercel function kept as fallback |
| PDF ingestion | Pre-signed S3 PUT from the browser, PyMuPDF on the server | Lambda request bodies are capped at 6 MB |
| LLM cache | `fit_reports` table, unique on (candidate, SHA-256 of model + full prompt) | Same question never sent twice; edited skills give a new report |
| Database | Neon Postgres via SQLAlchemy; SQLite in tests | One-click on Vercel; fast offline tests |
| Junk entities | Post-filter for punctuation, stopwords, number-less experience | Small model slips should not reach the UI; evaluation uses raw tags |

## API
| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Liveness |
| POST | `/api/jobs` | Create job; extracts required skills if none given |
| GET | `/api/jobs` | Jobs with candidate counts |
| GET/PATCH | `/api/jobs/{id}` | Read, or edit title / required skills |
| GET | `/api/jobs/{id}/candidates` | Shortlist, sorted by match score |
| POST | `/api/jobs/{id}/candidates` | Add a pasted resume |
| POST | `/api/jobs/{id}/candidates/pdf` | Add a PDF resume (≤ 4 MB, text PDFs) |
| GET/DELETE | `/api/candidates/{id}` | Candidate detail with entities and latest fit report / delete |
| POST | `/api/candidates/{id}/fit-report` | Generate or return the cached fit report |
| PATCH | `/api/candidates/{id}` | Set status `new` / `shortlisted` |
| GET | `/api/config` | Which features are on (S3 uploads, agent, model); no secrets |
| POST | `/api/jobs/{id}/uploads` | Pre-signed S3 PUT URLs for up to 50 PDFs |
| POST | `/api/jobs/{id}/candidates/s3` | Process up to 10 uploaded PDFs; per-file errors |
| POST/GET | `/api/jobs/{id}/agent` | Ask the agent (cached unless `fresh`) / recent runs with traces |
| GET | `/api/jobs/{id}/actions` | Drafted outreach for the job |
| PATCH | `/api/actions/{id}` | Edit a draft |
| POST | `/api/actions/{id}/confirm` · `/discard` | Recruiter decision; confirm sets the candidate's status |

## Evaluation
On the hand-checked holdout set: fine-tuned BERT against a zero-shot Bedrock (or Groq) LLM. Report token
accuracy, span-level entity macro and micro F1 (seqeval), per-label F1, precision and recall, and median latency
per chunk and per resume (`ml/evaluate.py` → `docs/evaluation.md`).

## Risks
- LLM-made labels can be wrong → the test set is checked by hand, and the overlap rule in `spans_to_bio` tolerates off-by-one offsets.
- Cold start downloads about 65 MB → model files cached in `/tmp`, one download per warm instance.
- LLM rate limits → small model, caches, clear 503 message in the UI.
- Prompt injection through resume text → tool results are data, tools validate input, scoped to one job, drafts need confirmation.
- GitHub limit of 60 unauthenticated calls an hour → `GITHUB_TOKEN` for batch verification.
