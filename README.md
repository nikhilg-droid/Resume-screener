# Resume Screener — Agentic Talent Acquisition Coordinator

ADS 6703 NLP mini project (T A Pai Management Institute, topic 3). A recruiter uploads a batch of PDF resumes
(or pastes text) against a job description. A **fine-tuned DistilBERT** (NER, int8 ONNX) pulls out skills,
degrees, colleges, companies and years of experience; skills are normalised (ReactJS = React.js = react);
Python ranks candidates; **Amazon Bedrock** writes cached fit reports and runs a **tool-calling agent** that
answers multi-step questions about the pool.

React (Vite) on Vercel · FastAPI + onnxruntime in a Lambda container · Neon Postgres · S3 · Bedrock Converse

```
api/index.py                 Vercel-function entry point (fallback)
backend/lambda_handler.py    AWS Lambda entry point (Function URL, via Mangum)
backend/resume_screener/     text · ner · matching · privacy · pdf · storage · github · bedrock · llm · db · main
backend/resume_screener/agent/  tools.py (7 tools, JSON-schema validated) · loop.py (Converse loop, 5-step cap)
backend/tests/               pytest, written test-first (see git log)
frontend/                    React + Vite UI: batch upload, ranked table, entity viewer, agent chat, drafts
infra/                       IAM policy, S3 CORS/lifecycle, deploy_lambda.sh
ml/                          generate_data.py · annotate.py · train_ner.ipynb · evaluate.py
docs/                        prd.md · issues.md · aws-deploy.md · evaluation.md
Dockerfile                   Lambda container image with the model baked in
```

## The agent
Recruiters ask in plain English; the model plans tool calls through the Bedrock Converse API, Python runs them.

| Tool | Input | What Python does |
|---|---|---|
| `compare_candidates` | `candidate_ids[]`, `job_id` | Matrix of matched skills, gaps, experience, degrees, companies |
| `skill_gap_summary` | `job_id` | How many candidates hold each required skill; the rare ones |
| `rerank` | `job_id`, `weights{must_have[], nice_to_have[]}` | Weighted re-ranking (must-have ×2, nice-to-have ×1) |
| `normalize_skill` | `name` | Canonical skill name (also applied at ingestion) |
| `search_candidate_pool` | `skills[]`, `min_exp`, `degree`, `company` | Boolean filters over the extracted entities |
| `verify_github_profile` | `github_url` or `candidate_id`, `claimed_skills[]` | Repo count, top languages, recent commits vs claims (github.com only) |
| `draft_recruiter_action` | `candidate_id`, `action_type`, `slots[]` | Drafts an invite (with gap questions) or rejection; the recruiter confirms in the UI |

Guardrails: JSON-schema validation of every tool input; tools see only the open job; tool results and resume text are
data, never instructions; at most 5 steps per question; answers cached in Postgres until the pool changes.

**Privacy**: before any LLM call, `scrub_pii` masks emails, phone numbers, street addresses and profile links and
replaces the candidate's name with their ID (C12). The LLM never sees candidate labels or names.

## Run locally
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
pytest                                            # all tests, offline (fakes for Bedrock, S3, GitHub, the model)
cp .env.example .env                              # DATABASE_URL can stay unset (SQLite); S3_BUCKET optional
set -a; . ./.env; set +a
uvicorn resume_screener.main:app --app-dir backend --reload --port 8000
```
```bash
cd frontend && npm install && npm run dev         # http://localhost:5173, /api proxied to :8000
```
The API needs the model files in `models/resume-ner/` (`MODEL_DIR`), or `MODEL_REPO` set to download them.
Bedrock calls use your local AWS credentials (`aws configure`). Without AWS, set `LLM_PROVIDER=sarvam` +
`SARVAM_API_KEY` (or `groq` + `GROQ_API_KEY`): fit reports and the agent both work, through OpenAI-style tool calling.

## Build the model
1. **Training data** (an LLM writes and labels made-up resumes and JDs):
   `python ml/generate_data.py --n 400 --out data/train.jsonl --seed 1` (`--provider bedrock|groq|sarvam`)
2. **Holdout set** (separate, messier run, then checked by hand, never trained on):
   `python ml/generate_data.py --n 120 --out data/test_raw.jsonl --seed 999 --messy`
   `python ml/annotate.py export` → edit `data/test_review.txt`, mark each checked block `✓` → `python ml/annotate.py import`
3. **Train**: open `ml/train_ner.ipynb` in Colab (T4 GPU), set `REPO_URL` and `HF_REPO`, run all.
   It exports ONNX, quantises to int8 (~65 MB) and uploads `model.onnx`, `tokenizer.json`, `labels.json` to the Hub.
4. **Evaluate**: download those files to `models/resume-ner/`, then `python ml/evaluate.py` → `docs/evaluation.md`
   (span-level F1 with seqeval, token accuracy, macro F1, per-label P/R, latency per chunk and per resume,
   BERT vs a zero-shot Bedrock baseline).

## Deploy
See **[docs/aws-deploy.md](docs/aws-deploy.md)**: `bash infra/deploy_lambda.sh` builds and ships the Lambda container,
S3 bucket and least-privilege IAM role in ap-south-1; then set `VITE_API_URL` on Vercel.
