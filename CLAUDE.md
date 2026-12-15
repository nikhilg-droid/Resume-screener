# Resume Screener — rules for the coding agent

ADS 6703 NLP mini project (T A Pai Management Institute, topic 3). A recruiter uploads batch PDF
resumes or pastes text against a job description; a fine-tuned DistilBERT (ONNX) pulls out skills,
degrees, colleges, companies and years of experience; Python ranks candidates; Amazon Bedrock writes
fit reports and runs a tool-calling agent over the candidate pool.

## Stack
- `frontend/` React + Vite on Vercel. Calls the API at `VITE_API_URL` (Lambda Function URL) or same-origin `/api/*`. Never holds a secret.
- `backend/resume_screener/` FastAPI app. `backend/lambda_handler.py` is the Lambda entry point (container image, `Dockerfile`);
  `api/index.py` is the Vercel-function fallback.
- `backend/resume_screener/agent/` the seven tools and the Converse loop (5-step cap). Runs on Bedrock, or on Sarvam/Groq through `GroqClient.converse` (OpenAI tool calling).
- Postgres on Neon in production (`DATABASE_URL`), SQLite in tests. Raw PDFs in S3 (`S3_BUCKET`).
- `infra/` IAM policy, S3 config and `deploy_lambda.sh`. `ml/` data generation, training notebook, evaluation. Not deployed.

## Rules
- Back end is built test-first: write a failing test in `backend/tests/`, commit it,
  then make it pass, then tidy. Run `pytest` before every commit.
- No PyTorch or `transformers` in `requirements.txt`. Inference uses `onnxruntime` + `tokenizers` only.
- Secrets (`GROQ_API_KEY`, `SARVAM_API_KEY`, `GITHUB_TOKEN`, `DATABASE_URL`) are read only in `backend/resume_screener/config.py`.
  AWS credentials come from the Lambda role via boto3, never from code. Never log secrets, never send them to the browser.
- All text bound for an LLM goes through `scrub_pii` first. The LLM sees candidate IDs (C12), never labels or names.
- Python does all filtering and scoring; the LLM only plans tool calls and writes text.
- Every LLM answer is cached in Postgres (`fit_reports`, `agent_runs`), keyed by a hash of its inputs.
- The agent may only draft outreach; status changes only on the recruiter's confirmation.
- Tests never call Bedrock, Groq, GitHub, S3 or download the model: use the fakes in `backend/tests/fakes.py`.
- No personal data: no real names, emails or phone numbers in data, tests or demo.
- Use the words in `CONTEXT.md` (job, candidate, entity, fit report, tool, drafted action…) in code and UI.

## Commands
- `pytest` — back-end tests
- `uvicorn resume_screener.main:app --app-dir backend --reload` — API on :8000
- `cd frontend && npm run dev` — UI on :5173 (proxies /api to :8000)
- `bash infra/deploy_lambda.sh` — build, push and deploy the Lambda container (see docs/aws-deploy.md)
