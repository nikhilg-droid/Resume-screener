# Deploying: React on Vercel, FastAPI + ONNX on AWS Lambda

Region: **ap-south-1 (Mumbai)** for everything on AWS.

```
Browser (Vercel) ──HTTPS──▶ Lambda Function URL ──▶ FastAPI container (3 GB, model baked in)
     │                                                  ├─▶ Neon Postgres (entities, scores, caches)
     └──pre-signed PUT──▶ S3 (raw PDFs) ◀──GetObject────┤
                                                        ├─▶ Bedrock Converse (Nova Lite / Haiku 4.5)
                                                        └─▶ GitHub REST API (profile checks)
```

## 1. One-time AWS setup
1. **Bedrock model access**: Bedrock console (ap-south-1) → *Model access* → enable **Amazon Nova Lite**
   (and Claude Haiku 4.5 if you want the upgrade). Check whether the console lists an
   **inference profile** for Nova Lite in Mumbai (usually `apac.amazon.nova-lite-v1:0`); if calls with
   `amazon.nova-lite-v1:0` fail with a validation error, use the profile ID as `BEDROCK_MODEL_ID`.
2. **Model on the Hub**: run `ml/train_ner.ipynb`; it publishes `model.onnx`, `tokenizer.json`, `labels.json`.
3. **Neon**: create a project (free plan) and copy its connection string.

## 2. Deploy the back end
Needs the AWS CLI v2 (`aws configure` with your access key), Docker and Python. On Windows run it from
**Git Bash** with Docker Desktop running; the script handles CRLF output and Git Bash path rewriting.
It first calls Bedrock with `apac.amazon.nova-lite-v1:0`, then `amazon.nova-lite-v1:0`, and stops before creating
anything if neither answers (set `BEDROCK_MODEL_ID` to force one). If your account only allows new roles with a
permissions boundary (common in shared class accounts), set `PERMISSIONS_BOUNDARY` to that policy's ARN.

```bash
export MODEL_REPO=<hf-user>/resume-ner-distilbert-onnx
export BUCKET=<globally-unique-bucket-name>
export ALLOWED_ORIGINS=https://<your-app>.vercel.app,http://localhost:5173
export DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require'
export GITHUB_TOKEN=<optional read-only token>
bash infra/deploy_lambda.sh
```

The script is idempotent; re-run it to ship a new version. It:
- creates the private S3 bucket with CORS for browser `PUT`s from your origins and a 30-day expiry on `uploads/`;
- creates the IAM role with `infra/lambda-policy.template.json`: **only** `bedrock:InvokeModel` on Nova Lite /
  Haiku 4.5, `s3:GetObject`/`PutObject` on `<bucket>/uploads/*`, and the function's own logs;
- builds the image (`Dockerfile`, model downloaded into `/opt/model` at build time), pushes it to ECR;
- creates or updates the function (3,008 MB, 300 s timeout) with its environment variables, 7-day log retention;
- creates a public Function URL and prints it.

CORS is handled by FastAPI (`ALLOWED_ORIGINS`, optional `ALLOWED_ORIGIN_REGEX` for preview URLs).
Do **not** also enable CORS on the Function URL, or browsers see duplicate headers.

All credentials stay in Lambda environment variables or the execution role, never in React code or the repository.
`DATABASE_URL` and `GITHUB_TOKEN` are secrets: for anything beyond a demo, move them to SSM Parameter Store / Secrets Manager.

> Note: since late 2025 a public Function URL needs both `lambda:InvokeFunctionUrl` and `lambda:InvokeFunction`
> permissions. The script adds both; if your AWS CLI is too old for `--invoked-via-function-url` and the URL
> answers 403, add the second permission in the console (Configuration → Permissions).

## 3. Deploy the front end on Vercel
1. Import the repository in Vercel (framework preset: Other; `vercel.json` builds `frontend/`).
2. Settings → Environment Variables: `VITE_API_URL` = the Function URL without the trailing slash.
3. Deploy, then add the Vercel domain to `ALLOWED_ORIGINS` and re-run the deploy script if you had not.

## Fallback: everything on Vercel (alternative C in the brief)
Leave `VITE_API_URL` unset and set the back-end variables (`DATABASE_URL`, `LLM_PROVIDER`, AWS keys for an IAM user
with the same policy, `MODEL_REPO`, …) in the Vercel project; `api/index.py` serves the same API as a Python function.
Requests are capped at 4.5 MB and 300 s on Hobby, so upload PDFs in small batches (or keep S3 uploads on).

## Cost controls
Nova Lite by default, cached fit reports and agent answers in Postgres, 5-step agent cap, no always-on SageMaker
endpoint or OpenSearch. Expected demo cost is about **$0.56 / ₹53 a month** (see the project brief, section 6).
