#!/usr/bin/env bash
# Build the back-end container, push it to ECR and run it on AWS Lambda behind a Function URL.
# Idempotent: re-run it to deploy a new version. Needs the AWS CLI v2 (logged in), Docker and Python.
# Works in Git Bash on Windows as well as on Linux/macOS.
#
#   export MODEL_REPO=<hf-user>/resume-ner-distilbert-onnx
#   export BUCKET=<globally-unique-bucket-name>
#   export ALLOWED_ORIGINS=https://<your-app>.vercel.app,http://localhost:5173
#   export DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require'
#   export GITHUB_TOKEN=...            # optional, read-only token for batch GitHub checks
#   export BEDROCK_MODEL_ID=...        # optional; by default the first Nova Lite ID that answers
#   export PERMISSIONS_BOUNDARY=arn:aws:iam::<acct>:policy/...  # if your account requires one on new roles
#   bash infra/deploy_lambda.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Git Bash rewrites arguments that look like paths (/aws/lambda/... -> C:/Program Files/Git/...).
export MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL="*"

: "${MODEL_REPO:?set MODEL_REPO}" "${BUCKET:?set BUCKET}" "${ALLOWED_ORIGINS:?set ALLOWED_ORIGINS}" "${DATABASE_URL:?set DATABASE_URL}"
export REGION=${REGION:-ap-south-1}
export FUNCTION=${FUNCTION:-resume-screener-api}
export BUCKET
ROLE=${ROLE:-resume-screener-lambda}
REPO=${REPO:-resume-screener-api}
export AWS_DEFAULT_REGION=$REGION AWS_PAGER=""

# A Python that actually runs ("python3" on Windows is often a Microsoft Store stub).
PY=""
for candidate in python3 python py; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
    PY=$candidate; break
  fi
done
[ -n "$PY" ] || { echo "Python not found"; exit 1; }

# Refuse a DATABASE_URL that is a placeholder or a partial paste (prints only the host, never the password).
if ! DB_HOST=$("$PY" -c "import os,urllib.parse as u; p=u.urlparse(os.environ['DATABASE_URL'].strip()); assert p.scheme.startswith('postgres') and p.hostname; print(p.hostname)" 2>/dev/null); then
  echo "DATABASE_URL does not look like a Postgres connection string (postgresql://user:password@host/db)."
  echo "Copy it again from Neon (Connect) and re-run: export DATABASE_URL='...'"
  exit 1
fi
echo "database host: $DB_HOST"

# The AWS CLI on Windows ends lines with CR LF; strip the CR from captured values.
awsv() { aws "$@" | tr -d '\r'; }

# Temp files inside the repo, so file:// paths mean the same thing to bash and to aws.exe.
TMP=.deploy-tmp
rm -rf "$TMP"; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT

# ${VAR} substitution for the JSON templates (replaces envsubst, which Git Bash lacks).
render() {
  "$PY" - "$1" "$2" <<'PY'
import json, os, re, sys
os.environ["ORIGINS_JSON"] = json.dumps([o.strip() for o in os.environ["ALLOWED_ORIGINS"].split(",") if o.strip()])
src = open(sys.argv[1], encoding="utf-8").read()
open(sys.argv[2], "w", encoding="utf-8").write(re.sub(r"\$\{(\w+)\}", lambda m: os.environ[m.group(1)], src))
PY
}

echo "== AWS identity"
export ACCOUNT_ID=$(awsv sts get-caller-identity --query Account --output text)
echo "account $ACCOUNT_ID, region $REGION"

echo "== Bedrock check (the agent's model must answer before anything is created)"
bedrock_ok() {
  aws bedrock-runtime converse --model-id "$1" --region "$REGION" \
    --messages '[{"role":"user","content":[{"text":"Reply with the word OK."}]}]' \
    --inference-config '{"maxTokens":5}' >"$TMP/bedrock.out" 2>&1
}
if [ -n "${BEDROCK_MODEL_ID:-}" ]; then
  CANDIDATES=("$BEDROCK_MODEL_ID")
else
  CANDIDATES=(apac.amazon.nova-lite-v1:0 amazon.nova-lite-v1:0)
fi
CHOSEN=""
for id in "${CANDIDATES[@]}"; do
  if bedrock_ok "$id"; then CHOSEN=$id; break; fi
  echo "  $id did not answer: $(tr -d '\r' < "$TMP/bedrock.out" | tail -n 1)"
done
if [ -z "$CHOSEN" ]; then
  echo "No Bedrock model answered in $REGION. Open the Bedrock console in this region, check the model is"
  echo "available to your account (Model catalog / Model access), then re-run. See docs/aws-deploy.md."
  exit 1
fi
export BEDROCK_MODEL_ID=$CHOSEN
echo "  using $BEDROCK_MODEL_ID"

echo "== S3 bucket (private, CORS for browser PUTs, 30-day expiry)"
if ! aws s3api head-bucket --bucket "$BUCKET" >/dev/null 2>&1; then
  aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
render infra/s3-cors.template.json "$TMP/cors.json"
aws s3api put-bucket-cors --bucket "$BUCKET" --cors-configuration "file://$TMP/cors.json"
aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration file://infra/s3-lifecycle.json

echo "== IAM role (least privilege: chosen Bedrock models, this bucket's uploads/, own logs)"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  BOUNDARY_ARGS=()
  [ -n "${PERMISSIONS_BOUNDARY:-}" ] && BOUNDARY_ARGS=(--permissions-boundary "$PERMISSIONS_BOUNDARY")
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document file://infra/lambda-trust-policy.json \
    "${BOUNDARY_ARGS[@]}" >/dev/null
  sleep 10  # new roles take a few seconds to be usable by Lambda
fi
render infra/lambda-policy.template.json "$TMP/policy.json"
aws iam put-role-policy --role-name "$ROLE" --policy-name resume-screener --policy-document "file://$TMP/policy.json"
ROLE_ARN=$(awsv iam get-role --role-name "$ROLE" --query Role.Arn --output text)

echo "== Container image -> ECR"
IMAGE="$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/$REPO:$(git rev-parse --short HEAD)"
aws ecr describe-repositories --repository-names "$REPO" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$REPO" --image-scanning-configuration scanOnPush=true >/dev/null
awsv ecr get-login-password | docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"
docker build --platform linux/amd64 --provenance=false --build-arg MODEL_REPO="$MODEL_REPO" -t "$IMAGE" .
docker push "$IMAGE"

echo "== Lambda function (3 GB RAM, 300 s timeout)"
"$PY" - "$TMP/env.json" <<'PY'
import json, os, sys
env = {k: os.environ[k] for k in ("DATABASE_URL", "ALLOWED_ORIGINS", "GITHUB_TOKEN", "ALLOWED_ORIGIN_REGEX") if os.environ.get(k)}
env.update(S3_BUCKET=os.environ["BUCKET"], LLM_PROVIDER="bedrock",
           BEDROCK_MODEL_ID=os.environ["BEDROCK_MODEL_ID"])
json.dump({"Variables": env}, open(sys.argv[1], "w"))
PY
if aws lambda get-function --function-name "$FUNCTION" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$FUNCTION" --image-uri "$IMAGE" >/dev/null
  aws lambda wait function-updated --function-name "$FUNCTION"
  aws lambda update-function-configuration --function-name "$FUNCTION" --memory-size 3008 --timeout 300 \
    --environment "file://$TMP/env.json" >/dev/null
else
  aws lambda create-function --function-name "$FUNCTION" --package-type Image --code ImageUri="$IMAGE" \
    --role "$ROLE_ARN" --memory-size 3008 --timeout 300 --architectures x86_64 \
    --environment "file://$TMP/env.json" >/dev/null
fi
aws lambda wait function-updated --function-name "$FUNCTION"
aws logs create-log-group --log-group-name "/aws/lambda/$FUNCTION" >/dev/null 2>&1 || true
aws logs put-retention-policy --log-group-name "/aws/lambda/$FUNCTION" --retention-in-days 7

echo "== Function URL (public; CORS is handled by the FastAPI app, not here)"
if ! aws lambda get-function-url-config --function-name "$FUNCTION" >/dev/null 2>&1; then
  aws lambda create-function-url-config --function-name "$FUNCTION" --auth-type NONE >/dev/null
  aws lambda add-permission --function-name "$FUNCTION" --statement-id url-public \
    --action lambda:InvokeFunctionUrl --principal "*" --function-url-auth-type NONE >/dev/null
  aws lambda add-permission --function-name "$FUNCTION" --statement-id url-public-invoke \
    --action lambda:InvokeFunction --principal "*" --invoked-via-function-url >/dev/null 2>&1 || true
fi
URL=$(awsv lambda get-function-url-config --function-name "$FUNCTION" --query FunctionUrl --output text)
URL=${URL%/}
echo
echo "Deployed: $URL"
echo "First call loads the model (cold start, up to ~20 s)..."
curl -fsS --max-time 120 "$URL/api/health" && echo
curl -fsS --max-time 60 "$URL/api/config" && echo
echo "Set VITE_API_URL=$URL in the Vercel project (or frontend/.env.local) and redeploy the front end."
