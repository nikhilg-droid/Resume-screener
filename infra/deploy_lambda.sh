#!/usr/bin/env bash
# Build the back-end container, push it to ECR and run it on AWS Lambda behind a Function URL.
# Idempotent: re-run it to deploy a new version. Needs the AWS CLI (logged in), Docker and envsubst.
#
#   export MODEL_REPO=<hf-user>/resume-ner-distilbert-onnx
#   export BUCKET=<globally-unique-bucket-name>
#   export ALLOWED_ORIGINS=https://<your-app>.vercel.app,http://localhost:5173
#   export DATABASE_URL='postgresql://...neon.tech/neondb?sslmode=require'
#   export GITHUB_TOKEN=...            # optional, read-only token for batch GitHub checks
#   export BEDROCK_MODEL_ID=apac.amazon.nova-lite-v1:0   # optional; see docs/aws-deploy.md
#   bash infra/deploy_lambda.sh
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MODEL_REPO:?set MODEL_REPO}" "${BUCKET:?set BUCKET}" "${ALLOWED_ORIGINS:?set ALLOWED_ORIGINS}" "${DATABASE_URL:?set DATABASE_URL}"
export REGION=${REGION:-ap-south-1}
export FUNCTION=${FUNCTION:-resume-screener-api}
ROLE=${ROLE:-resume-screener-lambda}
REPO=${REPO:-resume-screener-api}
BEDROCK_MODEL_ID=${BEDROCK_MODEL_ID:-amazon.nova-lite-v1:0}
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
IMAGE="$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/$REPO:$(git rev-parse --short HEAD)"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
export AWS_DEFAULT_REGION=$REGION

echo "== S3 bucket (private, CORS for browser PUTs, 30-day expiry)"
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
export ORIGINS_JSON=$(python3 -c 'import json,os; print(json.dumps([o.strip() for o in os.environ["ALLOWED_ORIGINS"].split(",") if o.strip()]))')
envsubst < infra/s3-cors.template.json > "$TMP/cors.json"
aws s3api put-bucket-cors --bucket "$BUCKET" --cors-configuration "file://$TMP/cors.json"
aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --lifecycle-configuration file://infra/s3-lifecycle.json

echo "== IAM role (least privilege: chosen Bedrock models, this bucket's uploads/, own logs)"
if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document file://infra/lambda-trust-policy.json >/dev/null
  sleep 10  # new roles take a few seconds to be usable by Lambda
fi
envsubst < infra/lambda-policy.template.json > "$TMP/policy.json"
aws iam put-role-policy --role-name "$ROLE" --policy-name resume-screener --policy-document "file://$TMP/policy.json"
ROLE_ARN=$(aws iam get-role --role-name "$ROLE" --query Role.Arn --output text)

echo "== Container image -> ECR"
aws ecr describe-repositories --repository-names "$REPO" >/dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$REPO" --image-scanning-configuration scanOnPush=true >/dev/null
aws ecr get-login-password | docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"
docker build --platform linux/amd64 --provenance=false --build-arg MODEL_REPO="$MODEL_REPO" -t "$IMAGE" .
docker push "$IMAGE"

echo "== Lambda function (3 GB RAM, 300 s timeout)"
python3 - "$TMP/env.json" <<'PY'
import json, os, sys
env = {k: os.environ[k] for k in ("DATABASE_URL", "ALLOWED_ORIGINS", "GITHUB_TOKEN", "ALLOWED_ORIGIN_REGEX") if os.environ.get(k)}
env.update(S3_BUCKET=os.environ["BUCKET"], LLM_PROVIDER="bedrock",
           BEDROCK_MODEL_ID=os.environ.get("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0"))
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
aws logs create-log-group --log-group-name "/aws/lambda/$FUNCTION" 2>/dev/null || true
aws logs put-retention-policy --log-group-name "/aws/lambda/$FUNCTION" --retention-in-days 7

echo "== Function URL (public; CORS is handled by the FastAPI app, not here)"
if ! aws lambda get-function-url-config --function-name "$FUNCTION" >/dev/null 2>&1; then
  aws lambda create-function-url-config --function-name "$FUNCTION" --auth-type NONE >/dev/null
  aws lambda add-permission --function-name "$FUNCTION" --statement-id url-public \
    --action lambda:InvokeFunctionUrl --principal "*" --function-url-auth-type NONE >/dev/null
  aws lambda add-permission --function-name "$FUNCTION" --statement-id url-public-invoke \
    --action lambda:InvokeFunction --principal "*" --invoked-via-function-url >/dev/null 2>&1 || true
fi
URL=$(aws lambda get-function-url-config --function-name "$FUNCTION" --query FunctionUrl --output text)
echo
echo "Deployed. Set VITE_API_URL=${URL%/} in the Vercel project and redeploy the front end."
curl -fsS "${URL%/}/api/health" && echo
