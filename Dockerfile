# Back-end container for AWS Lambda (Function URL, 3 GB RAM).
# The quantised NER model (~65 MB) is baked into the image, so there is no download at cold start.
#   docker build --platform linux/amd64 --provenance=false \
#     --build-arg MODEL_REPO=<hf-user>/resume-ner-distilbert-onnx -t resume-screener-api .
FROM public.ecr.aws/lambda/python:3.12

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY backend/resume_screener ${LAMBDA_TASK_ROOT}/resume_screener
COPY backend/lambda_handler.py ${LAMBDA_TASK_ROOT}/

# Fetch model.onnx, tokenizer.json and labels.json from the Hugging Face Hub at build time.
ARG MODEL_REPO
RUN test -n "$MODEL_REPO" || (echo "pass --build-arg MODEL_REPO=<hf-user>/<repo>" && exit 1)
RUN python -c "from resume_screener.ner import download_model; download_model('${MODEL_REPO}', '/opt/model')"
ENV MODEL_DIR=/opt/model \
    LLM_PROVIDER=bedrock

CMD ["lambda_handler.handler"]
