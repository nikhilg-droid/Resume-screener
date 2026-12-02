"""All settings come from environment variables (Lambda or Vercel project settings).
This is the only module that reads secrets (GROQ_API_KEY, GITHUB_TOKEN). AWS credentials are
never read here: boto3 takes them from the Lambda execution role."""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


@dataclass(frozen=True)
class Settings:
    database_url: str
    llm_provider: str  # bedrock | groq
    bedrock_model_id: str
    aws_region: str
    groq_api_key: str | None
    groq_model: str
    model_dir: str | None
    model_repo: str | None
    s3_bucket: str | None
    github_token: str | None
    allowed_origins: list[str]
    allowed_origin_regex: str | None


def sqlalchemy_url(url: str) -> str:
    """Neon gives postgres:// or postgresql:// URLs; SQLAlchemy needs the psycopg 3 driver named."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def get_settings() -> Settings:
    env = os.environ.get
    return Settings(
        database_url=sqlalchemy_url(env("DATABASE_URL", "sqlite:///./local.db")),
        llm_provider=env("LLM_PROVIDER", "bedrock").strip().lower(),
        # In ap-south-1 Nova Lite may need the APAC inference profile: apac.amazon.nova-lite-v1:0
        bedrock_model_id=env("BEDROCK_MODEL_ID", "amazon.nova-lite-v1:0"),
        aws_region=env("AWS_REGION", "ap-south-1"),
        groq_api_key=env("GROQ_API_KEY") or None,
        groq_model=env("GROQ_MODEL", "llama-3.1-8b-instant"),
        model_dir=env("MODEL_DIR", "models/resume-ner"),
        model_repo=env("MODEL_REPO") or None,
        s3_bucket=env("S3_BUCKET") or None,
        github_token=env("GITHUB_TOKEN") or None,
        allowed_origins=[o.strip() for o in env("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()],
        allowed_origin_regex=env("ALLOWED_ORIGIN_REGEX") or None,
    )
