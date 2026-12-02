"""FastAPI dependencies. Each heavy thing (DB engine, ONNX model, LLM, S3, GitHub client) is
built once per server process and reused. Tests replace these with app.dependency_overrides."""
from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, HTTPException
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from .config import get_settings
from .db import init_db
from .github import GitHubClient
from .ner import WordTagger, load_tagger


@lru_cache
def _engine() -> Engine:
    url = get_settings().database_url
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    init_db(engine)
    return engine


def get_engine() -> Engine:
    return _engine()


def get_db(engine: Engine = Depends(get_engine)):
    with Session(engine) as session:
        yield session


@lru_cache
def _tagger() -> WordTagger:
    s = get_settings()
    return load_tagger(s.model_dir, s.model_repo)


def get_tagger() -> WordTagger:
    try:
        return _tagger()
    except Exception as e:  # missing files, failed download
        raise HTTPException(503, f"NER model is not available: {e}") from e


@lru_cache
def _llm():
    s = get_settings()
    if s.llm_provider == "groq":
        from .llm import GroqClient
        return GroqClient(s.groq_api_key, s.groq_model) if s.groq_api_key else None
    if s.llm_provider == "sarvam":
        from .llm import SARVAM_URL, GroqClient
        if not s.sarvam_api_key:
            return None
        return GroqClient(s.sarvam_api_key, s.sarvam_model, url=SARVAM_URL, auth_header="api-subscription-key")
    from .bedrock import BedrockClient
    return BedrockClient(s.bedrock_model_id, s.aws_region)


def get_llm():
    llm = _llm()
    if llm is None:
        raise HTTPException(503, "No LLM configured: set LLM_PROVIDER=bedrock, or LLM_PROVIDER=sarvam with SARVAM_API_KEY, "
                                 "or LLM_PROVIDER=groq with GROQ_API_KEY")
    return llm


@lru_cache
def _storage():
    s = get_settings()
    if not s.s3_bucket:
        return None
    from .storage import S3Storage
    return S3Storage(s.s3_bucket, s.aws_region)


def get_storage():
    storage = _storage()
    if storage is None:
        raise HTTPException(503, "S3 uploads are not configured: set S3_BUCKET on the server")
    return storage


def s3_configured() -> bool:
    return bool(get_settings().s3_bucket)


@lru_cache
def _github() -> GitHubClient:
    return GitHubClient(get_settings().github_token)


def get_github() -> GitHubClient:
    return _github()
