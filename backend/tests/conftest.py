import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from fakes import DictTagger, FakeGitHub, FakeStorage, ScriptedAgentLLM, converse_reply
from resume_screener import deps
from resume_screener.db import init_db
from resume_screener.main import app

VOCAB = {"Python": "SKILL", "SQL": "SKILL", "AWS": "SKILL", "Docker": "SKILL", "ReactJS": "SKILL",
         "Infosys": "COMPANY", "TCS": "COMPANY", "MBA": "DEGREE", "B.Tech": "DEGREE", "TAPMI": "COLLEGE",
         "5": "YEARS_EXP", "2": "YEARS_EXP", "1": "YEARS_EXP"}


@pytest.fixture
def agent_env():
    """API client wired to fakes, with a scripted Bedrock agent LLM."""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    init_db(engine)
    llm = ScriptedAgentLLM([converse_reply({"text": "Done."})])
    storage, github = FakeStorage(), FakeGitHub()
    app.dependency_overrides[deps.get_engine] = lambda: engine
    app.dependency_overrides[deps.get_tagger] = lambda: DictTagger(VOCAB)
    app.dependency_overrides[deps.get_llm] = lambda: llm
    app.dependency_overrides[deps.get_storage] = lambda: storage
    app.dependency_overrides[deps.get_github] = lambda: github
    yield {"client": TestClient(app), "llm": llm, "storage": storage, "github": github, "engine": engine}
    app.dependency_overrides.clear()
