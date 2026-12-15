"""S3 batch upload flow, candidate status, CORS and the public config endpoint."""
from test_api import make_pdf


def new_job(client):
    return client.post("/api/jobs", json={"title": "Dev", "description": "Python and AWS"}).json()


def test_presign_then_process_uploaded_pdfs(agent_env):
    client, storage = agent_env["client"], agent_env["storage"]
    job = new_job(client)
    r = client.post(f"/api/jobs/{job['id']}/uploads", json={"files": [{"filename": "r1.pdf"}, {"filename": "r2.pdf"}]})
    assert r.status_code == 200, r.text
    uploads = r.json()["uploads"]
    assert len(uploads) == 2 and uploads[0]["method"] == "PUT"
    storage.objects[uploads[0]["key"]] = make_pdf("Skills: Python and AWS")
    storage.objects[uploads[1]["key"]] = b"not a pdf"
    r = client.post(f"/api/jobs/{job['id']}/candidates/s3",
                    json={"files": [{"key": u["key"], "filename": u["filename"]} for u in uploads]})
    out = r.json()
    assert [c["label"] for c in out["created"]] == ["r1"]
    assert out["created"][0]["source"] == "pdf" and out["created"][0]["match"]["score"] == 100
    assert out["errors"] == [{"filename": "r2.pdf", "error": "file is not a PDF"}]


def test_s3_keys_from_another_job_are_refused(agent_env):
    client = agent_env["client"]
    a, b = new_job(client), new_job(client)
    key = client.post(f"/api/jobs/{a['id']}/uploads", json={"files": [{"filename": "x.pdf"}]}).json()["uploads"][0]["key"]
    r = client.post(f"/api/jobs/{b['id']}/candidates/s3", json={"files": [{"key": key, "filename": "x.pdf"}]})
    assert r.json()["errors"][0]["error"] == "unknown upload key"


def test_batch_limits(agent_env):
    client = agent_env["client"]
    job = new_job(client)
    files = [{"filename": f"{i}.pdf"} for i in range(51)]
    assert client.post(f"/api/jobs/{job['id']}/uploads", json={"files": files}).status_code == 422


def test_candidate_status_and_github_link(agent_env):
    client = agent_env["client"]
    job = new_job(client)
    c = client.post(f"/api/jobs/{job['id']}/candidates", json={"resume_text": "Python. github.com/octo"}).json()
    assert c["status"] == "new" and c["ref"] == f"C{c['id']}"
    assert c["github_url"] == "https://github.com/octo"
    r = client.patch(f"/api/candidates/{c['id']}", json={"status": "shortlisted"})
    assert r.json()["status"] == "shortlisted"
    assert client.patch(f"/api/candidates/{c['id']}", json={"status": "hired!"}).status_code == 422


def test_fit_report_prompt_is_scrubbed(agent_env):
    client, llm = agent_env["client"], agent_env["llm"]
    job = new_job(client)
    text = "ASHA RAO\nasha@example.com | +91-9876543210\nSkills: Python"
    c = client.post(f"/api/jobs/{job['id']}/candidates", json={"resume_text": text}).json()
    client.post(f"/api/candidates/{c['id']}/fit-report")
    prompt = llm.calls[0][-1]["content"]
    assert "ASHA" not in prompt and "example.com" not in prompt and "9876543210" not in prompt
    assert f"Candidate C{c['id']}" in prompt


def test_cors_allows_the_configured_frontend_origin(agent_env):
    client = agent_env["client"]
    r = client.options("/api/jobs", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"
    r = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_config_endpoint_shows_features_but_no_secrets(agent_env):
    out = agent_env["client"].get("/api/config").json()
    assert set(out) >= {"llm_provider", "llm_model", "s3_uploads", "agent", "max_agent_steps"}
    assert out["max_agent_steps"] == 5
