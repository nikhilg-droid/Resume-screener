from datetime import datetime, timezone

import httpx
import pytest

from resume_screener.github import GitHubClient, GitHubError, parse_github_url, verify_claims, find_github_url

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("url,user", [
    ("https://github.com/octo-dev", "octo-dev"),
    ("http://www.github.com/octo-dev/", "octo-dev"),
    ("github.com/octo", "octo"),
])
def test_parse_github_url_accepts_profile_urls(url, user):
    assert parse_github_url(url) == user


@pytest.mark.parametrize("url", [
    "https://gitlab.com/octo", "https://github.com.evil.com/octo", "https://github.com/octo/repo",
    "https://api.github.com/users/octo", "file:///etc/passwd", "https://github.com/",
])
def test_parse_github_url_rejects_everything_else(url):
    with pytest.raises(ValueError):
        parse_github_url(url)


def test_find_github_url_in_resume():
    assert find_github_url("Links: github.com/octo-dev | linkedin") == "https://github.com/octo-dev"
    assert find_github_url("no links") is None


def fake_github(status=200, headers=None):
    seen = []

    def handler(request: httpx.Request):
        seen.append(request)
        if status != 200:
            return httpx.Response(status, json={"message": "x"}, headers=headers or {})
        path = request.url.path
        if path == "/users/octo":
            return httpx.Response(200, json={"login": "octo", "public_repos": 4, "created_at": "2020-01-01T00:00:00Z"})
        if path == "/users/octo/repos":
            return httpx.Response(200, json=[
                {"name": "a", "fork": False, "language": "Python", "pushed_at": "2026-11-20T00:00:00Z"},
                {"name": "b", "fork": False, "language": "Python", "pushed_at": "2025-01-01T00:00:00Z"},
                {"name": "c", "fork": False, "language": "JavaScript", "pushed_at": "2026-10-01T00:00:00Z"},
                {"name": "d", "fork": True, "language": "Go", "pushed_at": "2026-11-29T00:00:00Z"},
            ])
        if path == "/users/octo/events/public":
            return httpx.Response(200, json=[
                {"type": "PushEvent", "created_at": "2026-11-20T00:00:00Z", "payload": {"size": 3}},
                {"type": "PushEvent", "created_at": "2026-01-01T00:00:00Z", "payload": {"size": 9}},
                {"type": "WatchEvent", "created_at": "2026-11-21T00:00:00Z", "payload": {}},
            ])
        return httpx.Response(404, json={})

    return httpx.MockTransport(handler), seen


def test_profile_stats_counts_repos_languages_and_recent_commits():
    transport, seen = fake_github()
    stats = GitHubClient(token="tok", transport=transport, now=lambda: NOW).profile_stats("octo")
    assert stats["public_repos"] == 4
    assert stats["original_repos"] == 3
    assert stats["top_languages"] == [{"language": "Python", "repos": 2}, {"language": "JavaScript", "repos": 1}]
    assert stats["repos_pushed_last_90_days"] == 2
    assert stats["commits_last_90_days"] == 3
    assert stats["last_push"] == "2026-11-20"
    assert seen[0].headers["authorization"] == "Bearer tok"


def test_profile_without_token_sends_no_auth_header():
    transport, seen = fake_github()
    GitHubClient(transport=transport, now=lambda: NOW).profile_stats("octo")
    assert "authorization" not in seen[0].headers


def test_missing_profile_and_rate_limit_are_clear_errors():
    t404, _ = fake_github(404)
    with pytest.raises(GitHubError, match="not found"):
        GitHubClient(transport=t404).profile_stats("octo")
    t403, _ = fake_github(403, {"x-ratelimit-remaining": "0"})
    with pytest.raises(GitHubError, match="rate limit"):
        GitHubClient(transport=t403).profile_stats("octo")


def test_verify_claims_splits_supported_unsupported_and_uncheckable():
    stats = {"top_languages": [{"language": "Python", "repos": 2}, {"language": "JavaScript", "repos": 1}]}
    v = verify_claims(stats, ["python", "JS", "Rust", "AWS"])
    assert v["supported"] == ["python", "JS"]
    assert v["no_evidence"] == ["Rust"]
    assert v["not_checkable"] == ["AWS"]
