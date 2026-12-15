"""Public GitHub profile check for verify_github_profile. Only github.com profile URLs are
accepted, so the tool can never be pointed at another host. Without GITHUB_TOKEN the API allows
60 calls an hour (three calls per profile), so set a token for batch verification."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Callable

import httpx

from .matching import normalize_skill

API = "https://api.github.com"
RECENT_DAYS = 90

_USER = r"[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}"
_PROFILE_RE = re.compile(rf"^(?:https?://)?(?:www\.)?github\.com/({_USER})/?$", re.IGNORECASE)
_FIND_RE = re.compile(rf"(?<![\w.])(?:https?://)?(?:www\.)?github\.com/({_USER})(?![\w/-])", re.IGNORECASE)

# Skills GitHub can show evidence for: the languages it detects in repositories.
LANGUAGES = {
    "python", "javascript", "typescript", "java", "c", "c++", "c#", "go", "rust", "ruby", "php",
    "kotlin", "swift", "scala", "r", "dart", "shell", "bash", "html", "css", "sql", "matlab",
    "julia", "perl", "haskell", "elixir", "lua", "objective-c", "jupyter notebook", "vue",
    "solidity", "powershell", "groovy", "clojure", "f#", "hcl", "dockerfile",
}


class GitHubError(Exception):
    pass


def parse_github_url(url: str) -> str:
    m = _PROFILE_RE.match((url or "").strip())
    if not m:
        raise ValueError("only github.com profile URLs (https://github.com/<user>) are accepted")
    return m.group(1)


def find_github_url(text: str) -> str | None:
    m = _FIND_RE.search(text or "")
    return f"https://github.com/{m.group(1)}" if m else None


def _date(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class GitHubClient:
    def __init__(self, token: str | None = None, transport: httpx.BaseTransport | None = None,
                 now: Callable[[], datetime] | None = None):
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "resume-screener"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(base_url=API, headers=headers, timeout=15, transport=transport)
        self._now = now or (lambda: datetime.now(timezone.utc))

    def _get(self, path: str, **params):
        try:
            r = self._client.get(path, params=params or None)
        except httpx.HTTPError as e:
            raise GitHubError(f"could not reach GitHub: {e.__class__.__name__}") from e
        if r.status_code == 404:
            raise GitHubError("GitHub profile not found")
        if r.status_code in (403, 429) and (r.headers.get("x-ratelimit-remaining") == "0" or r.status_code == 429):
            raise GitHubError("GitHub rate limit reached; set GITHUB_TOKEN for batch verification")
        if r.status_code >= 400:
            raise GitHubError(f"GitHub returned HTTP {r.status_code}")
        return r.json()

    def profile_stats(self, username: str) -> dict:
        user = self._get(f"/users/{username}")
        repos = self._get(f"/users/{username}/repos", per_page=100, sort="pushed", type="owner")
        events = self._get(f"/users/{username}/events/public", per_page=100)
        since = self._now() - timedelta(days=RECENT_DAYS)

        own = [r for r in repos if not r.get("fork")]
        langs = Counter(r["language"] for r in own if r.get("language"))
        pushes = [_date(r.get("pushed_at")) for r in own]
        pushes = [p for p in pushes if p]
        commits = sum(
            int((e.get("payload") or {}).get("size") or 0)
            for e in events
            if e.get("type") == "PushEvent" and (_date(e.get("created_at")) or since) > since
        )
        return {
            "username": user.get("login", username),
            "public_repos": user.get("public_repos", len(repos)),
            "original_repos": len(own),
            "top_languages": [{"language": k, "repos": v} for k, v in langs.most_common(6)],
            "repos_pushed_last_90_days": sum(p > since for p in pushes),
            "commits_last_90_days": commits,
            "last_push": max(pushes).date().isoformat() if pushes else None,
        }


def verify_claims(stats: dict, claimed_skills: list[str]) -> dict:
    """Compare claimed skills with the languages GitHub found. Skills that are not programming
    languages (AWS, Excel, leadership) cannot be checked this way and are listed separately."""
    seen = {normalize_skill(item["language"]) for item in stats.get("top_languages", [])}
    supported, no_evidence, not_checkable = [], [], []
    for skill in claimed_skills:
        key = normalize_skill(skill)
        if key in seen:
            supported.append(skill)
        elif key in LANGUAGES:
            no_evidence.append(skill)
        else:
            not_checkable.append(skill)
    return {"supported": supported, "no_evidence": no_evidence, "not_checkable": not_checkable}
