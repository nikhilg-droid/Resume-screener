"""Fit report from the Groq LLM: a short summary and five interview questions for the gaps.

The API key is used only in the Authorization header here, on the server.
"""
from __future__ import annotations

import hashlib
import json

import httpx

from .matching import SkillMatch

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
SARVAM_URL = "https://api.sarvam.ai/v1/chat/completions"
MAX_RESUME_CHARS = 6000
MAX_JD_CHARS = 3000


class LLMError(Exception):
    pass


class GroqClient:
    def __init__(self, api_key: str, model: str, transport: httpx.BaseTransport | None = None,
                 url: str = GROQ_URL, auth_header: str = "Authorization"):
        """Groq by default. The same client talks to any OpenAI-compatible chat API
        (used by ml/generate_data.py to write training data with another provider)."""
        self.model = model
        self.url = url
        value = f"Bearer {api_key}" if auth_header == "Authorization" else api_key
        self._client = httpx.Client(headers={auth_header: value}, timeout=60, transport=transport)

    def _post(self, body: dict) -> dict:
        try:
            r = self._client.post(self.url, json=body)
        except httpx.HTTPError as e:
            raise LLMError(f"could not reach the LLM: {e.__class__.__name__}") from e
        if r.status_code == 429:
            raise LLMError("rate limit reached, try again in a minute")
        if r.status_code >= 400:
            raise LLMError(f"LLM returned HTTP {r.status_code}")
        try:
            return r.json()
        except ValueError as e:
            raise LLMError("LLM reply was not JSON") from e

    def chat_json(self, messages: list[dict]) -> dict:
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        try:
            return json.loads(self._post(body)["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise LLMError("LLM reply was not valid JSON") from e

    def converse(self, messages: list[dict], system: str | None = None,
                 tools: list[dict] | None = None) -> dict:
        """The agent loop speaks the Bedrock Converse format. Translate it to OpenAI-style
        chat completions with function tools and back, so the same loop runs on Groq or Sarvam."""
        body: dict = {"model": self.model, "messages": converse_to_openai(messages, system), "temperature": 0.2}
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"], "parameters": t["inputSchema"]["json"]}}
                for t in tools]
        reply = self._post(body)
        try:
            message = reply["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError("LLM reply had no message") from e
        content: list[dict] = []
        if (message.get("content") or "").strip():
            content.append({"text": message["content"].strip()})
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                args = fn.get("arguments")  # fails the tool's schema check and is reported to the model
            content.append({"toolUse": {"toolUseId": call.get("id", ""), "name": fn.get("name", ""), "input": args}})
        usage = reply.get("usage") or {}
        return {
            "output": {"message": {"role": "assistant", "content": content}},
            "stopReason": "tool_use" if any("toolUse" in c for c in content) else "end_turn",
            "usage": {"inputTokens": usage.get("prompt_tokens", 0), "outputTokens": usage.get("completion_tokens", 0)},
        }


def converse_to_openai(messages: list[dict], system: str | None = None) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        texts = [c["text"] for c in m["content"] if "text" in c]
        if m["role"] == "assistant":
            msg: dict = {"role": "assistant", "content": "\n".join(texts)}
            calls = [c["toolUse"] for c in m["content"] if "toolUse" in c]
            if calls:
                msg["tool_calls"] = [{"id": u["toolUseId"], "type": "function", "function": {
                    "name": u["name"], "arguments": json.dumps(u["input"])}} for u in calls]
            out.append(msg)
            continue
        for c in m["content"]:
            if "toolResult" in c:
                r = c["toolResult"]
                parts = [json.dumps(p["json"]) if "json" in p else p.get("text", "") for p in r["content"]]
                out.append({"role": "tool", "tool_call_id": r["toolUseId"], "content": "\n".join(parts)})
        if texts:
            out.append({"role": "user", "content": "\n".join(texts)})
    return out


SYSTEM_PROMPT = """You help a recruiter screen resumes for one job.
Reply with JSON only, in this shape:
{"summary": "<3 to 4 sentences: how well the candidate fits the job, citing evidence from the resume>",
 "questions": ["<q1>", "<q2>", "<q3>", "<q4>", "<q5>"]}
Write exactly five interview questions. Aim them at the missing skills and at claims in the
resume that need checking. Do not invent facts that are not in the resume."""


def build_fit_messages(
    job_title: str,
    job_description: str,
    resume_text: str,
    entities: dict[str, list[str]],
    match: SkillMatch,
) -> list[dict]:
    found = "\n".join(f"- {label}: {', '.join(vals)}" for label, vals in entities.items() if vals) or "- none"
    user = (
        f"JOB TITLE: {job_title}\n\n"
        f"JOB DESCRIPTION:\n{job_description[:MAX_JD_CHARS]}\n\n"
        f"RESUME:\n{resume_text[:MAX_RESUME_CHARS]}\n\n"
        f"DETAILS PULLED FROM THE RESUME BY OUR NER MODEL:\n{found}\n\n"
        f"SKILL MATCH: {match.score}%\n"
        f"Matched skills: {', '.join(match.matched) or 'none'}\n"
        f"Missing skills: {', '.join(match.missing) or 'none'}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_fit_report(raw: dict) -> dict:
    summary = raw.get("summary")
    questions = raw.get("questions")
    if not isinstance(summary, str) or not summary.strip():
        raise LLMError("fit report has no summary")
    if not isinstance(questions, list):
        raise LLMError("fit report questions are not a list")
    questions = [q.strip() for q in questions if isinstance(q, str) and q.strip()]
    if len(questions) < 5:
        raise LLMError("fit report has fewer than five questions")
    return {"summary": summary.strip(), "questions": questions[:5]}


def fit_input_hash(model: str, messages: list[dict]) -> str:
    """Cache key: the same model and the same prompt never go to Groq twice."""
    payload = json.dumps({"model": model, "messages": messages}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
