"""The OpenAI-compatible client (Groq, Sarvam) speaks the agent's Converse format, so the same
agent loop runs on Bedrock, Sarvam or Groq."""
import json

import httpx

from resume_screener.llm import GroqClient, SARVAM_URL

SPEC = {"name": "normalize_skill", "description": "d",
        "inputSchema": {"json": {"type": "object", "properties": {"name": {"type": "string"}}}}}


def client_with(reply: dict, seen: list):
    def handler(request: httpx.Request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=reply)
    return GroqClient("k", "sarvam-105b", url=SARVAM_URL, auth_header="api-subscription-key",
                      transport=httpx.MockTransport(handler))


def test_converse_translates_tools_and_tool_call_replies():
    reply = {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "\n",
             "tool_calls": [{"id": "call-1", "type": "function",
                             "function": {"name": "normalize_skill", "arguments": "{\"name\": \"ReactJS\"}"}}]}}],
             "usage": {"prompt_tokens": 88, "completion_tokens": 58}}
    seen = []
    resp = client_with(reply, seen).converse([{"role": "user", "content": [{"text": "hi"}]}], system="sys", tools=[SPEC])
    body = seen[0]
    assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert body["tools"] == [{"type": "function", "function": {"name": "normalize_skill", "description": "d",
                                                               "parameters": SPEC["inputSchema"]["json"]}}]
    assert "response_format" not in body
    assert resp["stopReason"] == "tool_use"
    assert resp["output"]["message"]["content"] == [
        {"toolUse": {"toolUseId": "call-1", "name": "normalize_skill", "input": {"name": "ReactJS"}}}]
    assert resp["usage"] == {"inputTokens": 88, "outputTokens": 58}


def test_converse_sends_history_with_tool_calls_and_results():
    reply = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "React."}}]}
    seen = []
    history = [
        {"role": "user", "content": [{"text": "q"}]},
        {"role": "assistant", "content": [{"text": "checking"},
                                          {"toolUse": {"toolUseId": "c1", "name": "normalize_skill", "input": {"name": "js"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "c1", "status": "success", "content": [{"json": {"canonical": "javascript"}}]}},
                                     {"text": "answer now"}]},
    ]
    resp = client_with(reply, seen).converse(history, tools=[SPEC])
    msgs = seen[0]["messages"]
    assert msgs[1] == {"role": "assistant", "content": "checking", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "normalize_skill", "arguments": "{\"name\": \"js\"}"}}]}
    assert msgs[2] == {"role": "tool", "tool_call_id": "c1", "content": "{\"canonical\": \"javascript\"}"}
    assert msgs[3] == {"role": "user", "content": "answer now"}
    assert resp["stopReason"] == "end_turn"
    assert resp["output"]["message"]["content"] == [{"text": "React."}]


def test_unparseable_tool_arguments_reach_the_schema_check_as_bad_input():
    reply = {"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "normalize_skill", "arguments": "{oops"}}]}}]}
    resp = client_with(reply, []).converse([{"role": "user", "content": [{"text": "q"}]}], tools=[SPEC])
    assert resp["output"]["message"]["content"][0]["toolUse"]["input"] == "{oops"


def test_settings_and_deps_build_a_sarvam_client(monkeypatch):
    from resume_screener import deps
    monkeypatch.setenv("LLM_PROVIDER", "sarvam")
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    monkeypatch.delenv("SARVAM_MODEL", raising=False)
    deps._llm.cache_clear()
    try:
        llm = deps.get_llm()
        assert llm.model == "sarvam-105b" and llm.url == SARVAM_URL
        assert llm._client.headers["api-subscription-key"] == "test-key"
    finally:
        deps._llm.cache_clear()
