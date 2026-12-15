import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from resume_screener.bedrock import BedrockClient, extract_json
from resume_screener.llm import LLMError


class StubRuntime:
    """Stands in for boto3.client('bedrock-runtime')."""

    def __init__(self, reply_text="{}", error=None):
        self.reply_text, self.error = reply_text, error
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return {"output": {"message": {"role": "assistant", "content": [{"text": self.reply_text}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 10, "outputTokens": 5}}


def client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "x"}}, "Converse")


def test_chat_json_maps_openai_style_messages_to_converse():
    rt = StubRuntime('{"summary": "ok", "questions": []}')
    c = BedrockClient("amazon.nova-lite-v1:0", "ap-south-1", client=rt)
    out = c.chat_json([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}])
    assert out == {"summary": "ok", "questions": []}
    call = rt.calls[0]
    assert call["modelId"] == "amazon.nova-lite-v1:0"
    assert call["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert call["system"][0]["text"].startswith("be brief")
    assert "toolConfig" not in call


def test_converse_passes_tools_as_tool_specs():
    rt = StubRuntime()
    c = BedrockClient("m", "ap-south-1", client=rt)
    spec = {"name": "t", "description": "d", "inputSchema": {"json": {"type": "object"}}}
    c.converse([{"role": "user", "content": [{"text": "q"}]}], system="s", tools=[spec])
    assert rt.calls[0]["toolConfig"] == {"tools": [{"toolSpec": spec}]}


def test_extract_json_strips_code_fences_and_chatter():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}
    with pytest.raises(LLMError):
        extract_json("no json here")


@pytest.mark.parametrize("err,needle", [
    (client_error("ThrottlingException"), "rate limit"),
    (client_error("AccessDeniedException"), "model access"),
    (client_error("ValidationException"), "Bedrock"),
    (EndpointConnectionError(endpoint_url="https://x"), "reach"),
])
def test_bedrock_errors_become_llm_errors(err, needle):
    c = BedrockClient("m", "ap-south-1", client=StubRuntime(error=err))
    with pytest.raises(LLMError, match=needle):
        c.chat_json([{"role": "user", "content": "hi"}])
