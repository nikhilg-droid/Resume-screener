"""Amazon Bedrock client (Converse API). Used for fit reports and for the agent's tool calls.

No keys are read here: boto3 takes credentials from the Lambda execution role (or the local
AWS profile), so nothing secret lives in code, the repository or the browser.
"""
from __future__ import annotations

import json
import re

from botocore.exceptions import BotoCoreError, ClientError

from .llm import LLMError

JSON_ONLY = "\nReply with a single JSON object and nothing else."


def extract_json(text: str) -> dict:
    """Models without a JSON mode sometimes wrap the object in fences or a sentence."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise LLMError("LLM reply was not valid JSON")
    try:
        value = json.loads(text[start:end + 1])
    except ValueError as e:
        raise LLMError("LLM reply was not valid JSON") from e
    if not isinstance(value, dict):
        raise LLMError("LLM reply was not a JSON object")
    return value


class BedrockClient:
    def __init__(self, model_id: str, region: str, client=None, max_tokens: int = 1024,
                 temperature: float = 0.2):
        if client is None:
            import boto3
            from botocore.config import Config

            client = boto3.client(
                "bedrock-runtime", region_name=region,
                config=Config(read_timeout=60, retries={"max_attempts": 3, "mode": "standard"}),
            )
        self._client = client
        self.model = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature

    def converse(self, messages: list[dict], system: str | None = None,
                 tools: list[dict] | None = None) -> dict:
        """One Converse call. messages are already in Converse format.
        tools are toolSpec dicts: {name, description, inputSchema: {json: schema}}."""
        kwargs: dict = {
            "modelId": self.model,
            "messages": messages,
            "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": self.temperature},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if tools:
            kwargs["toolConfig"] = {"tools": [{"toolSpec": t} for t in tools]}
        try:
            return self._client.converse(**kwargs)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            if code in ("ThrottlingException", "ServiceQuotaExceededException", "TooManyRequestsException"):
                raise LLMError("Bedrock rate limit reached, try again in a minute") from e
            if code == "AccessDeniedException":
                raise LLMError("Bedrock refused the call: enable model access in the Bedrock console "
                               "and check the IAM role may invoke this model") from e
            raise LLMError(f"Bedrock returned {code or 'an error'}") from e
        except BotoCoreError as e:
            raise LLMError(f"could not reach Bedrock: {e.__class__.__name__}") from e

    def chat_json(self, messages: list[dict]) -> dict:
        """Same interface as GroqClient.chat_json: OpenAI-style messages in, a dict out."""
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        conv = [{"role": m["role"], "content": [{"text": m["content"]}]}
                for m in messages if m["role"] != "system"]
        resp = self.converse(conv, system=(system + JSON_ONLY).strip())
        try:
            parts = resp["output"]["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError("Bedrock reply had no message") from e
        return extract_json("".join(p.get("text", "") for p in parts))
