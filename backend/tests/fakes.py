"""Stand-ins for the ONNX model and the Groq API, so tests are fast and offline."""


class DictTagger:
    """Tags a word B-<label> if it is in the dictionary. Multi-word entries are not needed in tests."""

    def __init__(self, vocab: dict[str, str]):
        self.vocab = {k.lower(): v for k, v in vocab.items()}
        self.calls: list[list[str]] = []

    def tag(self, words: list[str]) -> list[str]:
        self.calls.append(words)
        return [f"B-{self.vocab[w.lower()]}" if w.lower() in self.vocab else "O" for w in words]


class FakeLLM:
    """Returns a canned JSON reply and records every prompt it was sent."""

    def __init__(self, reply: dict | None = None):
        self.reply = reply or {
            "summary": "Strong Python background; no cloud experience.",
            "questions": [f"Question {i}?" for i in range(1, 6)],
        }
        self.calls: list[list[dict]] = []

    def chat_json(self, messages: list[dict]) -> dict:
        self.calls.append(messages)
        return self.reply


def tool_use(name: str, args: dict, use_id: str = "t1") -> dict:
    return {"toolUse": {"toolUseId": use_id, "name": name, "input": args}}


def converse_reply(*content: dict, stop: str | None = None, tokens=(100, 20)) -> dict:
    """A Bedrock Converse response with the given content blocks."""
    if stop is None:
        stop = "tool_use" if any("toolUse" in c for c in content) else "end_turn"
    return {"output": {"message": {"role": "assistant", "content": list(content)}},
            "stopReason": stop, "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1]}}


class ScriptedAgentLLM(FakeLLM):
    """Bedrock stand-in for the agent: returns scripted Converse replies in order and records
    every call. When the script runs out it keeps asking for the last reply."""

    model = "fake-bedrock"

    def __init__(self, replies: list[dict] | None = None, reply: dict | None = None):
        super().__init__(reply)
        self.replies = list(replies or [])
        self.converse_calls: list[dict] = []

    def converse(self, messages, system=None, tools=None):
        import copy
        self.converse_calls.append({"messages": copy.deepcopy(messages), "system": system, "tools": tools})
        if len(self.replies) > 1:
            return self.replies.pop(0)
        return self.replies[0]


class FakeStorage:
    def __init__(self):
        self.objects: dict[str, bytes] = {}

    def presign_upload(self, key, content_type="application/pdf"):
        return {"key": key, "url": f"https://s3.example/{key}", "method": "PUT",
                "headers": {"Content-Type": content_type}}

    def read(self, key, max_bytes=None):
        from resume_screener.storage import StorageError
        if key not in self.objects:
            raise StorageError("uploaded file could not be read from S3")
        return self.objects[key]


class FakeGitHub:
    def __init__(self, stats: dict | None = None):
        self.stats = stats or {"username": "octo", "public_repos": 5, "original_repos": 4,
                               "top_languages": [{"language": "Python", "repos": 3}],
                               "repos_pushed_last_90_days": 2, "commits_last_90_days": 17,
                               "last_push": "2026-11-20"}
        self.calls: list[str] = []

    def profile_stats(self, username):
        self.calls.append(username)
        return self.stats
