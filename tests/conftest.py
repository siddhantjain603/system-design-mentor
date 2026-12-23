"""Shared test helpers: a scripted fake LLM so no Azure key or network is needed."""

import pytest
from langchain_core.messages import AIMessage

from graph import llm as llm_module


class FakeLLM:
    """
    Stands in for AzureChatOpenAI.
    - Supervisor calls (system prompt mentions "routing supervisor") get `intent`.
    - Agent calls pop the next scripted AIMessage from `script`.
    Every call's messages are kept in `calls` so tests can inspect the prompt.
    """

    def __init__(self, intent="learn", script=None):
        self.intent = intent
        self.script = list(script or [])
        self.calls: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if "routing supervisor" in str(messages[0].content):
            return AIMessage(content=self.intent)
        if not self.script:
            return AIMessage(content="(no more scripted replies)")
        return self.script.pop(0)


def tool_call(name, args, call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def fake_llm(monkeypatch):
    def install(intent="learn", script=None):
        fake = FakeLLM(intent, script)
        monkeypatch.setattr(llm_module, "get_llm", lambda temperature=0.0: fake)
        return fake

    return install


@pytest.fixture
def sessions_dir(tmp_path, monkeypatch):
    from persistence import session_store

    monkeypatch.setattr(session_store, "SESSIONS_DIR", tmp_path)
    return tmp_path
