"""
llm.py
------
One place that builds the chat model, so every agent shares the same client
setup and tests can swap it for a fake (monkeypatch `graph.llm.get_llm`).

The client is created lazily (first call), so importing the app does not
need any provider credentials.

Provider: `LLM_PROVIDER=groq` or `LLM_PROVIDER=azure`. If it is not set, Groq is
used when GROQ_API_KEY exists, otherwise Azure OpenAI.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage

load_dotenv()

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# How many recent messages an agent sees. Keeps token cost bounded on long chats.
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "30"))


def get_provider() -> str:
    """Which LLM backend to use: 'groq' or 'azure'."""
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        if explicit not in ("groq", "azure"):
            raise ValueError("LLM_PROVIDER must be 'groq' or 'azure'")
        return explicit
    return "groq" if os.getenv("GROQ_API_KEY") else "azure"


def get_model_label() -> str:
    """Provider and model, for logs and for recording eval results."""
    if get_provider() == "groq":
        return f"groq:{os.getenv('GROQ_MODEL', DEFAULT_GROQ_MODEL)}"
    return f"azure:{os.getenv('AZURE_OPENAI_CHAT_DEPLOYMENT')}"


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.0):
    """Return a cached chat client (Groq or Azure OpenAI) for the given temperature."""
    if get_provider() == "groq":
        from langchain_groq import ChatGroq

        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set")

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature,
            timeout=60,
            max_retries=2,
        )

    from langchain_openai import AzureChatOpenAI

    return AzureChatOpenAI(
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
        temperature=temperature,
    )


def recent_messages(
    messages: list[BaseMessage], limit: int | None = None
) -> list[BaseMessage]:
    """
    Last `limit` messages, trimmed so the window starts at a HumanMessage.
    Starting mid-way could leave a ToolMessage without the AI message that
    asked for it, which the API rejects.
    """
    limit = limit or MAX_HISTORY_MESSAGES
    window = list(messages[-limit:])
    while window and not isinstance(window[0], HumanMessage):
        window.pop(0)
    return window
