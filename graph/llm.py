"""
llm.py
------
One place that builds the chat model, so every agent shares the same client
setup and tests can swap it for a fake (monkeypatch `graph.llm.get_llm`).

The client is created lazily (first call), so importing the app does not
need Azure credentials.
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage

load_dotenv()

# How many recent messages an agent sees. Keeps token cost bounded on long chats.
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "30"))


@lru_cache(maxsize=8)
def get_llm(temperature: float = 0.0):
    """Return a cached AzureChatOpenAI client for the given temperature."""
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
