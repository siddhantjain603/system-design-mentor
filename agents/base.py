"""
base.py
-------
The tool-calling loop shared by the tutor, practice and interviewer agents.

What it guarantees (these were separate bugs in the first version):
  * returns ONLY the messages created this turn, so the system prompt and the
    old history are never written back into the state again;
  * a tool that raises does not crash the request - the model gets the error;
  * the loop stops after MAX_TOOL_ROUNDS instead of running forever;
  * every tool call is traced (tool name, args, latency, success).
"""

import logging
import time
from typing import Callable

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

from graph import llm as llm_factory
from graph.llm import recent_messages
from graph.state import MentorState

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 5
MAX_TRACES = 200

FALLBACK_REPLY = (
    "Sorry, I got stuck while working on that. Could you rephrase or try again?"
)


def tool_result_text(result) -> str:
    """Tools may return a plain string or a dict with display/prompt text."""
    if isinstance(result, dict):
        return str(result.get("display") or result.get("prompt") or result)
    return str(result)


def cap_traces(traces: list[dict]) -> list[dict]:
    return traces[-MAX_TRACES:]


def run_tool_loop(
    *,
    agent: str,
    state: MentorState,
    system_prompt: str,
    tools: list,
    temperature: float,
    dispatch: Callable[[str, dict], object],
) -> tuple[list, list[dict]]:
    """
    Run one agent turn.

    `dispatch(tool_name, tool_args)` executes a tool and returns its result;
    agent-specific state updates happen inside it (closure variables).

    Returns (new_messages, traces).
    """
    start = time.time()
    traces = list(state.get("traces", []))
    llm = llm_factory.get_llm(temperature).bind_tools(tools)

    convo = [SystemMessage(content=system_prompt)] + recent_messages(state["messages"])
    new_messages: list = []

    response = llm.invoke(convo)
    new_messages.append(response)
    convo.append(response)

    rounds = 0
    while response.tool_calls and rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        for call in response.tool_calls:
            t0 = time.time()
            ok = True
            try:
                result = dispatch(call["name"], call["args"])
            except Exception as exc:  # tool failure must not kill the chat turn
                logger.exception("tool %s failed", call["name"])
                result = f"Tool error: {exc}"
                ok = False

            traces.append({
                "stage": "tool_call",
                "timestamp": time.time(),
                "agent": agent,
                "tool_name": call["name"],
                "tool_args": str(call["args"])[:300],
                "elapsed_ms": round((time.time() - t0) * 1000, 2),
                "success": ok,
            })
            tool_msg = ToolMessage(
                content=tool_result_text(result), tool_call_id=call["id"]
            )
            new_messages.append(tool_msg)
            convo.append(tool_msg)

        response = llm.invoke(convo)
        new_messages.append(response)
        convo.append(response)

    if response.tool_calls:
        # Still asking for tools after the limit: drop the dangling tool-call
        # message (it has no ToolMessage answers) and reply with a fallback.
        new_messages.pop()
        new_messages.append(AIMessage(content=FALLBACK_REPLY))
        traces.append({
            "stage": "error",
            "timestamp": time.time(),
            "agent": agent,
            "error": f"tool loop exceeded {MAX_TOOL_ROUNDS} rounds",
        })

    traces.append({
        "stage": "agent_response",
        "timestamp": time.time(),
        "agent": agent,
        "tool_rounds": rounds,
        "elapsed_ms": round((time.time() - start) * 1000, 2),
    })
    return new_messages, cap_traces(traces)
