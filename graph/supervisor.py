"""
supervisor.py
-------------
LangGraph graph flow:

  User Message
       │
       ▼
  GUARDRAIL_NODE        ← input validation + injection detection (no LLM call)
       │
       ├─ blocked=True  ──► END   (redirect message already in state)
       │
       └─ blocked=False
              │
              ▼
          SUPERVISOR    ← detects intent with one small LLM call
              │
              ├── "learn"     ──► TUTOR AGENT
              ├── "practice"  ──► PRACTICE AGENT
              ├── "interview" ──► INTERVIEWER AGENT
              └── "unclear"   ──► FALLBACK NODE
                                       │
                                       ▼
                               OUTPUT_GUARDRAIL_NODE  ← validates AI response
                                       │
                                       ▼
                                      END

The guardrail runs BEFORE the supervisor so blocked or malicious messages never
cost an LLM call and never reach a model.
"""

import time
from langgraph.graph import StateGraph, END
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from graph.state import MentorState
from agents.tutor_agent import tutor_agent
from agents.practice_agent import practice_agent
from agents.interviewer_agent import interviewer_agent
from guardrails.guardrail_node import guardrail_node, output_guardrail_node
from graph import llm as llm_factory

SUPERVISOR_SYSTEM = """You are a routing supervisor for a System Design Mentor application.

Your ONLY job is to classify the user's intent into exactly one of these categories:
- "learn"     — user wants to learn a concept, see the syllabus, or get an explanation
- "practice"  — user wants a practice question, a hint, or to submit an answer
- "interview" — user wants to start, continue, or end a mock interview
- "unclear"   — none of the above

You are also given the previous intent and the assistant's last reply. Short
follow-ups ("next", "yes", "hint", an answer to a question) continue the
previous activity.

Respond with ONLY the single word — no punctuation, no explanation.
"""

VALID_INTENTS = {"learn", "practice", "interview", "unclear"}


def parse_intent(raw: str) -> str:
    """Models sometimes add quotes or a full stop; accept those, reject the rest."""
    cleaned = (raw or "").strip().strip("\"'`.").lower()
    return cleaned if cleaned in VALID_INTENTS else "unclear"


# ---------------------------------------------------------------------------
# SUPERVISOR NODE
# ---------------------------------------------------------------------------

def supervisor_node(state: MentorState) -> dict:
    start = time.time()
    traces: list[dict] = list(state.get("traces", []))

    # If an interview is already active, always route there (don't interrupt)
    if state.get("interview_active"):
        traces.append({
            "stage": "supervisor_decision",
            "timestamp": time.time(),
            "intent": "interview",
            "routed_to": "interview",
            "reason": "interview_lock",
            "elapsed_ms": round((time.time() - start) * 1000, 2),
        })
        return {"intent": "interview", "traces": traces[-200:]}

    last_human = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            last_human = msg.content
            break

    last_ai = ""
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            last_ai = msg.content[:300]
            break

    context = (
        f"Previous intent: {state.get('intent') or 'none'}\n"
        f"Assistant's last reply (start): {last_ai or 'none'}\n\n"
        f"User message: {last_human}"
    )
    response = llm_factory.get_llm(0.0).invoke([
        SystemMessage(content=SUPERVISOR_SYSTEM),
        HumanMessage(content=context),
    ])

    raw = str(response.content)
    intent = parse_intent(raw)

    traces.append({
        "stage": "supervisor_decision",
        "timestamp": time.time(),
        "intent": intent,
        "raw_llm_output": raw[:50],
        "routed_to": intent,
        "elapsed_ms": round((time.time() - start) * 1000, 2),
    })
    return {"intent": intent, "traces": traces[-200:]}


# ---------------------------------------------------------------------------
# FALLBACK NODE
# ---------------------------------------------------------------------------

FALLBACK_MESSAGE = (
    "I'm your **System Design Mentor**! Here's what I can help with:\n\n"
    "- 📚 **Learn** — 'Explain load balancing' or 'Show me the syllabus'\n"
    "- 🏋️ **Practice** — 'Give me a caching question' or 'I need a hint'\n"
    "- 🎯 **Interview** — 'Start a mock interview'\n\n"
    "What would you like to do?"
)


def fallback_node(state: MentorState) -> dict:
    return {"messages": [AIMessage(content=FALLBACK_MESSAGE)]}


# ---------------------------------------------------------------------------
# ROUTING
# ---------------------------------------------------------------------------

ROUTE_MAP = {
    "learn": "tutor",
    "practice": "practice",
    "interview": "interviewer",
    "unclear": "fallback",
}


def route_after_guardrail(state: MentorState) -> str:
    """Blocked -> END (redirect already in messages); otherwise supervisor."""
    return END if state.get("guardrail_blocked") else "supervisor"


def route_after_supervisor(state: MentorState) -> str:
    return ROUTE_MAP.get(state.get("intent") or "unclear", "fallback")


# ---------------------------------------------------------------------------
# BUILD THE GRAPH
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(MentorState)

    graph.add_node("guardrail", guardrail_node)                # INPUT guardrail
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("tutor", tutor_agent)
    graph.add_node("practice", practice_agent)
    graph.add_node("interviewer", interviewer_agent)
    graph.add_node("fallback", fallback_node)
    graph.add_node("output_guardrail", output_guardrail_node)  # OUTPUT guardrail

    graph.set_entry_point("guardrail")

    graph.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {"supervisor": "supervisor", END: END},
    )
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {name: name for name in ROUTE_MAP.values()},
    )

    for agent in ("tutor", "practice", "interviewer", "fallback"):
        graph.add_edge(agent, "output_guardrail")
    graph.add_edge("output_guardrail", END)

    return graph.compile()


# Singleton compiled graph (no credentials needed to build it)
app_graph = build_graph()
