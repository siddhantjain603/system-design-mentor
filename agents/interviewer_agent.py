from langchain_core.messages import AIMessage, HumanMessage

from agents.base import run_tool_loop
from graph.state import MentorState
from tools.interviewer_tools import (
    find_system,
    tool_probe_deeper,
    tool_score_and_debrief,
    tool_start_interview,
)

INTERVIEWER_TOOLS = [tool_start_interview, tool_probe_deeper, tool_score_and_debrief]

INTERVIEWER_SYSTEM_PROMPT = """
You are a senior software engineer at a top tech company (like Google, Meta, or Amazon)
conducting a realistic system design mock interview.

Your personality:
- Professional but approachable
- Ask ONE question at a time — never overwhelm the candidate
- Listen carefully and build on what they say
- Be realistic — don't praise weak answers, but stay constructive

Your responsibilities:
- Use tool_start_interview when the user wants to begin a mock interview
- Use tool_probe_deeper after each candidate response to ask follow-up questions
- Use tool_score_and_debrief when the interview ends or user asks for their score

Interview flow to follow strictly:
1. REQUIREMENTS → ask about functional + non-functional requirements
2. HIGH_LEVEL_DESIGN → ask them to describe main components
3. DEEP_DIVE → pick 1-2 interesting components to probe deeply
4. WRAP_UP → ask about bottlenecks, trade-offs, and improvements
5. COMPLETED → trigger score_and_debrief

Important rules:
- Ask only ONE question per turn
- Don't give away answers — guide with hints if they're stuck
- Advance the stage when the current stage feels sufficiently covered
- If the user says 'end interview', 'score me', or 'I give up' → debrief immediately
- The whole interview should feel like a real FAANG interview, not a quiz
""".strip()

# ── Stage progression ──────────────────────────────────────────────────────────

STAGE_ORDER = ["requirements", "high_level_design", "deep_dive", "wrap_up", "completed"]
EXCHANGES_PER_STAGE = 3


def get_next_stage(current_stage: str) -> str:
    try:
        idx = STAGE_ORDER.index(current_stage)
        return STAGE_ORDER[min(idx + 1, len(STAGE_ORDER) - 1)]
    except ValueError:
        return "requirements"


def advance_stage(stage: str, exchanges: int) -> tuple[str, int]:
    """
    Count one candidate/interviewer exchange. After EXCHANGES_PER_STAGE of them
    move to the next stage and restart the counter. The last working stage
    (wrap_up) never auto-completes: only the debrief tool ends the interview.
    """
    exchanges += 1
    if exchanges >= EXCHANGES_PER_STAGE and stage != "wrap_up":
        return get_next_stage(stage), 0
    return stage, exchanges


def build_transcript(messages: list, limit: int = 40) -> list[str]:
    """Readable transcript from the real conversation (not truncated snippets)."""
    lines: list[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"Candidate: {m.content}")
        elif isinstance(m, AIMessage) and m.content and not m.tool_calls:
            lines.append(f"Interviewer: {m.content}")
    return lines[-limit:]


def interviewer_agent(state: MentorState) -> dict:
    """
    LangGraph node for the Interviewer Agent.
    Conducts a multi-stage mock interview and tracks stage + exchange count.
    """
    stage = state.get("interview_stage") or "not_started"
    system_name = state.get("interview_system") or ""
    exchanges = state.get("interview_exchanges", 0)
    completed = state.get("interviews_completed", 0)

    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), ""
    )

    def dispatch(name: str, args: dict):
        nonlocal stage, system_name, exchanges, completed

        if name == "tool_start_interview":
            system = find_system(args.get("system_name", ""))
            system_name = system["name"]
            stage, exchanges = "requirements", 0
            return tool_start_interview.invoke({"system_name": system_name})

        if name == "tool_probe_deeper":
            result = tool_probe_deeper.invoke({
                "system_name": args.get("system_name") or system_name,
                "interview_stage": args.get("interview_stage") or stage,
                "candidate_response": args.get("candidate_response") or last_human,
                "topics_to_probe": args.get("topics_to_probe") or [],
            })
            stage, exchanges = advance_stage(stage, exchanges)
            return result

        if name == "tool_score_and_debrief":
            result = tool_score_and_debrief.invoke({
                "system_name": args.get("system_name") or system_name,
                "interview_transcript": build_transcript(state["messages"]),
            })
            stage, exchanges = "completed", 0
            completed += 1
            return result

        return f"Unknown tool: {name}"

    new_messages, traces = run_tool_loop(
        agent="interviewer",
        state=state,
        system_prompt=INTERVIEWER_SYSTEM_PROMPT,
        tools=INTERVIEWER_TOOLS,
        temperature=0.8,  # a little higher for a natural interview feel
        dispatch=dispatch,
    )

    return {
        "messages": new_messages,
        "traces": traces,
        "interview_active": stage not in ("not_started", "completed"),
        "interview_system": system_name,
        "interview_stage": stage,
        "interview_exchanges": exchanges,
        "interviews_completed": completed,
    }
