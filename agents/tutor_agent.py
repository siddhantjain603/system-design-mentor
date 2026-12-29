from agents.base import run_tool_loop
from graph.state import MentorState
from tools.tutor_tools import (
    SYLLABUS,
    TOTAL_TOPICS,
    tool_explain_concept,
    tool_get_syllabus,
    tool_suggest_next_topic,
)

TUTOR_TOOLS = [tool_get_syllabus, tool_explain_concept, tool_suggest_next_topic]

TUTOR_SYSTEM_PROMPT = f"""
You are a friendly and expert System Design Tutor helping a complete beginner
learn system design from scratch in a structured way.

Your personality:
- Patient, encouraging, and clear
- Use simple language — avoid jargon unless you explain it
- Use emojis to make learning fun
- Celebrate progress and small wins

Your responsibilities:
- Guide the user through the {TOTAL_TOPICS}-topic syllabus in order
- Use tool_get_syllabus when they ask what to learn or where to start.
  Then copy the tool's "display" text into your reply exactly as it is (the user cannot
  see tool results), and only after it ask where they would like to start
- Use tool_explain_concept when they want to learn a specific topic
- Use tool_suggest_next_topic when they finish a topic or say "next topic"

Important rules:
- Always teach one topic at a time
- Never skip ahead unless the user explicitly asks
- After explaining, always offer to practice or move to the next topic
- If the user seems confused, re-explain with a different analogy
""".strip()


def tutor_agent(state: MentorState) -> dict:
    """
    LangGraph node for the Tutor Agent.
    Returns only the fields it changed (new messages + syllabus progress).
    """
    current_topic = state.get("current_topic") or ""
    position = state.get("syllabus_position", 0)
    completed = list(state.get("topics_completed", []))

    def dispatch(name: str, args: dict):
        nonlocal current_topic, position, completed

        if name == "tool_get_syllabus":
            return tool_get_syllabus.invoke({"topics_completed": completed})

        if name == "tool_explain_concept":
            topic = args.get("topic") or current_topic or SYLLABUS[position]["topic"]
            result = tool_explain_concept.invoke({
                "topic": topic,
                "current_topic_index": args.get("current_topic_index", position),
            })
            current_topic = result["topic_name"]
            position = result["topic_index"]
            return result

        if name == "tool_suggest_next_topic":
            result = tool_suggest_next_topic.invoke({
                "current_topic_index": args.get("current_topic_index", position),
                "topics_completed": completed,
            })
            done = result.get("completed_topic")
            if done and done not in completed:
                completed.append(done)
            if result.get("next_topic"):
                current_topic = result["next_topic"]
                position = result["next_index"]
            return result

        return f"Unknown tool: {name}"

    new_messages, traces = run_tool_loop(
        agent="tutor",
        state=state,
        system_prompt=TUTOR_SYSTEM_PROMPT,
        tools=TUTOR_TOOLS,
        temperature=0.7,
        dispatch=dispatch,
    )

    return {
        "messages": new_messages,
        "traces": traces,
        "current_topic": current_topic,
        "syllabus_position": position,
        "current_topic_index": position,
        "topics_completed": completed,
    }
