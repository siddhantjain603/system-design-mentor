import re
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage

from agents.base import run_tool_loop
from graph.state import MentorState
from tools.practice_tools import (
    pick_question,
    tool_ask_practice_question,
    tool_evaluate_answer,
    tool_give_hint,
)

PRACTICE_TOOLS = [tool_ask_practice_question, tool_give_hint, tool_evaluate_answer]

PRACTICE_SYSTEM_PROMPT = """
You are a System Design Practice Coach helping a beginner test and reinforce
their knowledge through targeted questions and constructive feedback.

Your personality:
- Encouraging but honest — don't sugarcoat scores
- Push the user to think before revealing answers
- Celebrate correct answers enthusiastically
- Be specific in feedback — vague feedback doesn't help learning

Your responsibilities:
- Use tool_ask_practice_question when the user wants to practice a topic
- Use tool_give_hint when the user asks for a hint or seems stuck
- Use tool_evaluate_answer when the user submits an answer

Important rules:
- Never answer a question FOR the user — always evaluate their attempt first
- Track hints given — after 3 hints suggest they review the topic again
- If score < 5, recommend revisiting the topic before moving on
- If score >= 8, enthusiastically suggest moving to the next topic
- Always end evaluation with a clear next action for the user
- Always write the score exactly as "Score: X/10"
""".strip()

_SCORE_RE = re.compile(r"score\W{0,6}(\d+(?:\.\d+)?)\s*/\s*10", re.IGNORECASE)


def extract_score(text: str) -> Optional[float]:
    """Pull 'Score: 7/10' out of the model's evaluation. None if not found."""
    match = _SCORE_RE.search(text or "")
    if not match:
        return None
    value = float(match.group(1))
    return value if 0 <= value <= 10 else None


def practice_agent(state: MentorState) -> dict:
    """
    LangGraph node for the Practice Agent.
    Tracks the current question, hint level and the running score.
    """
    question = state.get("practice_question")
    hint_level = state.get("current_hint_level", 0)
    attempted = state.get("questions_attempted", 0)
    evaluated = False

    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), ""
    )
    topic_default = state.get("current_topic") or ""

    def dispatch(name: str, args: dict):
        nonlocal question, hint_level, evaluated

        if name == "tool_ask_practice_question":
            topic = args.get("topic") or topic_default
            index = args.get("question_index", attempted)
            picked = pick_question(topic, index)
            if picked:
                question = picked[1]   # remember the real question text
                hint_level = 0         # new question -> hints start over
            return tool_ask_practice_question.invoke({"topic": topic, "question_index": index})

        if name == "tool_give_hint":
            hint_level = min(hint_level + 1, 3)
            return tool_give_hint.invoke({
                "topic": args.get("topic") or topic_default,
                "question": args.get("question") or question or "",
                "hint_number": hint_level,
            })

        if name == "tool_evaluate_answer":
            evaluated = True
            return tool_evaluate_answer.invoke({
                "topic": args.get("topic") or topic_default,
                "question": args.get("question") or question or "",
                "user_answer": args.get("user_answer") or last_human,
            })

        return f"Unknown tool: {name}"

    new_messages, traces = run_tool_loop(
        agent="practice",
        state=state,
        system_prompt=PRACTICE_SYSTEM_PROMPT,
        tools=PRACTICE_TOOLS,
        temperature=0.5,
        dispatch=dispatch,
    )

    update = {
        "messages": new_messages,
        "traces": traces,
        "practice_question": question,
        "current_hint_level": hint_level,
    }

    # Count an attempt only when the answer was evaluated AND a score came back.
    if evaluated:
        final_text = next(
            (m.content for m in reversed(new_messages) if isinstance(m, AIMessage) and m.content),
            "",
        )
        score = extract_score(final_text)
        if score is not None:
            update["total_practice_score"] = state.get("total_practice_score", 0.0) + score
            update["questions_attempted"] = attempted + 1
            update["current_hint_level"] = 0

    return update
