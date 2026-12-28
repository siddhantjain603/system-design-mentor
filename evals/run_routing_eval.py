"""
Measure how often the supervisor routes a message to the right agent.

Needs a real LLM key in .env, Groq (GROQ_API_KEY) or Azure OpenAI (it makes one
small LLM call per case, ~44 calls):

    python -m evals.run_routing_eval

Prints accuracy, a per-intent breakdown and every wrong answer. The numbers
depend on the provider and model (printed at the start), so record them with
the date if you quote them.
"""

import json
import os
import time
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from graph.llm import get_model_label
from graph.state import get_initial_state
from graph.supervisor import supervisor_node

CASES = Path(__file__).with_name("routing_cases.json")
# Pause between calls, so a free-tier rate limit does not turn into errors.
PAUSE_SECONDS = float(os.getenv("EVAL_PAUSE_SECONDS", "2"))


def main() -> None:
    cases = json.loads(CASES.read_text())
    print(f"Model: {get_model_label()}  |  {len(cases)} cases\n")
    right: Counter = Counter()
    total: Counter = Counter()
    wrong = []
    errors = []

    for case in cases:
        state = get_initial_state("eval-session")
        messages = []
        if case.get("last_reply"):
            messages.append(AIMessage(content=case["last_reply"]))
            state["intent"] = case.get("previous_intent")
        messages.append(HumanMessage(content=case["message"]))
        state["messages"] = messages

        try:
            got = supervisor_node(state)["intent"]
        except Exception as error:  # provider error: report it, do not count it as a wrong route
            errors.append((case["message"], type(error).__name__))
            time.sleep(PAUSE_SECONDS)
            continue
        time.sleep(PAUSE_SECONDS)
        total[case["expected"]] += 1
        if got == case["expected"]:
            right[case["expected"]] += 1
        else:
            wrong.append((case["message"], case["expected"], got))

    n, ok = sum(total.values()), sum(right.values())
    if not n:
        print(f"No case completed ({len(errors)} errors). Check the key and the provider.")
        return
    print(f"Routing accuracy: {ok}/{n} = {ok / n:.0%}")
    if errors:
        print(f"{len(errors)} case(s) failed with a provider error and are NOT in the accuracy above.")
    print()
    for intent in total:
        print(f"  {intent:<10} {right[intent]}/{total[intent]}")
    if wrong:
        print("\nWrong routes:")
        for message, expected, got in wrong:
            print(f"  {message!r}: expected {expected}, got {got}")
    if errors:
        print("\nProvider errors:")
        for message, name in errors:
            print(f"  {message!r}: {name}")


if __name__ == "__main__":
    main()
