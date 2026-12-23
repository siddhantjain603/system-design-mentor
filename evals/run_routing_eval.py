"""
Measure how often the supervisor routes a message to the right agent.

Needs real Azure OpenAI credentials in .env (it makes one small LLM call per
case, ~44 calls):

    python -m evals.run_routing_eval

Prints accuracy, a per-intent breakdown and every wrong answer. The numbers
depend on your deployment (model, version), so record them with the date
and deployment name if you quote them.
"""

import json
from collections import Counter
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from graph.state import get_initial_state
from graph.supervisor import supervisor_node

CASES = Path(__file__).with_name("routing_cases.json")


def main() -> None:
    cases = json.loads(CASES.read_text())
    right: Counter = Counter()
    total: Counter = Counter()
    wrong = []

    for case in cases:
        state = get_initial_state("eval-session")
        messages = []
        if case.get("last_reply"):
            messages.append(AIMessage(content=case["last_reply"]))
            state["intent"] = case.get("previous_intent")
        messages.append(HumanMessage(content=case["message"]))
        state["messages"] = messages

        got = supervisor_node(state)["intent"]
        total[case["expected"]] += 1
        if got == case["expected"]:
            right[case["expected"]] += 1
        else:
            wrong.append((case["message"], case["expected"], got))

    n, ok = sum(total.values()), sum(right.values())
    print(f"Routing accuracy: {ok}/{n} = {ok / n:.0%}\n")
    for intent in total:
        print(f"  {intent:<10} {right[intent]}/{total[intent]}")
    if wrong:
        print("\nWrong routes:")
        for message, expected, got in wrong:
            print(f"  {message!r}: expected {expected}, got {got}")


if __name__ == "__main__":
    main()
