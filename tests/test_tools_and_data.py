from agents.interviewer_agent import advance_stage, build_transcript
from agents.practice_agent import extract_score
from langchain_core.messages import AIMessage, HumanMessage
from tools.interviewer_tools import find_system
from tools.practice_tools import QUESTION_BANK, pick_question, resolve_topic, tool_ask_practice_question
from tools.tutor_tools import SYLLABUS, TOTAL_TOPICS, get_topic_by_name, tool_suggest_next_topic


def test_syllabus_is_consistent():
    assert TOTAL_TOPICS == len(SYLLABUS) == 31
    assert [t["index"] for t in SYLLABUS] == list(range(TOTAL_TOPICS))
    names = [t["topic"] for t in SYLLABUS]
    assert len(set(names)) == len(names)            # no duplicate topics


def test_every_syllabus_topic_has_practice_questions():
    for item in SYLLABUS:
        assert len(QUESTION_BANK.get(item["topic"], [])) >= 3, item["topic"]
    assert set(QUESTION_BANK) == {t["topic"] for t in SYLLABUS}


def test_topic_lookup_is_forgiving():
    assert get_topic_by_name("caching")["topic"] == "Caching (Redis, CDN)"
    assert get_topic_by_name("Caching (Redis, CDN)")["topic"] == "Caching (Redis, CDN)"
    assert get_topic_by_name("nonsense topic") is None
    assert resolve_topic("saga") == "Distributed Transactions & Saga Pattern"


def test_pick_question_wraps_index():
    _, q0 = pick_question("Load Balancing", 0)
    _, q3 = pick_question("Load Balancing", 3)
    assert q0 == q3
    assert pick_question("unknown", 0) is None


def test_unknown_topic_message_lists_topics():
    out = tool_ask_practice_question.invoke({"topic": "knitting"})
    assert "No questions found" in out and "Load Balancing" in out


def test_suggest_next_topic_counts_each_topic_once():
    first = tool_suggest_next_topic.invoke({"current_topic_index": 0, "topics_completed": []})
    again = tool_suggest_next_topic.invoke(
        {"current_topic_index": 0, "topics_completed": [first["completed_topic"]]}
    )
    assert "1/31" in first["display"] and "1/31" in again["display"]
    assert first["next_index"] == 1


def test_suggest_next_topic_at_end_of_syllabus():
    out = tool_suggest_next_topic.invoke({"current_topic_index": TOTAL_TOPICS - 1, "topics_completed": []})
    assert out["syllabus_finished"] is True and out["next_topic"] is None


def test_extract_score():
    assert extract_score("📊 **Score: 7/10**") == 7
    assert extract_score("Score: 8.5 / 10") == 8.5
    assert extract_score("Score: 14/10") is None
    assert extract_score("no score here") is None


def test_find_system_matches_loosely_and_defaults():
    assert find_system("twitter")["name"] == "Design Twitter Feed"
    assert find_system("Design Netflix")["name"] == "Design Netflix"
    assert find_system("")["name"] == "Design a URL Shortener"
    assert find_system("something else")["name"] == "Design a URL Shortener"


def test_advance_stage_every_three_exchanges():
    stage, n = "requirements", 0
    seen = []
    for _ in range(9):
        stage, n = advance_stage(stage, n)
        seen.append(stage)
    assert seen[2] == "high_level_design" and seen[5] == "deep_dive" and seen[8] == "wrap_up"


def test_wrap_up_never_auto_completes():
    stage, n = "wrap_up", 0
    for _ in range(10):
        stage, n = advance_stage(stage, n)
    assert stage == "wrap_up"


def test_build_transcript_skips_tool_calls():
    msgs = [
        HumanMessage(content="start"),
        AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
        AIMessage(content="Welcome"),
        HumanMessage(content="I would use Redis"),
    ]
    assert build_transcript(msgs) == [
        "Candidate: start", "Interviewer: Welcome", "Candidate: I would use Redis",
    ]


def test_routing_eval_dataset_is_well_formed():
    import json
    from pathlib import Path

    cases = json.loads((Path(__file__).parent.parent / "evals" / "routing_cases.json").read_text())
    assert len(cases) >= 40
    assert {c["expected"] for c in cases} == {"learn", "practice", "interview", "unclear"}
    assert len({c["message"] for c in cases}) == len(cases)      # no duplicates
