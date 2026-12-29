"""The routing eval must stop on a used-up quota instead of recording 44 errors."""

from evals import run_routing_eval as ev


class RateLimitError(Exception):
    pass


def test_eval_stops_after_three_rate_limit_errors(monkeypatch, capsys):
    calls = []

    def limited(state):
        calls.append(1)
        raise RateLimitError("quota")

    monkeypatch.setattr(ev, "supervisor_node", limited)
    monkeypatch.setattr(ev, "PAUSE_SECONDS", 0)
    ev.main()
    out = capsys.readouterr().out

    assert len(calls) == ev.STOP_AFTER
    assert "Stopped" in out and "No case completed" in out


def test_tutor_prompt_asks_for_the_syllabus_to_be_shown():
    from agents.tutor_agent import TUTOR_SYSTEM_PROMPT

    assert "display" in TUTOR_SYSTEM_PROMPT
