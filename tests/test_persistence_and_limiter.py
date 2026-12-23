import pytest
from fastapi import HTTPException

from graph.state import get_initial_state
from guardrails.rate_limiter import RateLimiter
from persistence import session_store as store


def test_save_and_load_roundtrip(sessions_dir):
    state = get_initial_state("session-1234")
    state["topics_completed"] = ["CAP Theorem"]
    state["total_practice_score"] = 15.0
    store.save_session("session-1234", state)
    loaded = store.load_session("session-1234")
    assert loaded["topics_completed"] == ["CAP Theorem"]
    assert loaded["total_practice_score"] == 15.0


def test_path_traversal_is_refused(sessions_dir):
    state = get_initial_state("x")
    store.save_session("../../escape", state)          # logged, not written
    assert list(sessions_dir.parent.glob("escape*")) == []
    assert store.load_session("../../escape") is None
    assert not store.is_valid_session_id("a/b/c/d/e/f")


def test_corrupt_file_is_ignored(sessions_dir):
    (sessions_dir / "broken-session.json").write_text("{not json")
    assert store.load_session("broken-session") is None
    assert store.list_saved_sessions() == []


def test_rate_limiter_blocks_then_recovers(monkeypatch):
    import guardrails.rate_limiter as rl
    now = [1000.0]
    monkeypatch.setattr(rl.time, "time", lambda: now[0])
    limiter = RateLimiter(session_limit=2, ip_limit=10, window_seconds=60)
    limiter.check("s", "ip")
    limiter.check("s", "ip")
    with pytest.raises(HTTPException) as exc:
        limiter.check("s", "ip")
    assert exc.value.status_code == 429
    now[0] += 61
    limiter.check("s", "ip")


def test_rate_limiter_gc_drops_idle_ids(monkeypatch):
    import guardrails.rate_limiter as rl
    now = [0.0]
    monkeypatch.setattr(rl.time, "time", lambda: now[0])
    limiter = RateLimiter(session_limit=5, ip_limit=5000, window_seconds=60)
    for i in range(1200):
        limiter.check(f"s{i}", "ip")
    now[0] = 500
    limiter.check("fresh", "ip")
    assert len(limiter._session_windows) < 10
