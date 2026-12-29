import logging
import os
import time
import uuid
from pathlib import Path as FilePath
from typing import Annotated, Optional

from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field

from graph.state import MentorState, get_initial_state
from graph.supervisor import app_graph
from guardrails.rate_limiter import RateLimiter
from persistence.session_store import (
    SESSION_ID_PATTERN,
    SESSIONS_DIR,
    delete_session,
    list_saved_sessions,
    load_session,
    save_session,
)
from tools.tutor_tools import SYLLABUS, TOTAL_TOPICS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="System Design Mentor", version="3.0.0")

# The bundled frontend is served by this app (same origin), so CORS is only
# needed if you host the UI elsewhere: set CORS_ORIGINS="https://my-ui.example".
_cors_origins = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Set TRUST_PROXY_HEADERS=true only behind a reverse proxy you control, so the
# rate limiter sees the real client IP instead of the proxy's.
TRUST_PROXY_HEADERS = os.getenv("TRUST_PROXY_HEADERS", "false").lower() == "true"

# ---------------------------------------------------------------------------
# In-memory stores
# ---------------------------------------------------------------------------

sessions: dict[str, MentorState] = {}
limiter = RateLimiter()


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

SessionId = Annotated[str, Path(pattern=SESSION_ID_PATTERN)]


class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, pattern=SESSION_ID_PATTERN)
    message: str = Field(min_length=1, max_length=4000)


class ResetRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_ID_PATTERN)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

MAX_SESSIONS_IN_MEMORY = int(os.getenv("MAX_SESSIONS_IN_MEMORY", "500"))


def _remember(session_id: str, state: MentorState) -> MentorState:
    """Keep a session in memory, evicting the oldest if over the cap.
    Evicted sessions are not lost: progress and messages are on disk."""
    sessions.pop(session_id, None)          # re-insert = most recently used
    sessions[session_id] = state
    while len(sessions) > MAX_SESSIONS_IN_MEMORY:
        sessions.pop(next(iter(sessions)))
    return state


def _get_or_create_session(session_id: str) -> MentorState:
    """
    Return session from memory, or restore from disk, or create fresh.
    Priority: in-memory > saved JSON > new session
    """
    if session_id in sessions:
        return _remember(session_id, sessions[session_id])

    # Try to restore from disk
    restored = load_session(session_id)
    if restored:
        logger.info(f"Restored session {session_id[:8]} from disk")
        return _remember(session_id, restored)

    # Brand new session
    return _remember(session_id, get_initial_state(session_id))


def _client_ip(request: Request) -> str:
    if TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _build_progress(state: MentorState) -> dict:
    """Build the progress dict sent to the frontend on every response."""
    completed_list = state.get("topics_completed", [])
    questions = state.get("questions_attempted", 0)
    total_score = state.get("total_practice_score", 0.0)
    avg_score = round(total_score / questions, 1) if questions > 0 else None
    return {
        "topics_completed": len(completed_list),        # int — for ring %
        "topics_completed_list": completed_list,         # list — for green ticks
        "total_topics": TOTAL_TOPICS,                    # drives X/28 display
        "current_topic": state.get("current_topic", ""),
        "syllabus_position": state.get("syllabus_position", 0),
        "total_practice_score": total_score,
        "average_practice_score": avg_score,
        "questions_attempted": questions,
        "interviews_completed": state.get("interviews_completed", 0),
        "interview_active": state.get("interview_active", False),
    }


def _build_guardrail_summary(state: MentorState) -> dict:
    events = state.get("guardrail_events", [])
    last_input  = next((e for e in reversed(events) if e["stage"] == "input_guardrail"), None)
    last_output = next((e for e in reversed(events) if e["stage"] == "output_guardrail"), None)
    return {
        "blocked": state.get("guardrail_blocked", False),
        "violation_type": state.get("guardrail_violation"),
        "input_check": {
            "passed": not last_input["blocked"],
            "elapsed_ms": last_input["elapsed_ms"],
            "violation_detail": last_input.get("violation_detail"),
        } if last_input else None,
        "output_check": {
            "passed": not last_output["blocked"],
            "elapsed_ms": last_output["elapsed_ms"],
            "violation_detail": last_output.get("violation_detail"),
        } if last_output else None,
    }


def _build_trace_summary(state: MentorState) -> dict:
    traces     = state.get("traces", [])
    supervisor = next((t for t in reversed(traces) if t["stage"] == "supervisor_decision"), None)
    tools      = [t for t in traces if t["stage"] == "tool_call"]
    errors     = [t for t in traces if t["stage"] == "error"]
    return {
        "intent":             supervisor["intent"] if supervisor else None,
        "routed_to":          supervisor.get("routed_to") if supervisor else None,
        "tool_calls":         [{"tool": t["tool_name"], "elapsed_ms": t.get("elapsed_ms")} for t in tools[-5:]],
        "errors":             errors[-3:],
        "total_trace_events": len(traces),
    }


# ---------------------------------------------------------------------------
# ENDPOINTS
# ---------------------------------------------------------------------------

@app.post("/chat")
async def chat(request: Request, body: ChatRequest):
    # ── Rate limiting ─────────────────────────────────────────────────────
    session_id = body.session_id or str(uuid.uuid4())
    client_ip  = _client_ip(request)
    limiter.check(session_id=session_id, ip=client_ip)

    # ── Session: load from memory or disk ─────────────────────────────────
    state = _get_or_create_session(session_id)

    # Build the input for this turn without touching the stored state, so a
    # failed turn leaves the conversation exactly as it was.
    turn_input = {**state, "messages": state["messages"] + [HumanMessage(content=body.message)]}

    # ── Run LangGraph (sync, so run it in a worker thread, not the event loop)
    start = time.time()
    try:
        result = await run_in_threadpool(app_graph.invoke, turn_input)
        _remember(session_id, result)
        save_session(session_id, result)   # persist progress after every turn

    except Exception as e:
        error_str = str(e)
        if "content_filter" in error_str or "ResponsibleAIPolicyViolation" in error_str:
            redirect = (
                "That message was flagged by our safety filter. I'm here to help you "
                "learn and practice **system design** — try asking me to explain a concept, "
                "give you a practice question, or start a mock interview! 🏗️"
            )
            return {
                "session_id": session_id,
                "reply": redirect,
                "elapsed_ms": round((time.time() - start) * 1000, 2),
                "guardrail_summary": {
                    "blocked": True,
                    "violation_type": "azure_content_filter",
                    "input_check": {"passed": False, "elapsed_ms": 0, "violation_detail": "azure_content_filter:jailbreak"},
                    "output_check": None,
                },
                "trace_summary": {"intent": None, "routed_to": None, "tool_calls": [], "errors": [], "total_trace_events": 0},
                "rate_limit": limiter.get_stats(session_id=session_id, ip=client_ip),
                "progress": _build_progress(state),
            }
        # The model provider (Groq free tier, Azure quota) is rate limiting us.
        if getattr(e, "status_code", None) == 429 or type(e).__name__ == "RateLimitError":
            logger.warning("model provider rate limit for session %s", session_id[:8])
            raise HTTPException(
                status_code=429,
                detail={
                    "error": "model_rate_limited",
                    "message": "The AI model is busy or over its free quota. Please wait a minute and try again.",
                },
            )
        # Log the details; never send raw exception text (it can contain
        # endpoints or deployment names) to the client.
        logger.exception("chat failed for session %s", session_id[:8])
        raise HTTPException(
            status_code=500,
            detail={"error": "internal_error", "session_id": session_id},
        )

    elapsed = round((time.time() - start) * 1000, 2)

    ai_messages     = [m for m in result["messages"] if isinstance(m, AIMessage) and m.content]
    assistant_reply = ai_messages[-1].content if ai_messages else ""
    rate_stats      = limiter.get_stats(session_id=session_id, ip=client_ip)

    return {
        "session_id":       session_id,
        "reply":            assistant_reply,
        "elapsed_ms":       elapsed,
        "current_agent":    result.get("intent"),
        "intent":           result.get("intent"),
        "guardrail_summary": _build_guardrail_summary(result),
        "trace_summary":    _build_trace_summary(result),
        "rate_limit": {
            "session_requests_used": rate_stats["session_requests_in_window"],
            "session_limit":         rate_stats["session_limit"],
            "window_seconds":        rate_stats["window_seconds"],
        },
        "progress": _build_progress(result),
    }


@app.get("/guardrails/{session_id}")
async def get_guardrail_events(session_id: SessionId):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    state        = sessions[session_id]
    events       = state.get("guardrail_events", [])
    blocked_count = sum(1 for e in events if e.get("blocked"))
    return {
        "session_id":    session_id,
        "total_checks":  len(events),
        "blocked_count": blocked_count,
        "pass_count":    len(events) - blocked_count,
        "events":        events,
    }


@app.get("/traces/{session_id}")
async def get_traces(session_id: SessionId, limit: int = 60):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    state  = sessions[session_id]
    traces = state.get("traces", [])

    events = []
    for t in traces[-limit:]:
        stage = t.get("stage", "unknown")
        event_type = {
            "supervisor_decision": "supervisor_decision",
            "tool_call":           "tool_call",
            "tool_result":         "tool_result",
            "agent_response":      "agent_response",
            "error":               "error",
        }.get(stage, "llm_call")

        events.append({
            "event_type": event_type,
            "timestamp":  t.get("timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ")),
            "data":       {k: v for k, v in t.items() if k not in ("stage", "timestamp")},
        })

    return {"session_id": session_id, "events": events}


@app.get("/traces/{session_id}/summary")
async def get_trace_summary(session_id: SessionId):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    return _build_trace_summary(sessions[session_id])


@app.get("/progress/{session_id}")
async def get_progress(session_id: SessionId):
    """
    Returns progress for a session — works even if the server was just restarted,
    by loading from disk if not in memory.
    """
    state = _get_or_create_session(session_id)
    return _build_progress(state)


@app.get("/history/{session_id}")
async def get_history(session_id: SessionId):
    """
    Chat history. Progress and the last 100 messages are saved to disk, so
    both survive a server restart.
    """
    if session_id not in sessions and load_session(session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    messages = _get_or_create_session(session_id).get("messages", [])
    return {
        "session_id": session_id,
        "history": [
            {"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content}
            for m in messages
            # skip tool plumbing: tool results and the AI turns that only call tools
            if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and m.content and not m.tool_calls)
        ],
    }


@app.get("/syllabus")
async def get_syllabus():
    """The syllabus the tutor teaches; the UI renders its sidebar from this."""
    return {"total_topics": TOTAL_TOPICS, "topics": SYLLABUS}


@app.get("/sessions")
async def list_sessions():
    """Lists both in-memory sessions and saved-but-not-yet-loaded sessions."""
    in_memory = {
        sid: {
            "session_id":        sid,
            "in_memory":         True,
            "messages_count":    len(s.get("messages", [])),
            "topics_completed":  len(s.get("topics_completed", [])),
            "guardrail_blocks":  sum(1 for e in s.get("guardrail_events", []) if e.get("blocked")),
            "interview_active":  s.get("interview_active", False),
        }
        for sid, s in sessions.items()
    }

    # Merge with saved sessions not currently in memory
    saved = {
        s["session_id"]: {**s, "in_memory": False}
        for s in list_saved_sessions()
        if s["session_id"] not in in_memory
    }

    all_sessions = list({**saved, **in_memory}.values())

    return {
        "active_sessions": len(sessions),
        "saved_sessions":  len(saved),
        "sessions":        all_sessions,
    }


@app.post("/reset")
async def reset_session(body: ResetRequest, request: Request):
    session_id = body.session_id
    sessions[session_id] = get_initial_state(session_id)
    limiter.reset(session_id)
    delete_session(session_id)   # ✅ also wipe the saved JSON
    return {"status": "reset", "session_id": session_id}


@app.get("/health")
async def health():
    return {
        "status":          "ok",
        "version":         "3.0.0",
        "active_sessions": len(sessions),
        "persistence": {
            "enabled":      True,
            "backend":      "json",
            "sessions_dir": str(SESSIONS_DIR.resolve()),
        },
        "guardrails": {
            "input_validation":        True,
            "output_validation":       True,
            "prompt_injection_detection": True,
        },
        "rate_limiter": {
            "session_limit":  limiter.session_limit,
            "ip_limit":       limiter.ip_limit,
            "window_seconds": limiter.window,
        },
    }


# ── Static frontend ────────────────────────────────────────────────────────────
FRONTEND_DIR = FilePath(__file__).resolve().parent.parent / "frontend"

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    async def serve_frontend():
        return FileResponse(FRONTEND_DIR / "index.html")
