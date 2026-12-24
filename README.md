# System Design Mentor

A multi-agent chat app that teaches system design: a 31-topic syllabus, practice questions with scored feedback, and multi-stage mock interviews.
Built with **LangGraph**, **Azure OpenAI**, and **FastAPI**.

[![CI](https://github.com/siddhantjain603/system-design-mentor/actions/workflows/ci.yml/badge.svg)](https://github.com/siddhantjain603/system-design-mentor/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue)

## How it works

```
User message
     │
     ▼
INPUT GUARDRAIL        regex: prompt injection, harmful intent, off-topic (no LLM call)
     │
     ├─ blocked ──► redirect message ──► END
     │
     ▼
SUPERVISOR             one small LLM call: learn / practice / interview / unclear
     │                 (skipped while a mock interview is active)
     ├── learn      ──► TUTOR        explain topics, track syllabus progress
     ├── practice   ──► PRACTICE     ask question, hint (1-3), evaluate + score
     ├── interview  ──► INTERVIEWER  requirements → design → deep dive → wrap-up → debrief
     └── unclear    ──► FALLBACK     static help message
                           │
                           ▼
                    OUTPUT GUARDRAIL   removes replies that leak prompts or PII
                           │
                           ▼
                          END
```

Design choices worth knowing:

- **Guardrail before supervisor.** Blocked messages never cost an LLM call and never reach a model.
- **Shared tool loop** (`agents/base.py`): each agent returns only the messages it created, caps tool rounds at 5, catches tool errors and traces every tool call.
- **Bounded context.** Agents see the last 30 messages (`MAX_HISTORY_MESSAGES`), trimmed to start on a user turn so tool calls stay paired with their results.
- **Progress and the last 100 messages are persisted** (JSON per session), so a restart loses nothing. At most 500 sessions (`MAX_SESSIONS_IN_MEMORY`) stay in memory; older ones are reloaded from disk when needed.
- **Scores come from the model's reply** (`Score: X/10` is parsed); an attempt counts only when an evaluation actually returned a score.

## Quick start

```bash
git clone https://github.com/siddhantjain603/system-design-mentor.git
cd system-design-mentor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # then fill in your Azure OpenAI values
uvicorn api.main:app --reload
```

Open http://localhost:8000.

With Docker:

```bash
docker build -t system-design-mentor .
docker run -p 8000:8000 --env-file .env -v "$PWD/sessions:/app/sessions" system-design-mentor
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_CHAT_DEPLOYMENT` | — | Azure OpenAI (required) |
| `SESSIONS_DIR` | `sessions` | Where progress files are saved |
| `CORS_ORIGINS` | `http://localhost:8000` | Only needed if the UI is hosted elsewhere |
| `TRUST_PROXY_HEADERS` | `false` | Use `X-Forwarded-For` for rate limiting (only behind your own proxy) |
| `RATE_LIMIT_SESSION` / `RATE_LIMIT_IP` / `RATE_LIMIT_WINDOW` | `20` / `60` / `60` | Requests per window |
| `MAX_HISTORY_MESSAGES` | `30` | Recent messages sent to the model |
| `MAX_SESSIONS_IN_MEMORY` | `500` | Sessions kept in memory before the oldest is evicted |

Never commit `.env`.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/chat` | `{session_id?, message}` → reply, progress, guardrail + trace summaries |
| GET | `/syllabus` | The 31 topics (the UI sidebar is built from this, so names always match the tutor) |
| GET | `/progress/{id}` | Progress (restored from disk after a restart) |
| GET | `/history/{id}` | Chat history (tool messages hidden) |
| GET | `/guardrails/{id}` | Guardrail events |
| GET | `/traces/{id}`, `/traces/{id}/summary` | Supervisor and tool-call traces |
| GET | `/sessions` | In-memory and saved sessions |
| POST | `/reset` | Clear a session |
| GET | `/health` | Status and limits |

Session ids must match `[A-Za-z0-9_-]{8,64}` (they become file names); the server generates one if you omit it. Messages are limited to 4000 characters. Errors return `{"error": "internal_error"}` and are logged server-side.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

The 71 tests use a scripted fake LLM, so they need no Azure key or network. They cover the guardrails (including false-positive cases such as "Design a hotel booking system"), every tool, the tutor/practice/interview flows through the real graph, the API (validation, errors, restart, rate limit), persistence and the rate limiter. CI runs the same two commands.

**Routing eval (needs Azure key):** `python -m evals.run_routing_eval` sends 44 labelled messages (including short follow-ups like "yes") through the real supervisor and prints accuracy per intent and every wrong route. Results depend on your deployment, so no figure is quoted here.

`research/` holds the original manual scripts (Azure connection check, guardrail and rate-limit demos); they are not part of the test suite.

## Project structure

```
api/main.py            FastAPI app and endpoints
graph/supervisor.py    LangGraph wiring + intent routing
graph/state.py         MentorState
graph/llm.py           Azure client factory + history window
agents/                tutor, practice, interviewer + base.py (shared tool loop)
tools/                 syllabus, 93-question bank (3 per topic), interview systems
guardrails/            input/output guardrails, rate limiter
persistence/           JSON session store
frontend/index.html    single-file UI (responsive: tabs on mobile; safe markdown rendering)
tests/                 pytest suite (fake LLM)
evals/                 supervisor routing eval (labelled cases + runner)
```

## Known limitations

- Guardrails are regex rules: fast and predictable, but they can miss paraphrased injections. Azure's content filter is a second layer.
- Sessions are single-process, in-memory plus JSON files, and the session id acts as the only credential. Fine for a demo; a shared deployment needs real auth and a database.
- Scoring is the model's own judgment and has not been calibrated against human graders.
- No streaming: a reply appears when the full agent turn finishes.
- Routing accuracy and score calibration have an eval script / are unmeasured; neither has been run against a real deployment yet.
- The Azure key is used directly; managed identity would be the production choice.

## License

Apache 2.0
