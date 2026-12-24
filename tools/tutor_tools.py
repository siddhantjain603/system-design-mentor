from typing import Optional

from langchain_core.tools import tool

# ── Syllabus Definition ────────────────────────────────────────────────────────

_LEVELS = [
    ("Level 1 — Foundations", [
        "Client-Server Model & HTTP",
        "APIs — REST, GraphQL, gRPC",
        "Databases — SQL vs NoSQL",
        "DNS & How the Internet Works",
        "Proxies & Reverse Proxies",
        "Back-of-the-Envelope Estimation",
    ]),
    ("Level 2 — Scaling Basics", [
        "Caching (Redis, CDN)",
        "Load Balancing",
        "Message Queues (Kafka, RabbitMQ)",
        "Rate Limiting & Throttling",
        "Horizontal vs Vertical Scaling",
    ]),
    ("Level 3 — Distributed Systems", [
        "CAP Theorem",
        "Sharding & Partitioning",
        "Replication & Consistency",
        "Consistent Hashing",
        "Distributed Transactions & Saga Pattern",
    ]),
    ("Level 4 — Infrastructure & Reliability", [
        "SQL Schema Design & Indexing",
        "NoSQL Data Modelling",
        "Blob Storage & Object Stores (S3)",
        "Search & Inverted Indexes",
        "Reliability: Retries, Timeouts & Idempotency",
        "Monitoring, Logging & Alerting",
        "Microservices vs Monolith",
    ]),
    ("Level 5 — Real Systems", [
        "Design a URL Shortener",
        "Design a Rate Limiter",
        "Design a Notification System",
        "Design Twitter Feed",
        "Design Netflix",
        "Design WhatsApp / Chat System",
        "Design Google Drive / Dropbox",
        "Design a Search Autocomplete",
    ]),
]

# Indexes are generated, so adding or reordering a topic can't leave gaps.
SYLLABUS = [
    {"index": i, "topic": topic, "level": level}
    for i, (level, topic) in enumerate(
        (level, topic) for level, topics in _LEVELS for topic in topics
    )
]

TOTAL_TOPICS = len(SYLLABUS)


# ── Helper: resolve topic by name or index ────────────────────────────────────

def get_topic_by_name(name: str) -> Optional[dict]:
    """
    Find a syllabus entry from a name the model/user typed.
    Exact (case-insensitive) match first, then either-way substring match,
    so both "caching" and "Caching (Redis, CDN)" resolve to the same topic.
    """
    if not name:
        return None
    needle = name.strip().lower()
    for item in SYLLABUS:
        if item["topic"].lower() == needle:
            return item
    for item in SYLLABUS:
        topic = item["topic"].lower()
        if needle in topic or topic in needle:
            return item
    return None


def _clamp_index(index: int) -> int:
    return max(0, min(int(index), TOTAL_TOPICS - 1))


# ── Tool 1 : Get Syllabus ──────────────────────────────────────────────────────

@tool
def tool_get_syllabus(topics_completed: Optional[list] = None) -> dict:
    """
    Returns the full structured syllabus with completion status per topic.
    Use when the user asks what topics are available, wants an overview,
    or is just starting and needs to know where to begin.

    Args:
        topics_completed: List of topic names already finished (from state)
    """
    topics_completed = topics_completed or []
    lines = [f"📚 System Design Syllabus — {TOTAL_TOPICS} Topics\n"]
    current_level = ""
    for item in SYLLABUS:
        if item["level"] != current_level:
            current_level = item["level"]
            lines.append(f"\n🔷 {current_level}")
        done = "✅" if item["topic"] in topics_completed else "⬜"
        lines.append(f"  {done} {item['index'] + 1:>2}. {item['topic']}")

    completed = len(topics_completed)
    lines.append(f"\n📊 Progress: {completed}/{TOTAL_TOPICS} topics completed")
    lines.append("Tip: Start from Topic 1 and work your way up!")

    return {
        "display": "\n".join(lines),
        "total_topics": TOTAL_TOPICS,
        "completed_count": completed,
    }


# ── Tool 2 : Explain Concept ───────────────────────────────────────────────────

@tool
def tool_explain_concept(topic: str, current_topic_index: int) -> dict:
    """
    Returns a detailed beginner-friendly explanation prompt for a given topic.
    Also returns the topic name and index so the agent can update state.
    Use when the user wants to learn or understand a specific concept.

    Args:
        topic: The system design topic to explain (e.g. 'Caching', 'Load Balancing')
        current_topic_index: The 0-based index of this topic in the syllabus
    """
    # The topic name wins over the index: the model often guesses the index wrong.
    match = get_topic_by_name(topic)
    if match:
        topic, current_topic_index = match["topic"], match["index"]
    current_topic_index = _clamp_index(current_topic_index)

    previous_topics = [SYLLABUS[i]["topic"] for i in range(current_topic_index)]
    prev_context = (
        f"The user has already covered: {', '.join(previous_topics)}."
        if previous_topics
        else "This is the user's first topic."
    )

    prompt = f"""
You are an expert system design tutor teaching a complete beginner.
{prev_context}

Now explain the topic: **{topic}**

Your explanation must follow this exact structure:

1. 🧠 What is it? (1-2 sentences, plain English, no jargon)
2. 🌍 Real-world analogy (relate it to something from everyday life)
3. ⚙️  How it works (step-by-step, beginner friendly, use bullet points)
4. 💡 Why it matters in system design (when and why engineers use it)
5. ✅ Key takeaways (3 bullet points the user must remember)
6. 🔗 How it connects to previously learned topics (if any)

Keep your tone friendly, encouraging, and conversational.
End with: "Ready to move on? Type 'practice' to test your knowledge or 'next topic' to continue!"
""".strip()

    return {
        "prompt": prompt,
        "topic_name": topic,
        "topic_index": current_topic_index,
    }


# ── Tool 3 : Suggest Next Topic ────────────────────────────────────────────────

@tool
def tool_suggest_next_topic(current_topic_index: int, topics_completed: Optional[list] = None) -> dict:
    """
    Marks the current topic as completed and suggests the next one.
    Returns next topic info so the agent can update state correctly.
    Use when the user finishes a topic, says 'next topic', or asks what to study next.

    Args:
        current_topic_index: The 0-based index of the topic just completed
        topics_completed: List of topic names the user has already finished
    """
    topics_completed = list(topics_completed or [])
    current_topic_index = _clamp_index(current_topic_index)
    current_topic_name = SYLLABUS[current_topic_index]["topic"]

    # Count each topic once, even if the user says "next topic" twice.
    done = set(topics_completed) | {current_topic_name}
    completed_count = len(done)
    next_index = current_topic_index + 1

    if next_index >= TOTAL_TOPICS:
        return {
            "display": (
                "🎉 Congratulations! You've completed the entire syllabus!\n\n"
                "You're now ready for mock interviews. Type 'start interview' to begin! 🚀"
            ),
            "completed_topic": current_topic_name,
            "next_topic": None,
            "next_index": None,
            "syllabus_finished": True,
        }

    next_topic = SYLLABUS[next_index]
    progress_bar = "█" * completed_count + "░" * (TOTAL_TOPICS - completed_count)

    return {
        "display": (
            f"✅ Great job completing **{current_topic_name}**!\n\n"
            f"📊 Progress: [{progress_bar}] {completed_count}/{TOTAL_TOPICS} topics done\n\n"
            f"👉 Next up: **{next_topic['topic']}** ({next_topic['level']})\n\n"
            f"Type 'learn {next_topic['topic']}' to start, or 'practice' to test what you know so far!"
        ),
        "completed_topic": current_topic_name,
        "next_topic": next_topic["topic"],
        "next_index": next_index,
        "syllabus_finished": False,
    }
