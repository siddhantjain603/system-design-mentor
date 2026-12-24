from typing import Optional

from langchain_core.tools import tool

from tools.tutor_tools import SYLLABUS, get_topic_by_name

# ── Question Bank ──────────────────────────────────────────────────────────────
# Keys must match SYLLABUS topic names exactly (a test enforces this, and that
# every syllabus topic has at least 3 questions).

QUESTION_BANK = {
    # Level 1 — Foundations
    "Client-Server Model & HTTP": [
        "What happens step by step when you type google.com in your browser?",
        "What is the difference between HTTP and HTTPS?",
        "Explain the difference between a GET and a POST request.",
    ],
    "APIs — REST, GraphQL, gRPC": [
        "What makes an API RESTful? Name at least 3 constraints.",
        "When would you choose GraphQL over REST?",
        "What is gRPC and what problem does it solve compared to REST?",
    ],
    "Databases — SQL vs NoSQL": [
        "When would you choose a NoSQL database over a relational database?",
        "What is ACID compliance and why does it matter?",
        "Explain the difference between vertical and horizontal scaling for databases.",
    ],
    "DNS & How the Internet Works": [
        "Walk through how a domain name like example.com is resolved to an IP address.",
        "What is a DNS TTL and how does it affect a failover or migration?",
        "How can DNS be used for load balancing, and what are its limits?",
    ],
    "Proxies & Reverse Proxies": [
        "What is the difference between a forward proxy and a reverse proxy?",
        "Name three things a reverse proxy like Nginx can do for a backend service.",
        "How does a reverse proxy differ from a load balancer, and can one tool be both?",
    ],
    "Back-of-the-Envelope Estimation": [
        "A service has 10 million daily active users, each making 20 requests a day. What is the average and peak QPS?",
        "How much storage do you need for 5 years if 1 million new users each upload a 2 MB photo per month?",
        "Why do interviewers ask for estimates, and which numbers (latencies, sizes) should every engineer know?",
    ],
    # Level 2 — Scaling Basics
    "Caching (Redis, CDN)": [
        "What is a cache eviction policy? Name two common ones and explain them.",
        "What is a CDN and how does it reduce latency?",
        "Explain cache invalidation. Why is it considered a hard problem?",
    ],
    "Load Balancing": [
        "What is the difference between Layer 4 and Layer 7 load balancing?",
        "Explain the round-robin load balancing algorithm.",
        "What is a sticky session and when would you use it?",
    ],
    "Message Queues (Kafka, RabbitMQ)": [
        "What problem do message queues solve in distributed systems?",
        "What is the difference between a queue and a topic in messaging systems?",
        "Explain at-least-once vs exactly-once delivery semantics.",
    ],
    "Rate Limiting & Throttling": [
        "Explain the token bucket algorithm and what it allows that a fixed window does not.",
        "What is the difference between rate limiting and throttling?",
        "How would you rate limit per user across many API servers?",
    ],
    "Horizontal vs Vertical Scaling": [
        "Compare horizontal and vertical scaling. When is each the better choice?",
        "Why do stateless services scale horizontally more easily?",
        "What problems appear when you scale a database horizontally?",
    ],
    # Level 3 — Distributed Systems
    "CAP Theorem": [
        "State the CAP theorem in your own words.",
        "Give an example of a CP system and an AP system.",
        "Why can't a distributed system be both consistent and available during a partition?",
    ],
    "Sharding & Partitioning": [
        "What is database sharding and why is it used?",
        "What is a hotspot problem in sharding and how do you avoid it?",
        "Compare range-based sharding vs hash-based sharding.",
    ],
    "Replication & Consistency": [
        "What is the difference between synchronous and asynchronous replication?",
        "Explain eventual consistency with a real-world example.",
        "What is a leader-follower replication model?",
    ],
    "Consistent Hashing": [
        "What problem does consistent hashing solve compared to hash(key) % N?",
        "What are virtual nodes and why are they used?",
        "What happens to the keys when a node is added to or removed from the ring?",
    ],
    "Distributed Transactions & Saga Pattern": [
        "Why is two-phase commit hard to use across microservices?",
        "Explain the Saga pattern with an order-payment-shipping example.",
        "What is the difference between choreography and orchestration in a saga?",
    ],
    # Level 4 — Infrastructure & Reliability
    "SQL Schema Design & Indexing": [
        "How does a B-tree index speed up a query, and what does it cost on writes?",
        "What is a composite index and why does column order matter?",
        "When would you denormalize a SQL schema?",
    ],
    "NoSQL Data Modelling": [
        "How is data modelling in a document or wide-column store different from SQL?",
        "How do you choose a partition key in a NoSQL database?",
        "How would you model a one-to-many relationship in a document database?",
    ],
    "Blob Storage & Object Stores (S3)": [
        "When would you store files in an object store instead of a database?",
        "What is a pre-signed URL and why is it useful for uploads?",
        "How do object stores achieve high durability?",
    ],
    "Search & Inverted Indexes": [
        "What is an inverted index and why is it faster than scanning documents for a word?",
        "How does a search engine like Elasticsearch scale: what are shards and replicas?",
        "Why not use a plain SQL LIKE '%word%' query for full-text search at scale?",
    ],
    "Reliability: Retries, Timeouts & Idempotency": [
        "Why must every network call have a timeout, and how do you choose the value?",
        "What is exponential backoff with jitter and what problem does it prevent?",
        "What does it mean for a payment API to be idempotent, and how would you implement it?",
    ],
    "Monitoring, Logging & Alerting": [
        "What is the difference between metrics, logs and traces?",
        "Which signals would you alert on for a web service, and why p99 latency rather than the average?",
        "How do you debug one slow request across ten microservices?",
    ],
    "Microservices vs Monolith": [
        "What are the main advantages and costs of microservices compared to a monolith?",
        "When would you advise a startup to stay with a monolith?",
        "How do microservices communicate, and what are the trade-offs of each approach?",
    ],
    # Level 5 — Real Systems
    "Design a URL Shortener": [
        "What are the core components you need to design a URL shortener like bit.ly?",
        "How would you generate a unique short code for each URL?",
        "How would you handle 100 million URL redirects per day?",
    ],
    "Design a Rate Limiter": [
        "Which algorithm would you use for an API rate limiter and why?",
        "Where would you place the rate limiter: client, API gateway, or service?",
        "How do you keep counters consistent across multiple rate limiter nodes?",
    ],
    "Design a Notification System": [
        "What components do you need to send push, SMS and email notifications at scale?",
        "How do you avoid sending the same notification twice?",
        "How would you let users set notification preferences and do-not-disturb hours?",
    ],
    "Design Twitter Feed": [
        "What is a fanout problem in a social media feed and how do you solve it?",
        "How would you store and serve tweets for 500 million users?",
        "How do you handle feed ranking — should it be push or pull based?",
    ],
    "Design Netflix": [
        "How would you design a video streaming service that handles 4K content?",
        "What role does a CDN play in a service like Netflix?",
        "How would you design the recommendation engine at a high level?",
    ],
    "Design WhatsApp / Chat System": [
        "Which protocol would you use for real-time chat and why?",
        "How do you deliver a message to a user who is offline?",
        "How would you design group chats with thousands of members?",
    ],
    "Design Google Drive / Dropbox": [
        "How would you design file upload and sync for large files?",
        "How does chunking help with syncing and deduplication?",
        "How do you handle two users editing the same file at the same time?",
    ],
    "Design a Search Autocomplete": [
        "Which data structure would you use to serve autocomplete suggestions?",
        "How do you keep suggestions fresh without rebuilding everything each time?",
        "How would you keep autocomplete latency under 100 ms at scale?",
    ],
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def resolve_topic(name: str) -> Optional[str]:
    """Map a free-text topic ("caching") to a question bank key, or None."""
    match = get_topic_by_name(name)
    if match and match["topic"] in QUESTION_BANK:
        return match["topic"]
    return None


def pick_question(topic: str, question_index: int = 0) -> Optional[tuple[str, str]]:
    """Return (resolved_topic, question) or None if the topic is unknown."""
    resolved = resolve_topic(topic)
    if not resolved:
        return None
    questions = QUESTION_BANK[resolved]
    return resolved, questions[int(question_index) % len(questions)]


# ── Tool 1 : Ask Practice Question ────────────────────────────────────────────

@tool
def tool_ask_practice_question(topic: str, question_index: int = 0) -> str:
    """
    Retrieves a practice question for a given topic.
    Use this when the user wants to test their knowledge on a topic they have learned.

    Args:
        topic: The system design topic to generate a question for
        question_index: Which question to pick from the bank (0, 1, or 2)
    """
    picked = pick_question(topic, question_index)
    if not picked:
        available = ", ".join(item["topic"] for item in SYLLABUS)
        return f"❌ No questions found for '{topic}'.\nAvailable topics: {available}"

    resolved, question = picked
    return (
        f"🧪 Practice Question ({resolved})\n\n"
        f"**{question}**\n\n"
        f"Take your time and answer in your own words.\n"
        f"Type 'hint' if you're stuck, or just submit your answer!"
    )


# ── Tool 2 : Give Hint ─────────────────────────────────────────────────────────

@tool
def tool_give_hint(topic: str, question: str, hint_number: int = 1) -> str:
    """
    Provides a progressive hint for a practice question without giving away the answer.
    Use this when the user says 'hint', 'I'm stuck', or asks for help mid-question.

    Args:
        topic: The topic the question belongs to
        question: The exact question being asked
        hint_number: Which hint to give (1 = gentle nudge, 2 = stronger hint, 3 = near-answer)
    """
    hint_number = max(1, min(int(hint_number), 3))
    hint_level = {
        1: "a gentle nudge — point them in the right direction without revealing anything",
        2: "a stronger hint — mention a key concept or component they should think about",
        3: "a near-complete hint — give the structure of the answer without the full details",
    }[hint_number]

    return f"""
You are a system design tutor helping a beginner who is stuck.

Topic: {topic}
Question: {question}
Hint level requested: {hint_number}/3 — give {hint_level}

Rules:
- Do NOT give the full answer
- Be encouraging and supportive
- End with a follow-up nudge like "Does that help? Give it another try!"
- If hint_number is 3, add: "This is your last hint — give it your best shot now! 💪"
""".strip()


# ── Tool 3 : Evaluate Answer ───────────────────────────────────────────────────

@tool
def tool_evaluate_answer(topic: str, question: str, user_answer: str) -> str:
    """
    Evaluates the user's answer to a practice question and returns a score with feedback.
    Use this when the user submits an answer to a practice question.

    Args:
        topic: The topic the question belongs to
        question: The practice question that was asked
        user_answer: The answer the user provided
    """
    return f"""
You are a strict but encouraging system design evaluator.

Topic: {topic}
Question: {question}
User's Answer: {user_answer}

Evaluate the answer using this exact format:

📊 **Score: X/10**

✅ **What you got right:**
- (list correct points)

❌ **What was missing or incorrect:**
- (list gaps or mistakes)

💡 **Model Answer:**
(provide a clear, complete answer a senior engineer would give)

🎯 **Key concept to remember:**
(one sentence takeaway)

Scoring guide:
- 9-10: Complete, accurate, includes edge cases
- 7-8: Mostly correct, missing minor details
- 5-6: Core idea right but missing important parts
- 3-4: Partial understanding, significant gaps
- 1-2: Major misconceptions present
- 0: Off-topic or no attempt

End with an encouraging message and suggest: "Type 'next question' for another or 'next topic' to continue learning!"
""".strip()
