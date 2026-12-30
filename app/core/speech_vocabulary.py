"""Suggest bounded, reviewable speech recognition hints locally.

Suggestions only; never modify transcripts. Send only approved terms.
"""
from __future__ import annotations

import re
from collections import Counter

MAX_TERMS = 24
MAX_TERM_CHARS = 48
MAX_TERM_BYTES = 400
MAX_SOURCE_CHARS = 260_000

# A broad vocabulary is used only to recognize terms present in the user's
# own context, not to bias every session toward an AI interview.
GLOSSARY = (
    "LangGraph", "LangChain", "LangSmith", "LightGBM", "XGBoost", "CatBoost",
    "Kedro", "PyTorch", "TensorFlow", "Scikit-learn", "Hugging Face", "ONNX",
    "FastAPI", "Flask", "Django", "Streamlit", "Python", "JavaScript",
    "TypeScript", "PostgreSQL", "Redis", "MongoDB", "Snowflake", "Neo4j",
    "ChromaDB", "Pinecone", "Qdrant", "FAISS", "Elasticsearch", "Kafka",
    "RabbitMQ", "Kubernetes", "Docker", "Terraform", "OpenTelemetry",
    "Pydantic", "Deepgram", "LiveKit", "WebRTC", "WASAPI", "WebSocket",
    "Cerebras", "OpenAI", "Azure OpenAI", "AWS Bedrock", "AgentCore",
    "RAG", "Graph RAG", "Retrieval Augmented Generation", "BM25",
    "reranking", "cross-encoder", "bi-encoder", "embeddings", "chunking",
    "semantic search", "vector database", "cosine similarity", "LangGraph nodes",
    "fine-tuning", "LoRA", "QLoRA", "MCP", "Model Context Protocol",
    "LLM", "STT", "TTS", "VAD", "TTL", "cache TTL", "GAM",
    "Generalized Additive Models", "time-series", "historian data",
    "lagged features", "constrained optimization", "metaheuristic",
    "multi-objective optimization", "shadow testing", "SAP Solution Manager",
    "SAP", "change request", "human-in-the-loop", "decorators",
    "idempotency", "asyncio", "Two Sum", "sliding window",
    "cross attention", "compound interest", "double-entry ledger",
)
# Restrict unknown uppercase words to common technical acronym forms;
# arbitrary all-caps resume names and headings are not automatically hints.
ACRONYM_CONTEXT = re.compile(r"\(([A-Z][A-Z0-9]{1,7})\)")
CAMEL = re.compile(r"\b[A-Za-z][A-Za-z0-9]{1,35}\b")
SAFE = re.compile(r"[A-Za-z][A-Za-z0-9 +#.-]*[A-Za-z0-9+#]|[A-Za-z]")
PROJECT = re.compile(
    r"^\s*(?:project(?:\s+name)?|product(?:\s+name)?|system\s+name)\s*:\s*([^\n\r;|]+)",
    re.I | re.M,
)
GENERIC = {"api", "ai", "ml", "project", "platform", "system", "name",
           "summary", "skills", "experience", "role", "education", "resume",
           "jd", "http", "https", "www", "user", "password", "token", "key"}
CONTACT = re.compile(r"@|https?://|\b(?:email|phone|mobile|password|secret|api[_ -]?key)\s*[:=]", re.I)


def clean_term(value):
    if not isinstance(value, str):
        return None
    term = " ".join(value.strip().split())
    if not term or len(term) > MAX_TERM_CHARS or not SAFE.fullmatch(term):
        return None
    if len(term.split()) > 6 or term.casefold() in GENERIC:
        return None
    if re.search(r"\d{5,}", term) or re.search(r"[A-Za-z0-9]{28,}", term):
        return None
    if re.search(r"\b(?:password|secret|api key|token)\b", term, re.I):
        return None
    return term


def validate_terms(values):
    """Strict validation of the exact terms approved by the user."""
    if isinstance(values, str):
        raise ValueError("Supply separate vocabulary terms, not one string.")
    out, seen, size = [], set(), 0
    for value in values:
        if isinstance(value, str) and not value.strip():
            continue
        term = clean_term(value)
        if term is None:
            raise ValueError("Use short technical terms, one per line; remove contact details, credentials or unsupported characters.")
        if term.casefold() in seen:
            continue
        next_size = size + len(term.encode("utf-8")) + 1
        if len(out) >= MAX_TERMS or next_size > MAX_TERM_BYTES:
            raise ValueError(f"Use at most {MAX_TERMS} terms and {MAX_TERM_BYTES} combined bytes.")
        seen.add(term.casefold())
        out.append(term)
        size = next_size
    return tuple(out)


def suggest_terms(profile=None, knowledge_index=None):
    """Derive suggestions from the current reviewed docs, with no API call."""
    portions = []
    if profile is not None:
        for attr, weight in (("discussion_topic", 4), ("project_details", 4),
                             ("job_description", 3), ("resume", 2)):
            portions.append((getattr(profile, attr, "") or "", weight))
    if knowledge_index is not None:
        portions.extend((c.text, 3) for c in knowledge_index.chunks)
    scores, display = Counter(), {}
    remaining = MAX_SOURCE_CHARS
    def add(term, score):
        term = clean_term(term)
        if term:
            key = term.casefold()
            scores[key] += score
            display.setdefault(key, term)
    for text, weight in portions:
        if remaining <= 0:
            break
        text = text[:remaining]
        remaining -= len(text)
        # Exclude obvious contact/credential lines; review is still required.
        text = "\n".join(line for line in text.splitlines() if not CONTACT.search(line))
        for match in PROJECT.finditer(text):
            phrase = match.group(1).strip()
            add(phrase, weight * 10)
            if phrase.split():
                first = phrase.split()[0]
                if len(first) >= 4:
                    add(first, weight * 6)
        for term in GLOSSARY:
            pattern = r"(?<!\w)" + re.escape(term).replace(r"\-", r"[ -]").replace(r"\ ", r"[ -]") + r"(?!\w)"
            matches = len(re.findall(pattern, text, re.I))
            if matches:
                add(term, weight * min(matches, 3) * 2)
        for match in ACRONYM_CONTEXT.finditer(text):
            add(match.group(1), weight)
        for match in CAMEL.finditer(text):
            token = match.group()
            if re.search(r"[a-z][A-Z]", token) and len(token) >= 4:
                add(token, weight)
    selected = []
    for key in sorted(scores, key=lambda k: (-scores[k], k)):
        candidate = display[key]
        try:
            selected = list(validate_terms([*selected, candidate]))
        except ValueError:
            continue
    return tuple(selected)
