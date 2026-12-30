"""Configuration and cooldown helpers; no provider calls or secret logging."""
from __future__ import annotations

import math
import os
import re
import time
from email.utils import parsedate_to_datetime

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

# Failover is for operational failures, NOT for bypassing a provider's
# explicit content filtering or dealing with an invalid/authenticated request.
FAILOVER_ERRORS = frozenset({
    "rate_limit", "timeout", "connection_error", "provider_error",
    "empty_response", "reasoning_only", "incomplete_stream", "stream_error",
    "invalid_stream",
})
COOLDOWN_ERRORS = frozenset({"rate_limit", "timeout", "connection_error", "provider_error"})


def groq_key_configured():
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def groq_config():
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError("GROQ_API_KEY is missing. Configure your own authorized key in .env.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./:-]{0,127}", model):
        raise ValueError("GROQ_MODEL is invalid. Use a model ID available to your Groq account.")
    return key, model


def retry_after_seconds(value, *, wall_clock=time.time):
    """Parse seconds or HTTP-date; never shorten a valid server wait."""
    if value is None:
        return 0.
    try:
        wait = float(value)
    except (ValueError, TypeError):
        try:
            wait = parsedate_to_datetime(value).timestamp() - wall_clock()
        except (ValueError, TypeError, OverflowError, OSError, AttributeError):
            return 0.
    return max(0., wait) if math.isfinite(wait) else 0.
