"""Validated startup settings; no network requests and no credentials here.

All CA_* options are optional. Phase 24.1 adds answer policy control and
calibrates the default primary provider attempt budget.
Changing an option requires restarting the application.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import math

from dotenv import load_dotenv


@dataclass(frozen=True)
class RuntimeSettings:
    audio_batch_ms: int = 80
    flux_eot_threshold: float = .6
    flux_eager_threshold: float = .4
    flux_eot_timeout_ms: int = 1500
    nova_endpointing_ms: int = 300
    alignment_soft_ms: int = 300
    alignment_hard_ms: int = 500
    continuation_soft_ms: int = 450
    continuation_hard_ms: int = 2500
    rag_chunk_chars: int = 1200
    rag_overlap_chars: int = 180
    rag_top_k: int = 4
    rag_max_reference_chars: int = 4500
    rag_dense_wait_ms: int = 200
    rag_dense_threshold: float = .60
    history_turns: int = 10
    answer_budget_ms: int = 3000
    retry_count: int = 1
    retry_delay_ms: int = 150
    llm_temperature: float = .3
    contextual_hints_enabled: int = 1
    contextual_hint_budget_ms: int = 20
    speech_reconnect_attempts: int = 4
    speech_reconnect_total: int = 12
    speech_reconnect_base_ms: int = 500
    speech_reconnect_max_ms: int = 4000
    audio_stall_ms: int = 5000
    answer_policy_enabled: int = 1
    llm_primary_attempt_ms: int = 1700
    llm_fallback_reserve_ms: int = 800
    llm_provider_cooldown_ms: int = 15000
    groq_max_tokens: int = 4096


# Keep settings within small, sensible resource/latency bounds. Cross-field
# validation below prevents inverted windows and non-progressing chunking.
_RANGES = {
    "audio_batch_ms": (20, 100),
    "flux_eot_threshold": (.5, .95),
    "flux_eager_threshold": (.3, .95),
    "flux_eot_timeout_ms": (500, 5000),
    "nova_endpointing_ms": (100, 1000),
    "alignment_soft_ms": (0, 500),
    "alignment_hard_ms": (0, 1000),
    "continuation_soft_ms": (50, 1000),
    "continuation_hard_ms": (50, 3000),
    "rag_chunk_chars": (200, 2000),
    "rag_overlap_chars": (0, 500),
    "rag_top_k": (1, 8),
    "rag_max_reference_chars": (200, 8000),
    "rag_dense_wait_ms": (10, 500),
    "rag_dense_threshold": (0., 1.),
    "history_turns": (1, 20),
    "answer_budget_ms": (500, 5000),
    "retry_count": (0, 2),
    "retry_delay_ms": (0, 1000),
    "llm_temperature": (0., 1.),
    "contextual_hints_enabled": (0, 1),
    "contextual_hint_budget_ms": (0, 50),
    "speech_reconnect_attempts": (0, 6),
    "speech_reconnect_total": (0, 30),
    "speech_reconnect_base_ms": (100, 3000),
    "speech_reconnect_max_ms": (100, 15000),
    "audio_stall_ms": (2000, 15000),
    "answer_policy_enabled": (0, 1),
    "llm_primary_attempt_ms": (300, 5000),
    "llm_fallback_reserve_ms": (300, 3000),
    "llm_provider_cooldown_ms": (1000, 120000),
    "groq_max_tokens": (256, 8192),
}


def load_settings(environ=None):
    env = os.environ if environ is None else environ
    defaults = RuntimeSettings()
    values = {}
    for name, (low, high) in _RANGES.items():
        key = "CA_" + name.upper()
        default = getattr(defaults, name)
        raw = env.get(key)
        if raw is None:
            values[name] = default
            continue
        try:
            value = type(default)(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be numeric ({low} to {high}).") from None
        if not low <= value <= high or not math.isfinite(value):
            raise ValueError(f"{key} must be between {low} and {high}.")
        values[name] = value
    cfg = RuntimeSettings(**values)
    if cfg.flux_eager_threshold > cfg.flux_eot_threshold:
        raise ValueError("CA_FLUX_EAGER_THRESHOLD must not exceed CA_FLUX_EOT_THRESHOLD.")
    if cfg.alignment_soft_ms > cfg.alignment_hard_ms:
        raise ValueError("CA_ALIGNMENT_SOFT_MS must not exceed CA_ALIGNMENT_HARD_MS.")
    if cfg.continuation_soft_ms > cfg.continuation_hard_ms:
        raise ValueError("CA_CONTINUATION_SOFT_MS must not exceed CA_CONTINUATION_HARD_MS.")
    if cfg.rag_overlap_chars >= cfg.rag_chunk_chars // 2:
        raise ValueError("CA_RAG_OVERLAP_CHARS must be less than half CA_RAG_CHUNK_CHARS.")
    if cfg.rag_max_reference_chars < cfg.rag_chunk_chars:
        raise ValueError("CA_RAG_MAX_REFERENCE_CHARS must be at least CA_RAG_CHUNK_CHARS.")
    if cfg.speech_reconnect_attempts > cfg.speech_reconnect_total:
        raise ValueError("CA_SPEECH_RECONNECT_ATTEMPTS must not exceed CA_SPEECH_RECONNECT_TOTAL.")
    if cfg.speech_reconnect_base_ms > cfg.speech_reconnect_max_ms:
        raise ValueError("CA_SPEECH_RECONNECT_BASE_MS must not exceed CA_SPEECH_RECONNECT_MAX_MS.")
    return cfg


# Use the existing project's .env, without overwriting process variables.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
SETTINGS = load_settings()
