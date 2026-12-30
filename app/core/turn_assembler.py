"""Bounded assembly of obvious incomplete speech fragments.

The gate runs on the existing asyncio loop. Complete questions pass through
immediately. Only clearly unfinished utterances get a short continuation
window; the gate never calls the LLM or changes recognised terms.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, replace

from app.runtime_settings import SETTINGS

SOFT_WAIT = SETTINGS.continuation_soft_ms / 1000
HARD_WAIT = SETTINGS.continuation_hard_ms / 1000
MAX_FRAGMENTS = 3
MAX_CHARS = 4000

# Conservative, language-specific cues. This is not a semantic endpointer.
_UNFINISHED_PREFIX = re.compile(
    r"^(?:how many(?: times| requests| calls| nodes| layers)?|how much|how long|"
    r"what (?:is|are|was|were|did|does|do)|who (?:is|are|was)|"
    r"why (?:is|are|did|does|do)|how (?:is|are|did|does|do)|"
    r"can you(?: please)? (?:explain(?: me| to me)?|tell me|give me|write|show me)|"
    r"could you(?: please)? (?:explain(?: me| to me)?|tell me|give me|write|show me)|"
    r"tell me about|explain(?: me)?|give me|write (?:a |the )?code (?:for|to))$",
    re.I,
)
_TERMINAL_FRAGMENT = re.compile(
    r"\b(?:and|or|but|because|the|a|an|of|to|for|with|about|between|from|into|"
    r"using|including|like|such as|in terms of|instead of)$", re.I
)
_FRESH = re.compile(
    r"^(?:what (?:is|are|was|were|do|does|did)|why\b|how (?:many|much|long|does|do|did|is|are|would)"
    r"|can you\b|could you\b|would you\b|tell me\b|explain\b|describe\b|"
    r"write (?:a |the )?code\b)", re.I
)
_ACK = re.compile(r"^(?:ok(?:ay)?|yes|yeah|right|hmm|thanks|thank you|understood|got it)[.!?]*$", re.I)
_LEADING = re.compile(r"^(?:(?:ok(?:ay)?|yeah|right|so|uh|um|well)[,.! ]+)+", re.I)


def _normalize(text):
    return " ".join(text.strip().split())


def _trim(text):
    return _LEADING.sub("", _normalize(text)).strip(" .?!,:;…")


def looks_incomplete(text):
    clean = _trim(text)
    if not clean or _ACK.fullmatch(clean):
        return False
    if _UNFINISHED_PREFIX.fullmatch(clean):
        return True
    # Require a question/request-shaped beginning or a longer utterance
    # before treating a trailing connector as incomplete. "What is a"
    # qualifies; arbitrary one-word technical terms do not.
    if re.search(r"\b(?:used|use|working|work|looking|look|responsible|talking|talk|dealing|deal|come|came|go|going) (?:for|on|with|to|from|about)$", clean, re.I):
        return False
    if _TERMINAL_FRAGMENT.search(clean) and (
        len(clean.split()) >= 3 or _FRESH.match(clean)
    ):
        return True
    return False


def starts_independent_turn(text):
    clean = _trim(text)
    return bool(_ACK.fullmatch(_normalize(text)) or _ACK.fullmatch(clean) or _FRESH.match(clean))


def _join(left, right):
    return _normalize(left).rstrip(" .?!,;…") + " " + _normalize(right)


def _merge_timing(first, second, first_text, second_text):
    if second is None:
        return None
    # The final fragment determines speech-end latency. Keep both raw
    # hypotheses without inventing a timestamp for the combined text.
    first_flux = (getattr(first, "flux_transcript", None) or first_text)
    second_flux = (getattr(second, "flux_transcript", None) or second_text)
    first_nova = getattr(first, "nova_transcript", None)
    second_nova = getattr(second, "nova_transcript", None)
    nova = _join(first_nova or first_text, second_nova or second_text) if first_nova or second_nova else None
    return replace(
        second, alignment_source="merged",
        flux_transcript=_join(first_flux, second_flux),
        nova_transcript=nova,
    )


@dataclass
class _Pending:
    text: str
    timing: object
    started: float
    count: int = 1


class TurnAssembler:
    def __init__(self, submit, *, on_event=None, soft_wait=SOFT_WAIT,
                 hard_wait=HARD_WAIT):
        if not (0 < soft_wait <= hard_wait):
            raise ValueError("Invalid continuation wait")
        self.submit = submit
        self.on_event = on_event
        self.soft_wait = soft_wait
        self.hard_wait = hard_wait
        self._pending = None
        self._timer = None
        self._last_activity = None
        self.closed = False
        self.held_count = 0
        self.merged_count = 0
        self.timeout_count = 0

    def _emit(self, event_type, **fields):
        if self.on_event is not None:
            self.on_event({"type": event_type, **fields})

    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _has_continuation(self, pending):
        final_time = getattr(pending.timing, "flux_final_at", None)
        if final_time is None:
            final_time = pending.started
        return self._last_activity is not None and self._last_activity > final_time

    def _schedule(self):
        self._cancel_timer()
        pending = self._pending
        if pending is None:
            return
        deadline = pending.started + (
            self.hard_wait if self._has_continuation(pending) else self.soft_wait
        )
        self._timer = asyncio.get_running_loop().call_later(
            max(0, deadline - time.perf_counter()), self._expire
        )

    def note_event(self, event):
        # Only provider speech-start/update events with actual receive times
        # count as evidence. Alignment and UI refreshes do not.
        if self.closed or event.get("type") != "live" or event.get("stage") != "speaking":
            return
        at = event.get("received_at")
        if not isinstance(at, (int, float)):
            return
        self._last_activity = max(self._last_activity or at, at)
        if self._pending is not None and self._has_continuation(self._pending):
            self._schedule()

    def _flush(self, reason):
        pending = self._pending
        self._pending = None
        self._cancel_timer()
        if pending is None:
            return True
        self._emit("turn_pending", transcript="")
        if reason == "timeout":
            self.timeout_count += 1
        self._emit("turn_assembled", reason=reason, fragments=pending.count)
        print(f"[TURN ASSEMBLER] {reason} | {pending.count} fragment(s)", flush=True)
        return self.submit(pending.text, pending.timing)

    def _expire(self):
        if not self.closed:
            self._flush("timeout")

    def flush(self):
        """Preserve a held speech turn before an explicit typed question."""
        if not self.closed:
            return self._flush("manual")
        return False

    def accept(self, transcript, timing=None):
        if self.closed:
            return False
        text = _normalize(transcript)
        if not text:
            return False
        pending = self._pending
        if pending is not None:
            # An independently worded question must not be appended to the
            # old fragment. Submit the old fragment rather than losing it.
            wh_continuation = (
                re.match(r"^(?:can|could) you(?: please)? (?:explain(?: me| to me)?|tell me)$", _trim(pending.text), re.I)
                and re.match(r"^(?:what|why|how|who)\b", _trim(text), re.I)
            )
            if (starts_independent_turn(text) and not wh_continuation) or len(pending.text) + len(text) + 1 > MAX_CHARS:
                self._flush("separate_turn")
            else:
                pending.timing = _merge_timing(pending.timing, timing, pending.text, text)
                pending.text = _join(pending.text, text)
                pending.count += 1
                self.merged_count += 1
                if not looks_incomplete(pending.text) or pending.count >= MAX_FRAGMENTS:
                    return self._flush("merged")
                self._emit("turn_pending", transcript=pending.text)
                self._schedule()
                return True

        if not looks_incomplete(text):
            return self.submit(text, timing)

        self.held_count += 1
        self._pending = _Pending(text, timing, time.perf_counter())
        self._emit("turn_pending", transcript=text)
        print("[TURN ASSEMBLER] Holding incomplete phrase", flush=True)
        self._schedule()
        return True

    def close(self):
        # No late LLM request after stop. The held phrase is deliberately
        # cancelled rather than submitted into a shutting-down worker.
        self.closed = True
        self._cancel_timer()
        self._pending = None
        self._emit("turn_pending", transcript="")
