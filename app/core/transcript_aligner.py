"""Bounded timestamp alignment for parallel Deepgram streams.

Flux defines the turns; Nova supplies an alternative transcript. Both streams
must receive all samples in order, starting from the same audio sample.
"""
from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    transcript: str
    source: str
    wait_seconds: float
    reason: str


def _number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _window(event):
    a, b = event.get("audio_start"), event.get("audio_end")
    if _number(a) and _number(b) and 0 <= a < b:
        return float(a), float(b)
    return None


def _words(event):
    for word in event.get("words") or ():
        if not isinstance(word, dict):
            continue
        a, b = word.get("start"), word.get("end")
        text = word.get("punctuated_word") or word.get("word") or ""
        if (
            _number(a) and _number(b) and 0 <= a <= b
            and isinstance(text, str) and text.strip()
        ):
            yield float(a), float(b), text.strip()


def _covered(windows, start, end, gap=0.20, end_tolerance=0.10):
    """Check continuous audio-result coverage, not just a late audio_end."""
    frontier = start
    for a, b in sorted(windows):
        if b <= frontier:
            continue
        if a > frontier + gap:
            return False
        frontier = max(frontier, b)
        if frontier >= end - end_tolerance:
            return True
    return False


def select_nova_candidate(turn, events, cutoff):
    """Return (source, text), or None. Never read events after cutoff.

    Conservative heuristic: timestamps cannot guarantee correct words.
    """
    window = _window(turn)
    if window is None:
        return None
    start, end = window
    flux_words = list(_words(turn))
    if not flux_words:
        return None
    # Flux windows include pre-speech silence; check starting at spoken audio.
    speech_start = max(start, min(a for a, _, _ in flux_words))
    available = [
        e for e in events
        if _number(e.get("received_at")) and e["received_at"] <= cutoff
        and _window(e) is not None
    ]
    available.sort(key=lambda e: e["received_at"])
    if not available:
        return None

    # Final results replace prior interim hypotheses. Exact duplicate final
    # windows are replaced by the most recent final event.
    finals_by_window = {}
    for e in available:
        if e.get("is_final"):
            finals_by_window[_window(e)] = e
    finals = sorted(finals_by_window.values(), key=lambda e: _window(e))
    latest = available[-1]
    interim = latest if not latest.get("is_final") else None

    chosen_words = []
    windows = []
    final_frontier = -1.0
    for e in finals:
        a, b = _window(e)
        if b <= start or a >= end:
            continue
        windows.append((a, b))
        for wa, wb, w in _words(e):
            mid = (wa + wb) / 2
            if start <= mid < end and mid >= final_frontier:
                chosen_words.append((wa, wb, w))
        final_frontier = max(final_frontier, b)

    used_interim = False
    if interim is not None:
        a, b = _window(interim)
        if b > start and a < end:
            pending = [
                (wa, wb, w)
                for wa, wb, w in _words(interim)
                if start <= (wa + wb) / 2 < end
                and (wa + wb) / 2 >= final_frontier
            ]
            # Do not claim an interim completed the turn if it contributed
            # no usable words after the finalized prefix.
            if pending:
                chosen_words.extend(pending)
                windows.append((a, b))
                used_interim = True

    if not chosen_words or not _covered(windows, speech_start, end):
        return None

    chosen_words.sort(key=lambda item: (item[0], item[1]))
    # Reject candidates that appear to miss the beginning of the question.
    # Word timestamps can drift across models, so this is a tolerance only.
    if chosen_words[0][0] > speech_start + 0.60:
        return None

    # Deduplicate only matching words at matching times, never repeated text
    # at distinct times (e.g., "very very").
    seen = set()
    texts = []
    for a, b, w in chosen_words:
        key = (round(a, 3), round(b, 3), w.casefold())
        if key not in seen:
            seen.add(key)
            texts.append(w)
    transcript = " ".join(texts).strip()
    if not transcript:
        return None
    return ("nova_interim" if used_interim else "nova_final", transcript)


class TranscriptAligner:
    def __init__(self, soft_wait=0.300, hard_wait=0.500, max_events=1024):
        if not 0 <= soft_wait <= hard_wait or max_events < 1:
            raise ValueError("Invalid alignment limits")
        self.soft_wait = soft_wait
        self.hard_wait = hard_wait
        self.events = deque(maxlen=max_events)
        self.changed = asyncio.Event()
        self.nova_available = True

    def add_nova(self, event):
        if self.nova_available:
            self.events.append(event)
            self.changed.set()

    def disable_nova(self):
        # A failed or lagged stream must not provide stale partial results.
        self.nova_available = False
        self.changed.set()

    async def resolve(self, turn):
        arrived = turn["received_at"]
        soft = arrived + self.soft_wait
        hard = arrived + self.hard_wait

        def result(source, text, reason):
            return AlignmentResult(
                text, source, max(0.0, time.perf_counter() - arrived), reason
            )

        while True:
            # No other task can run between clear and the snapshot below.
            self.changed.clear()
            now = time.perf_counter()
            if not self.nova_available:
                return result("flux", turn["transcript"], "nova_unavailable")
            if _window(turn) is None or not list(_words(turn)):
                return result("flux", turn["transcript"], "missing_flux_timestamps")

            candidate = select_nova_candidate(
                turn, self.events, min(now, hard)
            )
            if candidate:
                source, text = candidate
                if source == "nova_final":
                    return result(source, text, "final_candidate")
                if now >= soft:
                    return result(source, text, "provisional_candidate")

            if now >= hard:
                return result("flux", turn["transcript"], "alignment_deadline")

            next_deadline = soft if now < soft else hard
            try:
                await asyncio.wait_for(
                    self.changed.wait(), timeout=max(0, next_deadline - now)
                )
            except asyncio.TimeoutError:
                pass
