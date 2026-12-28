"""In-memory latency instrumentation; no API calls or transcript storage."""
from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass


def _finite(value):
    return (
        isinstance(value, (float, int))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass(frozen=True, slots=True)
class CaptureTiming:
    first_sample_at: float
    source: str


def estimate_capture_timing(callback_at, time_info, frames, sample_rate):
    """Map PortAudio ADC time to perf_counter using the callback-time delta.

    The two PortAudio fields share a clock, which need not have the same
    origin as perf_counter. Invalid driver times use a labelled estimate.
    """
    try:
        adc = float(time_info.inputBufferAdcTime)
        current = float(time_info.currentTime)
        lag = current - adc
        # Reject missing / implausible driver timestamps. A small negative
        # offset sometimes appears due to host clock estimates, so fall back.
        if (
            math.isfinite(adc) and math.isfinite(current)
            and adc > 0 and current > 0
            and 0 <= lag <= 2.0
        ):
            return CaptureTiming(callback_at - lag, "portaudio_adc")
    except (AttributeError, TypeError, ValueError, OverflowError):
        pass
    return CaptureTiming(
        callback_at - frames / sample_rate, "callback_estimate"
    )


@dataclass(frozen=True, slots=True)
class _Span:
    start_sample: int
    end_sample: int
    timing: CaptureTiming | None


class AudioTimeline:
    """Map provider's PCM-relative timestamps to local sample-capture times.

    Each transmitted chunk maps independently, including after local drops.
    The timeline is bounded; missing or expired timestamps stay unknown.
    """
    def __init__(self, sample_rate, max_chunks=10000):
        if sample_rate <= 0 or max_chunks < 1:
            raise ValueError("Invalid audio timeline configuration")
        self.sample_rate = sample_rate
        self.cursor = 0
        self.spans = deque(maxlen=max_chunks)

    def append(self, sample_count, timing):
        if sample_count <= 0:
            return
        start = self.cursor
        self.cursor += sample_count
        self.spans.append(_Span(start, self.cursor, timing))

    def locate_end(self, audio_seconds):
        if not _finite(audio_seconds) or audio_seconds <= 0:
            return None
        position = audio_seconds * self.sample_rate
        # Word endpoints frequently equal exact sample boundaries. Avoid
        # mapping to the next buffer, whose capture could follow a gap.
        nearby_int = round(position)
        if abs(position - nearby_int) < 1e-6:
            position = nearby_int
        for span in reversed(self.spans):
            if span.start_sample < position <= span.end_sample:
                if span.timing is None:
                    return None
                return CaptureTiming(
                    span.timing.first_sample_at
                    + (position - span.start_sample) / self.sample_rate,
                    span.timing.source,
                )
            if position > span.end_sample:
                return None
        return None

    def last_word_end(self, turn):
        """Use Flux word end, not its audio window end (includes silence)."""
        ends = []
        window_start = turn.get("audio_start")
        window_end = turn.get("audio_end")
        for word in turn.get("words") or ():
            if not isinstance(word, dict):
                continue
            start, end = word.get("start"), word.get("end")
            if not (
                _finite(start) and _finite(end) and 0 <= start <= end
                and end > 0
            ):
                continue
            if _finite(window_start) and end < window_start:
                continue
            if _finite(window_end) and end > window_end + 0.10:
                continue
            ends.append(end)
        if not ends:
            return None, None
        audio_end = max(ends)
        estimated = self.locate_end(audio_end)
        received_at = turn.get("received_at")
        if estimated is not None and _finite(received_at):
            if estimated.first_sample_at > received_at:
                # Never report a negative speech-to-final latency.
                estimated = None
        return audio_end, estimated


@dataclass(frozen=True, slots=True)
class TurnTiming:
    speech_end_at: float | None
    flux_final_at: float
    aligned_at: float
    alignment_source: str
    clock_source: str | None
    word_end_audio_seconds: float | None
    flux_transcript: str | None = None
    nova_transcript: str | None = None


def _ms(a, b):
    if not (_finite(a) and _finite(b)) or b < a:
        return None
    return (b - a) * 1000


def _nearest_rank(values, p):
    if not values:
        return None
    values = sorted(values)
    return values[max(0, math.ceil(p * len(values)) - 1)]


@dataclass(frozen=True, slots=True)
class LatencySample:
    outcome: str
    clock_source: str | None
    alignment_source: str
    speech_to_flux_final_ms: float | None
    flux_final_to_aligned_ms: float | None
    flux_final_to_submit_ms: float | None
    queue_delay_ms: float | None
    speech_to_model_first_ms: float | None
    flux_final_to_result_ms: float | None
    speech_to_result_ms: float | None


class LatencyTracker:
    def __init__(self, max_samples=1024):
        self.samples = deque(maxlen=max_samples)

    def observe(self, timing, submitted_at, processing_start,
                model_first_at, result_at, outcome):
        if timing is None:
            return None
        sample = LatencySample(
            outcome=outcome,
            clock_source=timing.clock_source,
            alignment_source=timing.alignment_source,
            speech_to_flux_final_ms=_ms(timing.speech_end_at, timing.flux_final_at),
            flux_final_to_aligned_ms=_ms(timing.flux_final_at, timing.aligned_at),
            flux_final_to_submit_ms=_ms(timing.flux_final_at, submitted_at),
            queue_delay_ms=_ms(submitted_at, processing_start),
            speech_to_model_first_ms=_ms(timing.speech_end_at, model_first_at),
            flux_final_to_result_ms=_ms(timing.flux_final_at, result_at),
            speech_to_result_ms=_ms(timing.speech_end_at, result_at),
        )
        self.samples.append(sample)
        return sample

    @staticmethod
    def format_sample(sample):
        def f(value):
            return "unavailable" if value is None else f"{value:.1f} ms"
        return (
            f"Timing source: {sample.clock_source or 'unavailable'} | "
            f"Alignment: {sample.alignment_source} | Outcome: {sample.outcome}\n"
            f"Estimated speech end -> Flux final: {f(sample.speech_to_flux_final_ms)}\n"
            f"Flux final -> alignment complete: {f(sample.flux_final_to_aligned_ms)}\n"
            f"Flux final -> orchestrator submission: {f(sample.flux_final_to_submit_ms)}\n"
            f"Orchestrator queue: {f(sample.queue_delay_ms)}\n"
            f"Estimated speech end -> model first content: {f(sample.speech_to_model_first_ms)}\n"
            f"Flux final -> result printed: {f(sample.flux_final_to_result_ms)}\n"
            f"Estimated speech end -> result printed: {f(sample.speech_to_result_ms)}"
        )

    def summary(self):
        # End-to-end SLA includes successful displayed answers only.
        answered = [s for s in self.samples if s.outcome == "answered"]
        measured = [s for s in answered if s.speech_to_result_ms is not None]
        values = [s.speech_to_result_ms for s in measured]
        final_only = [s.flux_final_to_result_ms for s in answered
                      if s.flux_final_to_result_ms is not None]
        def stats(items):
            if not items:
                return {"mean_ms": None, "p50_ms": None, "p95_ms": None, "max_ms": None}
            return {
                "mean_ms": round(sum(items) / len(items), 1),
                "p50_ms": round(_nearest_rank(items, .50), 1),
                "p95_ms": round(_nearest_rank(items, .95), 1),
                "max_ms": round(max(items), 1),
            }
        return {
            "recent_timed_turns": len(self.samples),
            "outcomes": dict(Counter(s.outcome for s in self.samples)),
            "answered_turns_measured": len(measured),
            "answered_turns_without_speech_timestamp": len(answered) - len(measured),
            "capture_clock_sources": dict(Counter(
                s.clock_source or "unavailable" for s in measured
            )),
            "estimated_speech_end_to_answer": stats(values),
            "flux_final_to_answer": stats(final_only),
            "answers_within_2_seconds": sum(v <= 2000 for v in values),
            "answers_within_3_seconds": sum(v <= 3000 for v in values),
        }
