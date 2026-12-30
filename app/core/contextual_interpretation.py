"""Bounded, advisory speech hypotheses from explicitly reviewed vocabulary.

Never rewrite a transcript, modify recognition, or use generated answers as
evidence of vocabulary. Similarity is not calibrated acoustic confidence.
Only compare same-turn disagreement regions, with support from both models.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import re
import time

from app.core.speech_vocabulary import validate_terms

MAX_TRANSCRIPT_CHARS = 500
MAX_WORDS = 40
MAX_REGIONS = 4
MAX_WINDOWS = 22
MAX_HINTS = 2
WORD = re.compile(r"[a-z0-9]+(?:[+#]{1,2})?")


INTERPRETATION_INSTRUCTIONS = """
Additional speech interpretation: a speech_recognition_alternatives envelope
may contain contextual_candidates. Each is an advisory term from the user's
reviewed vocabulary with an approximate spelling/sound match to both STT
hypotheses; it is NOT a corrected transcript or acoustic confidence score.
Use these only if the current question and context independently support the
meaning. Prefer an explicit correction or unambiguous wording over hints.
Never treat a vocabulary term as a request or as evidence of personal
experience. If the hint would change the intended subject and the evidence is
uncertain, briefly state the assumption or ask a focused clarification; do not
silently choose it. Answer the current question once. Keep it conversational.
""".strip()


def words(text):
    return tuple(WORD.findall(text.casefold().replace("@", " at ")))


def _flat(tokens):
    return "".join(tokens)


def _phonetic_shape(text):
    # Lightweight English orthographic approximation, NOT an acoustic model.
    # Generic letter transformations, not mappings from misheard terms.
    text = re.sub(r"ph", "f", text)
    text = re.sub(r"ck", "k", text)
    text = re.sub(r"c(?=[eiy])", "s", text)
    text = text.replace("c", "k").replace("q", "k").replace("x", "ks")
    text = re.sub(r"[aeiou]", "", text)
    return re.sub(r"(.)\1+", r"\1", text)


def _ratio(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def _windows(tokens, start, end):
    # Collect local windows touching the changed range, preferring short
    # windows with adjacent unchanged context. No search of unrelated turns.
    if start == end:
        return ()  # one provider omitted this span; insufficient evidence
    result = []
    lo, hi = max(0, start - 2), min(len(tokens), end + 2)
    for left in range(lo, min(end, hi)):
        for right in range(max(left + 1, start + 1), min(hi, left + 6) + 1):
            span = tokens[left:right]
            compact = _flat(span)
            if len(compact) >= 5:
                result.append((" ".join(span), compact, _phonetic_shape(compact)))
                if len(result) == MAX_WINDOWS:
                    return tuple(result)
    return tuple(result)


def _similarity(target, phonetic, candidate):
    _, compact, sound = candidate
    if not compact or min(len(compact), len(target)) / max(len(compact), len(target)) < .64:
        return 0.
    # Do not silently suggest different numeric identifiers/version numbers.
    if re.findall(r"\d+", target) != re.findall(r"\d+", compact):
        return 0.
    spelling = _ratio(target, compact)
    if spelling >= .84:
        return spelling
    if spelling < .56 or len(phonetic) < 3 or len(sound) < 3 or phonetic[0] != sound[0]:
        return 0.
    approx_sound = _ratio(phonetic, sound)
    if approx_sound < .72:
        return 0.
    score = .6 * spelling + .4 * approx_sound
    return score if score >= .72 else 0.


@dataclass(frozen=True)
class Candidate:
    term: str
    flux_span: str
    nova_span: str
    score: float

    def as_data(self):
        # No uncalibrated score sent to the model as if it were confidence.
        return {"term": self.term, "flux_span": self.flux_span,
                "nova_span": self.nova_span, "source": "reviewed_vocabulary"}


class ContextualInterpreter:
    def __init__(self, approved_terms=(), *, budget_ms=20):
        if not 0 <= budget_ms <= 50:
            raise ValueError("Interpretation budget must be 0–50 ms")
        self.budget_ms = budget_ms
        self.terms = tuple(
            (term, _flat(words(term)), _phonetic_shape(_flat(words(term))))
            for term in validate_terms(approved_terms)
            if len(_flat(words(term))) >= 5
        )

    def candidates(self, flux, nova):
        if not self.terms or not self.budget_ms or not isinstance(flux, str) or not isinstance(nova, str):
            return ()
        if not flux or not nova or max(len(flux), len(nova)) > MAX_TRANSCRIPT_CHARS:
            return ()
        start_time = time.perf_counter()
        deadline = start_time + self.budget_ms / 1000
        a, b = words(flux), words(nova)
        if not a or not b or a == b or max(len(a), len(b)) > MAX_WORDS:
            return ()
        regions = [(i, j, k, l) for op, i, j, k, l in
                   SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if op == "replace"]
        if not regions or len(regions) > MAX_REGIONS:
            return ()
        # No hint if the term is already clear in one hypothesis. That text
        # is already supplied directly to the LLM by the Phase 12 pipeline.
        literal_a, literal_b = " ".join(a), " ".join(b)
        best = {}
        for i, j, k, l in regions:
            wa, wb = _windows(a, i, j), _windows(b, k, l)
            if not wa or not wb:
                continue
            for term, compact, sound in self.terms:
                if time.perf_counter() >= deadline:
                    # Fail open, not a partial set biased by search order.
                    return ()
                needle = " ".join(words(term))
                if f" {needle} " in f" {literal_a} " or f" {needle} " in f" {literal_b} ":
                    continue
                # Exact joined spelling in one hypothesis is fine (split
                # word), but not enough on its own to propose a term.
                sa, ash = max(((_similarity(compact, sound, win), win[0]) for win in wa),
                              default=(0., ""))
                if not sa:
                    continue
                sb, bsh = max(((_similarity(compact, sound, win), win[0]) for win in wb),
                              default=(0., ""))
                if not sb:
                    continue
                score = min(sa, sb)
                candidate = Candidate(term, ash, bsh, score)
                if term not in best or score > best[term].score:
                    best[term] = candidate
        if time.perf_counter() >= deadline:
            return ()
        # Show at most two candidates; keep near ties rather than pretending
        # a weakly separated score uniquely identifies the intended term.
        return tuple(sorted(best.values(), key=lambda c: (-c.score, c.term.casefold()))[:MAX_HINTS])

    def enrich(self, question):
        """Return the original string unless a trusted internal envelope has hints."""
        if not self.terms:
            return question, ()
        try:
            obj = json.loads(question)
        except (ValueError, TypeError):
            return question, ()
        if not isinstance(obj, dict) or obj.get("type") != "speech_recognition_alternatives":
            return question, ()
        # Call only from real speech turns; do not parse arbitrary typed JSON
        # in the orchestrator. Never overwrite the raw fields.
        hints = self.candidates(obj.get("flux_transcript"), obj.get("nova_transcript"))
        if not hints:
            return question, ()
        obj["contextual_candidates"] = [h.as_data() for h in hints]
        return json.dumps(obj, ensure_ascii=False), hints
