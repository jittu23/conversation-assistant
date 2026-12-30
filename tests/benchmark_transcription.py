"""Offline, reference-labelled transcript scoring. No recording or API calls.

python -m tests.benchmark_transcription path/to/labelled.csv --vocabulary terms.txt
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from app.core.contextual_interpretation import ContextualInterpreter, words

REQUIRED = {"reference", "flux", "nova", "selected", "expected_terms"}


def distance(reference, recognized):
    """Levenshtein distance in words: substitutions, insertions, deletions."""
    prev = list(range(len(recognized) + 1))
    for i, r in enumerate(reference, 1):
        curr = [i]
        for j, h in enumerate(recognized, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j-1] + (r != h)))
        prev = curr
    return prev[-1]


def contains(phrase, sequence):
    return bool(phrase) and any(sequence[i:i + len(phrase)] == phrase
                                for i in range(len(sequence) - len(phrase) + 1))


def evaluate(rows, interpreter=None):
    stats = {name: {"rows": 0, "edits": 0, "words": 0,
                   "term_hits": 0, "term_total": 0}
             for name in ("flux", "nova", "selected")}
    hint_counts = {"proposals": 0, "in_reference": 0, "absent_from_reference": 0,
                   "rows_with_proposals": 0}
    row_count = 0
    for row in rows:
        row_count += 1
        reference = words(row.get("reference") or "")
        if not reference:
            raise ValueError(f"Row {row_count}: provide a nonempty manually verified reference.")
        expected = [words(term) for term in (row.get("expected_terms") or "").split(";") if term.strip()]
        expected = list(dict.fromkeys(expected))
        if any(not contains(term, reference) for term in expected):
            raise ValueError(f"Row {row_count}: every expected term must occur in its reference.")
        for name, data in stats.items():
            raw = row.get(name) or ""
            # Missing optional provider hypotheses are not recognition
            # successes. Report their coverage instead of silently averaging.
            # Empty selected output is a missed turn (all deletions).
            if name != "selected" and not raw.strip():
                continue
            hyp = words(raw)
            data["rows"] += 1
            data["edits"] += distance(reference, hyp)
            data["words"] += len(reference)
            data["term_hits"] += sum(contains(term, hyp) for term in expected)
            data["term_total"] += len(expected)
        if interpreter is not None:
            hints = interpreter.candidates(row.get("flux") or "", row.get("nova") or "")
            if hints:
                hint_counts["rows_with_proposals"] += 1
            for h in hints:
                hint_counts["proposals"] += 1
                if contains(words(h.term), reference):
                    hint_counts["in_reference"] += 1
                else:
                    hint_counts["absent_from_reference"] += 1
    if not row_count:
        raise ValueError("No labelled rows.")
    return row_count, stats, hint_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Manually labelled transcripts (UTF-8 CSV).")
    parser.add_argument("--vocabulary", type=Path, help="Optional exact reviewed term list, one per line.")
    args = parser.parse_args()
    interpreter = ContextualInterpreter(args.vocabulary.read_text(encoding="utf-8-sig").splitlines()) if args.vocabulary else None
    with args.csv.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not REQUIRED.issubset(reader.fieldnames or ()):
            parser.error("CSV headers required: reference,flux,nova,selected,expected_terms")
        count, stats, hints = evaluate(reader, interpreter)
    print(f"Labelled turns: {count}")
    for name, data in stats.items():
        wer = f'{data["edits"] / data["words"] * 100:.1f}%' if data["words"] else "N/A"
        term_recall = f'{data["term_hits"] / data["term_total"] * 100:.1f}%' if data["term_total"] else "N/A"
        print(f"{name:8} | coverage {data['rows']}/{count} | WER {wer} | term recall {term_recall}")
    if interpreter is not None:
        print("Advisory candidates:", hints)
        print("Candidate counts are not corrected WER or proof of LLM answer accuracy.")
    print("WER uses normalized word edits; lower is better. Sample size and coverage matter.")


if __name__ == "__main__":
    main()
