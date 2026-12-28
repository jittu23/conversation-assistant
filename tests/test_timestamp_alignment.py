"""Offline replay of Flux turns and Nova results from the same audio stream.

No network requests. Fixed-deadline snapshots, not a production merger.
Both streams must use the same audio clock. Nova interim results can change.
"""

import json
import sys
from pathlib import Path

WAIT_SECONDS = 0.5
COVERAGE_TOLERANCE = 0.10


def word_midpoint(word):
    return (word["start"] + word["end"]) / 2


def select_candidate(turn, nova_events, deadline):
    start = turn["audio_start"]
    end = turn["audio_end"]
    # At this analysis time only use events already delivered.
    available = [e for e in nova_events if e["received_at"] <= deadline]
    finals = [e for e in available if e["is_final"]]
    latest = available[-1] if available else None
    relevant_finals = [
        e for e in finals
        if any(start <= word_midpoint(w) < end for w in e["words"])
    ]
    segments = list(relevant_finals)
    if latest and not latest["is_final"]:
        if any(start <= word_midpoint(w) < end for w in latest["words"]):
            segments.append(latest)

    if not segments or max(e["audio_end"] for e in segments) < end - COVERAGE_TOLERANCE:
        return "flux", turn["transcript"]

    words = []
    final_watermark = max(
        (e["audio_end"] for e in finals), default=0.0
    )
    for e in segments:
        for w in e["words"]:
            mid = word_midpoint(w)
            if not start <= mid < end:
                continue
            if not e["is_final"] and mid < final_watermark:
                continue
            words.append(w)
    if not words:
        return "flux", turn["transcript"]

    words.sort(key=word_midpoint)
    source = "nova_final" if all(e["is_final"] for e in segments) else "nova_interim"
    return source, " ".join(w.get("punctuated_word") or w["word"] for w in words)


def self_test():
    turn = {
        "audio_start": 1.0,
        "audio_end": 2.0,
        "transcript": "original",
    }
    def word(text, start, end):
        return {"word": text, "start": start, "end": end}

    events = [
        {
            "received_at": 2.1, "is_final": False,
            "audio_end": 1.4, "words": [word("partial", 1.1, 1.3)],
        },
        {
            "received_at": 2.3, "is_final": False,
            "audio_end": 2.2, "words": [
                word("previous", 0.6, 0.9),
                word("tentative", 1.1, 1.8),
                word("next", 2.1, 2.3),
            ],
        },
        {
            "received_at": 2.5, "is_final": True,
            "audio_end": 2.2, "words": [word("corrected", 1.1, 1.8)],
        },
    ]
    assert select_candidate(turn, events, 2.0) == ("flux", "original")
    assert select_candidate(turn, events, 2.2) == ("flux", "original")
    assert select_candidate(turn, events, 2.4) == ("nova_interim", "tentative")
    assert select_candidate(turn, events, 2.6) == ("nova_final", "corrected")
    print("Alignment sanity tests: PASSED")


def main():
    self_test()
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("recordings/parallel_stt_results.json")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    turns = [e for e in data["flux_events"]
             if e["event"] == "EndOfTurn" and e["transcript"].strip()]
    events = sorted(data["nova_events"], key=lambda e: e["received_at"])

    print(f"Flux final turns: {len(turns)} | Nova events: {len(events)}")
    for budget in (0, 0.3, WAIT_SECONDS):
        print(f"\nWait budget: {budget * 1000:.0f} ms")
        counts = {"nova_final": 0, "nova_interim": 0, "flux": 0}
        for i, turn in enumerate(turns, 1):
            source, answer = select_candidate(turn, events, turn["received_at"] + budget)
            counts[source] += 1
            print(f"{i:02d} {source:12s} {answer}")
        print(counts)


if __name__ == "__main__":
    main()
