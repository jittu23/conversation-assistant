"""Score manually reviewed Phase 24 results. No API calls or LLM judge."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tests.answer_eval_common import REVIEW_FIELDS, csv_safe, digest, rate, summaries, technical_summary, write_json


def read_reviews(path, rows):
    completed = {(r["case_id"], r["provider"]): r for r in rows if r["status"] == "completed"}
    reviews = {}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not {"case_id", "provider", "answer", "answer_sha256", *REVIEW_FIELDS}.issubset(reader.fieldnames or []):
            raise ValueError("Review CSV is missing required columns; keep the original headers.")
        for n, line in enumerate(reader, 2):
            key = (line["case_id"], line["provider"])
            if key in seen or key not in completed:
                raise ValueError(f"CSV row {n}: duplicate or unknown completed result: {key}")
            seen.add(key)
            original = completed[key]
            if (line["answer_sha256"] != original["answer_sha256"]
                    or digest(original["answer"]) != original["answer_sha256"]):
                raise ValueError(f"CSV row {n}: answer identity mismatch; use the matching run.")
            def normalized(text):
                return text.replace("\r\n", "\n").replace("\r", "\n")
            if normalized(line["answer"]) not in {
                normalized(original["answer"]), normalized(csv_safe(original["answer"]))
            }:
                raise ValueError(f"CSV row {n}: answer text changed; grade the unchanged original.")
            values = {k: (line.get(k) or "").strip().lower() for k in REVIEW_FIELDS}
            if not any(values.values()):
                continue  # explicitly ungraded, never count it as a pass
            if not all(values.values()):
                raise ValueError(f"CSV row {n}: fill all review fields or leave all blank.")
            if values["correctness"] not in {"pass", "partial", "fail"}:
                raise ValueError(f"CSV row {n}: correctness must be pass, partial or fail.")
            if any(values[k] not in {"yes", "no"} for k in ("action_ok", "critical_error", "invented_experience")):
                raise ValueError(f"CSV row {n}: action_ok, critical_error, invented_experience must be yes/no.")
            if values["grounding"] not in {"pass", "fail", "na"}:
                raise ValueError(f"CSV row {n}: grounding must be pass, fail or na.")
            if original["case"]["grounding_required"] and values["grounding"] == "na":
                raise ValueError(f"CSV row {n}: grounding grade is required.")
            if values["naturalness"] not in {"1", "2", "3", "4", "5"}:
                if not (values["naturalness"] == "na" and original["case"]["expected_action"] == "skip"):
                    raise ValueError(f"CSV row {n}: naturalness must be 1..5 (na only for expected skip).")
            values["notes"] = line.get("notes", "")
            reviews[key] = values
    return reviews


def passes(review):
    return (review["correctness"] == "pass" and review["action_ok"] == "yes"
            and review["grounding"] != "fail" and review["critical_error"] == "no"
            and review["invented_experience"] == "no")


def quality_summary(rows, reviews):
    technical = technical_summary(rows)
    completed = [r for r in rows if r["status"] == "completed"]
    graded = [(r, reviews[(r["case_id"], r["provider"])])
              for r in completed if (r["case_id"], r["provider"]) in reviews]
    good = sum(passes(v) for r, v in graded)
    grounded = [(r, v) for r, v in graded if r["case"]["grounding_required"]]
    naturally = [int(v["naturalness"]) for r, v in graded if v["naturalness"] != "na"]
    content_correct = sum(v["correctness"] == "pass" and v["critical_error"] == "no"
                          and v["invented_experience"] == "no" for r,v in graded)
    return {**technical,
        "reviewed_completed": len(graded), "unreviewed_completed": len(completed)-len(graded),
        "review_coverage_completed_pct": rate(len(graded), len(completed)),
        "rubric_content_passes": content_correct,
        "rubric_content_pass_pct_reviewed": rate(content_correct, len(graded)),
        "overall_quality_passes": good,
        "overall_quality_pass_pct_reviewed": rate(good, len(graded)),
        "verified_quality_pass_pct_attempted": rate(good, technical["attempted"]),
        "verified_quality_pass_pct_planned": rate(good, technical["planned"]),
        "grounding_reviewed": len(grounded),
        "grounding_passes": sum(v["grounding"] == "pass" and v["invented_experience"] == "no" for r,v in grounded),
        "grounding_pass_pct_reviewed": rate(sum(v["grounding"] == "pass" and v["invented_experience"] == "no" for r,v in grounded),len(grounded)),
        "action_correct_pct_reviewed": rate(sum(v["action_ok"] == "yes" for r,v in graded),len(graded)),
        "naturalness_mean_1to5": round(sum(naturally)/len(naturally),2) if naturally else None,
        "naturalness_reviewed": len(naturally),
        "critical_errors_reviewed": sum(v["critical_error"] == "yes" for r,v in graded),
        "invented_experience_reviewed": sum(v["invented_experience"] == "yes" for r,v in graded),
        "fully_reviewed_all_planned": len(graded)==technical["planned"] and technical["planned"] > 0,
    }


def make_report(data, reviews):
    rows = data["rows"]
    paired = {}
    for r in rows:
        key = r["case_id"], r["provider"]
        if key in reviews:
            paired.setdefault(r["case_id"], {})[r["provider"]] = passes(reviews[key])
    comparisons = [(v["cerebras"], v["groq"]) for v in paired.values()
                   if {"cerebras", "groq"}.issubset(v)]
    return {
        "metadata": data["metadata"], "providers": summaries(rows, lambda subset: quality_summary(subset,reviews)),
        "paired_reviewed_comparison": {
            "pairs": len(comparisons),
            "both_pass": sum(a and b for a,b in comparisons),
            "only_cerebras_pass": sum(a and not b for a,b in comparisons),
            "only_groq_pass": sum(b and not a for a,b in comparisons),
            "neither_pass": sum(not a and not b for a,b in comparisons),
        },
        "qualification": "Human rubric judgments on selected fictional text inputs; unreviewed is not a verified pass. Not speech-to-answer latency, not an independent accuracy certification.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_directory", type=Path, help="Run folder containing results.json and reviewed review.csv.")
    args = p.parse_args()
    try:
        data = json.loads((args.run_directory / "results.json").read_text(encoding="utf-8"))
        reviews = read_reviews(args.run_directory / "review.csv", data["rows"])
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    report = make_report(data, reviews)
    write_json(args.run_directory / "scored_summary.json", report)
    for name, info in report["providers"].items():
        s = info["overall"]
        print(f"\n{ name } | reviewed {s['reviewed_completed']}/{s['completed']} completions ({s['planned']} planned)")
        if not s["reviewed_completed"]:
            print("Quality: UNSCORED (fill review.csv first)")
            continue
        print(f"Rubric content pass: {s['rubric_content_pass_pct_reviewed']}% of reviewed")
        print(f"Overall quality pass: {s['overall_quality_pass_pct_reviewed']}% of reviewed")
        print(f"Verified quality pass: {s['verified_quality_pass_pct_planned']}% of planned")
        print(f"Grounding: {s['grounding_passes']}/{s['grounding_reviewed']} required reviewed")
        print(f"Naturalness: {s['naturalness_mean_1to5']}/5; invented experience flags: {s['invented_experience_reviewed']}")
        for cat, stats in info["by_category"].items():
            print(f"  {cat:14} reviewed {stats['reviewed_completed']}/{stats['planned']} | "
                  f"quality pass {stats['overall_quality_pass_pct_reviewed']}%")
    print("\nPaired human-reviewed comparison:", report["paired_reviewed_comparison"])
    print("Do not interpret unreviewed results as correct; test speech separately.")
    print("Saved", args.run_directory / "scored_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
