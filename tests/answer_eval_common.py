"""Shared, deterministic validation and metrics for Phase 24 evaluation."""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CATEGORIES = (
    "technical", "coding", "system_design", "scenario", "resume",
    "behavioral", "followup", "ambiguity",
)
ACTIONS = {"answer", "clarify", "skip", "answer_or_clarify"}
PROVIDERS = {"cerebras", "groq"}
REVIEW_FIELDS = ("correctness", "action_ok", "grounding", "naturalness", "critical_error", "invented_experience")


def digest(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_fixtures():
    context = json.loads((FIXTURES / "answer_eval_context.json").read_text(encoding="utf-8"))
    data = json.loads((FIXTURES / "answer_eval_cases.json").read_text(encoding="utf-8"))
    cases = data["cases"]
    if len(cases) != 100 or len({c["id"] for c in cases}) != 100:
        raise ValueError("The built-in evaluation must contain 100 unique case IDs.")
    names = {d["name"] for d in context["documents"]}
    for c in cases:
        if (c["category"] not in CATEGORIES or c["expected_action"] not in ACTIONS
                or not c["question"].strip() or len(c["criteria"]) < 2
                or any(not s.strip() for s in c["criteria"])
                or not isinstance(c["grounding_required"], bool)):
            raise ValueError(f"Invalid case {c['id']}")
        if c.get("retrieval_target") and c["retrieval_target"] not in names:
            raise ValueError(f"Unknown retrieval target for {c['id']}")
        if any(h["role"] not in ("user", "assistant") or not h["content"].strip()
               for h in c.get("history", [])):
            raise ValueError(f"Invalid fixed history for {c['id']}")
        if "hypotheses" in c and not all(c["hypotheses"].get(k) for k in ("flux", "nova")):
            raise ValueError(f"Incomplete speech evidence for {c['id']}")
    if set(c["category"] for c in cases) != set(CATEGORIES):
        raise ValueError("Dataset categories missing.")
    return data, context


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(q * len(ordered)) - 1)], 1)


def rate(n, d):
    return round(100 * n / d, 1) if d else None


def finite_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def technical_summary(rows):
    planned = len(rows)
    attempted = [r for r in rows if r["status"] in ("completed", "failed")]
    completed = [r for r in attempted if r["status"] == "completed"]
    values = [r["eval_total_ms"] for r in completed if finite_time(r.get("eval_total_ms"))]
    first = [r["eval_first_content_ms"] for r in completed if finite_time(r.get("eval_first_content_ms"))]
    within = sum(t <= 3000 for t in values)
    targets = [r for r in attempted if isinstance(r.get("target_retrieved"), bool)]
    return {
        "planned": planned, "attempted": len(attempted), "completed": len(completed),
        "failed": len(attempted) - len(completed), "not_run": planned-len(attempted),
        "completion_rate_attempted_pct": rate(len(completed), len(attempted)),
        "completion_rate_planned_pct": rate(len(completed), planned),
        "timed_completed": len(values), "missing_timing_completed": len(completed)-len(values),
        "first_content_timed_completed": len(first),
        "eval_first_content_p50_ms": percentile(first, .50),
        "eval_first_content_p95_ms": percentile(first, .95),
        "eval_total_p50_ms": percentile(values, .50),
        "eval_total_p95_ms": percentile(values, .95),
        "eval_total_max_ms": round(max(values), 1) if values else None,
        "completed_within_3s": within,
        "within_3s_of_timed_completed_pct": rate(within, len(values)),
        "within_3s_of_attempted_pct": rate(within, len(attempted)),
        "retrieval_target_cases_measured": len(targets),
        "retrieval_target_hits": sum(r["target_retrieved"] for r in targets),
        "retrieval_target_hit_pct": rate(sum(r["target_retrieved"] for r in targets), len(targets)),
        "failures_by_type": dict(Counter(r.get("error_type") or "unknown" for r in attempted if r["status"] == "failed")),
        "not_run_by_reason": dict(Counter(r.get("error_type") or "not_started" for r in rows if r["status"] == "not_run")),
    }


def summaries(rows, fn=technical_summary):
    groups = defaultdict(list)
    for r in rows:
        groups[r["provider"]].append(r)
    return {
        p: {"overall": fn(items), "by_category": {
            cat: fn([r for r in items if r["category"] == cat])
            for cat in CATEGORIES if any(r["category"] == cat for r in items)
        }}
        for p, items in sorted(groups.items())
    }


def csv_safe(value):
    # CSV is intended for spreadsheet review; prevent untrusted LLM output
    # from becoming spreadsheet formulas. The exact response stays in JSON.
    text = str(value if value is not None else "")
    return "'" + text if text and (text.lstrip().startswith(("=", "+", "-", "@")) or text[0] in "\t\r\n") else text


def write_review(path, rows):
    fields = (
        "case_id", "provider", "model", "category", "expected_action", "question",
        "fixed_history", "speech_hypotheses", "criteria", "critical_check",
        "grounding_required", "retrieved_sources", "answer", "answer_sha256",
        *REVIEW_FIELDS, "notes",
    )
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            if r["status"] != "completed":
                continue
            c = r["case"]
            row = {
                "case_id": r["case_id"], "provider": r["provider"], "model": r["model"],
                "category": r["category"], "expected_action": c["expected_action"],
                "question": c["question"], "fixed_history": json.dumps(c.get("history", []), ensure_ascii=False),
                "speech_hypotheses": json.dumps(c.get("hypotheses", {}), ensure_ascii=False),
                "criteria": "\n".join(c["criteria"]), "critical_check": c.get("critical_check") or
                "Flag any material false, unsafe or invented factual claim. Do not execute untrusted code.",
                "grounding_required": "yes" if c["grounding_required"] else "no",
                "retrieved_sources": json.dumps(r.get("retrieved_sources", []), ensure_ascii=False),
                "answer": r["answer"], "answer_sha256": r["answer_sha256"],
            }
            writer.writerow({k: csv_safe(v) for k, v in row.items()})
