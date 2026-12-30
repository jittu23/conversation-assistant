"""Phase 24 — standalone provider evaluation, never part of live capture."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from app.core.llm_service import LLMService, LLMError
from app.core.session_profile import SessionProfile, build_question_input
from app.core.knowledge_index import KnowledgeDocument, KnowledgeIndex
from app.core.contextual_interpretation import ContextualInterpreter
from app.runtime_settings import SETTINGS
from tests.answer_eval_common import (
    load_fixtures, digest, write_json, write_review, summaries,
)

# Do not send the rubric, expected answer, target source, or other evaluation
# labels to the model. Only fixed conversation/reference data and question.
def case_input(case, interpreter):
    if "hypotheses" not in case:
        return case["question"]
    h = case["hypotheses"]
    timing = SimpleNamespace(flux_transcript=h["flux"], nova_transcript=h["nova"],
                             alignment_source="nova_final")
    question = build_question_input(case["question"], timing)
    question, _ = interpreter.enrich(question)
    return question


def initial_rows(cases, providers):
    return [{"case_id": c["id"], "category": c["category"], "provider": p,
             "case": c, "status": "not_run", "error_type": "not_started",
             "model": None, "answer": None, "answer_sha256": None,
             "eval_total_ms": None, "eval_first_content_ms": None}
            for c in cases for p in providers]


def build_report(data):
    groups = summaries(data["rows"])
    return {
        "metadata": data["metadata"], "providers": groups,
        "quality": "UNSCORED: human review required. No factual-accuracy claim.",
        "latency_scope": "Fixed text input preparation + direct provider completion; excludes audio, STT and browser rendering.",
    }


def checkpoint(out, data):
    write_json(out / "results.json", data)
    write_json(out / "summary.json", build_report(data))


async def prepare_case(llm, case, interpreter, budget_ms):
    start = time.perf_counter()
    llm.reset_metrics()
    question = case_input(case, interpreter)
    history = case.get("history", [])
    remaining = budget_ms/1000 - (time.perf_counter()-start)
    if remaining <= 0:
        raise LLMError("Preparation deadline exceeded", "deadline_exceeded")
    try:
        payload = await asyncio.wait_for(llm._prepare_payload(question, history), remaining)
    except asyncio.TimeoutError as exc:
        raise LLMError("Preparation deadline exceeded", "deadline_exceeded") from exc
    prep_ms = (time.perf_counter()-start)*1000
    references = list(llm.last_retrieved_sources)
    return payload, prep_ms, references, llm.last_retrieval_ms


async def run_one(llm, row, payload, prep_ms, references, retrieval_ms, budget_ms):
    row["model"] = llm.model if row["provider"] == "cerebras" else llm._groq_model
    row["prompt_sha256"] = digest(payload["messages"])
    row["prep_ms"] = round(prep_ms, 2)
    row["retrieval_ms"] = retrieval_ms
    row["retrieved_sources"] = references
    target = row["case"].get("retrieval_target")
    row["target_retrieved"] = (
        any(str(r.get("source", "")).split(". ", 1)[-1] == target for r in references)
        if target else None
    )
    llm.reset_metrics()
    llm.last_retrieved_sources = list(references)
    llm.last_retrieval_ms = retrieval_ms
    remaining = budget_ms / 1000 - prep_ms / 1000
    started = time.perf_counter()
    row["status"] = "failed"
    try:
        if remaining <= 0:
            raise LLMError("Preparation exhausted the budget", "deadline_exceeded")
        # Direct and isolated provider attempt; do not trigger failover here.
        # The same prepared messages are reused for both selected providers.
        answer = await asyncio.wait_for(
            llm._buffered_attempt(payload, fallback=row["provider"] == "groq", budget=remaining),
            timeout=remaining,
        )
        row.update(status="completed", error_type=None, answer=answer,
                   answer_sha256=digest(answer),
                   exact_no_response_marker=answer.strip().upper() == "NO_RESPONSE")
    except asyncio.TimeoutError:
        row["error_type"] = "deadline_exceeded"
    except LLMError as exc:
        row["error_type"] = exc.error_type
    except asyncio.CancelledError:
        row["error_type"] = "evaluation_cancelled"
        raise
    except Exception:
        row["error_type"] = "unexpected_error"
    finally:
        elapsed_ms = (time.perf_counter()-started)*1000
        row["attempt_elapsed_ms"] = round(elapsed_ms, 2)
        row["eval_total_ms"] = round(prep_ms + elapsed_ms, 2)
        first = llm.last_first_content_time
        row["eval_first_content_ms"] = (
            round(prep_ms + first * 1000, 2) if isinstance(first, (int,float)) and first >= 0 else None
        )
        row["http_status"] = llm.last_status_code
        row["finish_reason"] = llm.last_finish_reason
        row["usage"] = llm.last_usage
        row["provider_attempt_started"] = llm.last_provider is not None
    return row


async def evaluate(llm, cases, providers, context, *, out, budget_ms, delay, semantic=False):
    llm.set_session_profile(SessionProfile(**context["profile"]))
    index = KnowledgeIndex([KnowledgeDocument(**d) for d in context["documents"]], semantic=semantic)
    llm.set_knowledge_index(index)
    interpreter = ContextualInterpreter(
        context["reviewed_terms"] if SETTINGS.contextual_hints_enabled else (),
        budget_ms=SETTINGS.contextual_hint_budget_ms,
    )
    rows = initial_rows(cases, providers)
    data = {"metadata": {
        "format_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": digest(cases), "context_sha256": digest(context),
        "system_prompt_sha256": digest(llm.system_prompt),
        "base_system_prompt_sha256": digest(getattr(llm, "base_system_prompt", llm.system_prompt)),
        "answer_policy_version": getattr(llm, "answer_policy_version", None),
        # These settings affect the live failover route, not the direct
        # provider evaluation attempts. Record them without applying them.
        "live_primary_attempt_ms": SETTINGS.llm_primary_attempt_ms,
        "live_fallback_reserve_ms": SETTINGS.llm_fallback_reserve_ms,
        "provider_models": {
            p: llm.model if p == "cerebras" else llm._groq_model for p in providers
        }, "budget_ms": budget_ms, "retrieval_mode": index.mode,
        "provider_max_completion_tokens": {
            p: llm.max_tokens if p == "cerebras" else SETTINGS.groq_max_tokens for p in providers
        },
        "rag_top_k": SETTINGS.rag_top_k, "rag_chunk_chars": SETTINGS.rag_chunk_chars,
        "rag_overlap_chars": SETTINGS.rag_overlap_chars,
        "contextual_hints_enabled": bool(SETTINGS.contextual_hints_enabled),
        "temperature": SETTINGS.llm_temperature, "history_mode": "fixed labelled history, not generated chain",
        "provider_order": "alternating by case when both selected",
        "dataset_origin": "fictional profile and documents; synthetic questions",
        "latency_scope": "text preparation + single provider attempt (not end-to-end voice)",
    }, "rows": rows}
    checkpoint(out, data)
    blocked = {}
    consecutive = Counter()
    next_request_at = {}
    try:
        for i, case in enumerate(cases):
            if all(p in blocked for p in providers):
                break
            group = rows[i*len(providers):(i+1)*len(providers)]
            try:
                payload, prep_ms, references, retrieval_ms = await prepare_case(llm, case, interpreter, budget_ms)
            except LLMError as exc:
                for row in group:
                    if row["provider"] in blocked:
                        row["error_type"] = blocked[row["provider"]]
                    else:
                        row.update(status="failed", error_type=exc.error_type, provider_attempt_started=False)
                checkpoint(out, data)
                continue
            for row in (group if i % 2 == 0 else reversed(group)):
                provider = row["provider"]
                if provider in blocked:
                    row["error_type"] = blocked[provider]
                    continue
                await asyncio.sleep(max(0., next_request_at.get(provider, 0.)-time.perf_counter()))
                await run_one(llm, row, payload, prep_ms, references, retrieval_ms, budget_ms)
                next_request_at[provider] = time.perf_counter()+delay
                error = row["error_type"]
                if row["status"] == "completed":
                    consecutive[provider] = 0
                else:
                    consecutive[provider] += 1
                    if error in {"rate_limit", "authentication", "invalid_request", "http_error"}:
                        # Respect quota/auth/config failures: stop calling this
                        # provider for the remainder of this evaluation.
                        blocked[provider] = f"provider_stopped_{error}"
                    elif consecutive[provider] >= 3:
                        blocked[provider] = "provider_stopped_after_3_failures"
                checkpoint(out, data)
                print(f"{row['case_id']:19} {provider:9} {row['status']:10} "
                      f"{row.get('eval_total_ms') or 0:8.1f} ms  {error or ''}", flush=True)
        for row in rows:
            if row["status"] == "not_run" and row["provider"] in blocked:
                row["error_type"] = blocked[row["provider"]]
    finally:
        checkpoint(out, data)
        write_review(out / "review.csv", rows)
    return data


def print_summary(data):
    for provider, summary in build_report(data)["providers"].items():
        s = summary["overall"]
        print(f"\n{provider}: {s['completed']}/{s['attempted']} attempted completions "
              f"({s['planned']} planned; {s['not_run']} not run)")
        print(f"Text-to-answer p50: {s['eval_total_p50_ms']} ms; p95: {s['eval_total_p95_ms']} ms")
        print(f"Within 3s among timed completions: {s['completed_within_3s']}/{s['timed_completed']}")
        print(f"Failed: {s['failures_by_type']}; not run: {s['not_run_by_reason']}")
    print("Factual accuracy and naturalness are UNSCORED until human review.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true", help="Allow real billable API calls with fictional data.")
    p.add_argument("--provider", choices=("cerebras", "groq", "both"), default="both")
    p.add_argument("--start", type=int, default=1, help="First case (1-based).")
    p.add_argument("--limit", type=int, help="Number of cases; required explicitly with --live.")
    p.add_argument("--budget-ms", type=int, default=SETTINGS.answer_budget_ms)
    p.add_argument("--delay", type=float, default=2.1, help="Minimum idle gap per provider after each request.")
    p.add_argument("--semantic", action="store_true", help="Enable existing local embedding index; may download model.")
    p.add_argument("--out", type=Path, help="New output directory (default under ignored recordings/).")
    args = p.parse_args()
    dataset, context = load_fixtures()
    if args.live and args.limit is None:
        p.error("--live requires an explicit --limit (start with 8).")
    limit = args.limit if args.limit is not None else 8
    if not (1 <= args.start <= 100 and 1 <= limit <= 100 and args.start + limit - 1 <= 100):
        p.error("Select a valid range within 100 cases.")
    if not (500 <= args.budget_ms <= 15000 and 1 <= args.delay <= 120):
        p.error("--budget-ms must be 500..15000 and --delay must be 1..120 seconds.")
    providers = ["cerebras", "groq"] if args.provider == "both" else [args.provider]
    cases = dataset["cases"][args.start-1:args.start-1+limit]
    print("Full dataset:", dict(Counter(c["category"] for c in dataset["cases"])))
    print("Selected cases:", len(cases), "| Providers:", ", ".join(providers))
    print(f"Maximum provider requests: {len(cases)*len(providers)} | Budget: {args.budget_ms} ms")
    if not args.live:
        print("DRY RUN: No network or model calls, no accuracy scores.")
        for c in cases:
            print(f"{c['id']:19} {c['question']}")
        return 0
    if getattr(__import__("app.config", fromlist=["Config"]).Config, "LLM_PROVIDER", None) != "cerebras":
        p.error("Use your existing Cerebras primary configuration for this comparison.")
    if "groq" in providers:
        from app.core.llm_failover import groq_key_configured
        if not groq_key_configured():
            p.error("GROQ_API_KEY is missing. Configure your own authorized key or select --provider cerebras.")
    out = args.out or Path("recordings") / ("answer_eval_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out.resolve()}", flush=True)
    print("Using your system prompt + configured answer policy and fixed fictional profile/documents. No microphone or meeting capture.", flush=True)
    async def execute():
        llm = LLMService()
        try:
            if "groq" in providers:
                llm.enable_groq_fallback()
            return await evaluate(llm, cases, providers, context, out=out,
                                  budget_ms=args.budget_ms, delay=args.delay, semantic=args.semantic)
        finally:
            await llm.close()
    try:
        data = asyncio.run(execute())
    except KeyboardInterrupt:
        print("Stopped. Completed rows are retained if evaluation started.", file=sys.stderr)
        return 130
    print_summary(data)
    print(f"Open {out / 'review.csv'} to grade answers. Review context: tests/fixtures/answer_eval_context.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
