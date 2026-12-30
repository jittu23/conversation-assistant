"""Offline verification of the Phase 24 dataset, statistics and runner."""
import asyncio
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

import httpx

from app.core.llm_service import LLMService
from app.core.contextual_interpretation import ContextualInterpreter
from app.core.knowledge_index import KnowledgeDocument, KnowledgeIndex
from app.core.session_profile import SessionProfile
from tests.answer_eval_common import (
    load_fixtures, digest, csv_safe, write_review, technical_summary, REVIEW_FIELDS,
)
from tests.evaluate_answers import case_input, evaluate, prepare_case, initial_rows
from tests.score_answer_eval import read_reviews, quality_summary, make_report


def sse(answer="TEST answer (not a model quality result)"):
    return httpx.Response(200, text="data: "+json.dumps({
        "choices": [{"delta": {"content": answer}, "finish_reason": "stop"}]
    })+"\n\ndata: [DONE]\n\n")


def reviewed_row(case, provider="cerebras", answer="synthetic test only", status="completed", latency=450):
    row = initial_rows([case], [provider])[0]
    row.update(model="mock", status=status, error_type=None, answer=answer, answer_sha256=digest(answer),
               eval_total_ms=latency, eval_first_content_ms=300, retrieved_sources=[])
    return row


class DatasetTests(unittest.TestCase):
    def test_dataset_100_unique_and_balanced_sample(self):
        data, context = load_fixtures()
        self.assertEqual(len(data["cases"]), 100)
        self.assertEqual(len({c["id"] for c in data["cases"]}), 100)
        self.assertEqual(len({c["category"] for c in data["cases"][:8]}), 8)
        self.assertIn("FICTIONAL", context["profile"]["resume"])

    def test_skip_and_clarification_are_included(self):
        data, _ = load_fixtures()
        self.assertGreaterEqual(sum(c["expected_action"] == "skip" for c in data["cases"]), 3)
        self.assertGreaterEqual(sum(c["expected_action"] == "clarify" for c in data["cases"]), 3)
        self.assertTrue(any(c.get("retrieval_target") for c in data["cases"]))

    def test_transcript_envelope_preserves_raw_alternatives(self):
        data, ctx = load_fixtures()
        case = next(c for c in data["cases"] if c["id"] == "ambiguity-01")
        envelope = json.loads(case_input(case, ContextualInterpreter(ctx["reviewed_terms"])))
        self.assertEqual(envelope["flux_transcript"], case["hypotheses"]["flux"])
        self.assertEqual(envelope["nova_transcript"], case["hypotheses"]["nova"])
        self.assertEqual(envelope["selected_transcript"], case["question"])
        self.assertNotIn("criteria", envelope)

    def test_csv_formula_injection_guard(self):
        for dangerous in ("=SUM(A1:A2)", " +1", "\t=cmd", "@value", "-1+2"):
            self.assertTrue(csv_safe(dangerous).startswith("'"))
        self.assertEqual(csv_safe("ordinary response"), "ordinary response")


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.data, self.context = load_fixtures()
        self.requests = []
        llm = self.llm = LLMService.__new__(LLMService)
        llm.system_prompt = "Synthetic evaluation system prompt"
        llm.provider, llm.model, llm.max_tokens = "cerebras", "mock-primary", 4096
        llm.url, llm.params = "https://example.test/chat/completions", {}
        llm._groq_model = "openai/gpt-oss-120b"
        llm.knowledge_index = llm.session_profile = None
        self.primary = lambda req: sse()
        self.groq = lambda req: sse()
        def first(req):
            self.requests.append(("cerebras", json.loads(req.content)))
            return self.primary(req)
        def second(req):
            self.requests.append(("groq", json.loads(req.content)))
            return self.groq(req)
        llm.client = httpx.AsyncClient(transport=httpx.MockTransport(first))
        llm._groq_client = httpx.AsyncClient(transport=httpx.MockTransport(second))
        llm.reset_metrics()
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    async def asyncTearDown(self):
        await self.llm.close()
        self.tmp.cleanup()

    async def test_same_messages_single_retrieval_no_label_leak(self):
        original = next(c for c in self.data["cases"] if c["id"] == "resume-06")
        case = dict(original, criteria=["SECRET_RUBRIC_SENTINEL", "another criterion"])
        data = await evaluate(self.llm, [case], ["cerebras","groq"], self.context,
                              out=self.out, budget_ms=2000, delay=0.)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[0][1]["messages"], self.requests[1][1]["messages"])
        self.assertNotIn("SECRET_RUBRIC_SENTINEL", json.dumps(self.requests))
        self.assertEqual(len({r["prompt_sha256"] for r in data["rows"]}), 1)
        self.assertTrue(all(r["status"] == "completed" for r in data["rows"]))
        self.assertTrue(all(r["target_retrieved"] for r in data["rows"]))
        self.assertTrue(all(r["eval_total_ms"] >= r["prep_ms"] for r in data["rows"]))
        self.assertTrue((self.out/"results.json").exists())
        self.assertTrue((self.out/"review.csv").exists())
        self.assertEqual(read_reviews(self.out/"review.csv", data["rows"]), {})

    async def test_prepare_uses_retrieval_once(self):
        self.llm.set_session_profile(SessionProfile(**self.context["profile"]))
        index=KnowledgeIndex([KnowledgeDocument(**d) for d in self.context["documents"]])
        index.retrieve = AsyncMock(wraps=index.retrieve)
        self.llm.set_knowledge_index(index)
        await prepare_case(self.llm, self.data["cases"][0], ContextualInterpreter(), 2000)
        self.assertEqual(index.retrieve.await_count, 1)

    async def test_rate_limit_stops_primary_but_other_provider_runs(self):
        self.primary = lambda req: httpx.Response(429, headers={"Retry-After":"60"})
        data = await evaluate(self.llm, self.data["cases"][:3], ["cerebras","groq"], self.context,
                              out=self.out, budget_ms=2000, delay=0.)
        routes = [p for p, _ in self.requests]
        self.assertEqual(routes.count("cerebras"), 1)
        self.assertEqual(routes.count("groq"), 3)
        primary = technical_summary([r for r in data["rows"] if r["provider"] == "cerebras"])
        self.assertEqual(primary["planned"], 3)
        self.assertEqual(primary["failed"], 1)
        self.assertEqual(primary["not_run"], 2)
        self.assertEqual(primary["completion_rate_planned_pct"], 0.)
        self.assertIsNone(primary["eval_total_p95_ms"])

    async def test_provider_specific_runs_no_failover(self):
        self.primary = lambda req: httpx.Response(503)
        data = await evaluate(self.llm, self.data["cases"][:1], ["cerebras"], self.context,
                              out=self.out, budget_ms=2000, delay=0.)
        self.assertEqual([p for p, _ in self.requests], ["cerebras"])
        self.assertEqual(data["rows"][0]["status"], "failed")


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/"review.csv"
        data,_ = load_fixtures()
        self.case = next(c for c in data["cases"] if c["category"]=="resume")
        self.passgrade = {"correctness":"pass","action_ok":"yes","grounding":"pass",
                          "naturalness":"4","critical_error":"no","invented_experience":"no"}

    def tearDown(self):
        self.tmp.cleanup()

    def update_review(self, rows, grades):
        write_review(self.path, rows)
        with self.path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            fields=reader.fieldnames
            csvrows=list(reader)
        for row in csvrows:
            row.update(grades.get((row["case_id"],row["provider"]),{}))
        with self.path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(csvrows)

    def test_unreviewed_and_failed_are_not_verified_passes(self):
        rows=[reviewed_row(self.case), reviewed_row({**self.case,"id":"resume-other"}),
              reviewed_row({**self.case,"id":"resume-failed"},status="failed"),
              reviewed_row({**self.case,"id":"resume-not-run"},status="not_run")]
        self.update_review(rows,{(self.case["id"],"cerebras"):self.passgrade})
        reviews=read_reviews(self.path,rows)
        s=quality_summary(rows,reviews)
        self.assertEqual(s["reviewed_completed"],1)
        self.assertEqual(s["unreviewed_completed"],1)
        self.assertEqual(s["overall_quality_pass_pct_reviewed"],100.)
        self.assertEqual(s["verified_quality_pass_pct_planned"],25.)
        self.assertEqual(s["failed"],1)
        self.assertEqual(s["not_run"],1)

    def test_zero_reviewed_does_not_report_accuracy(self):
        rows=[reviewed_row(self.case)]
        self.update_review(rows,{})
        s=quality_summary(rows,read_reviews(self.path,rows))
        self.assertIsNone(s["overall_quality_pass_pct_reviewed"])
        self.assertEqual(s["reviewed_completed"],0)

    def test_invented_experience_not_a_pass_despite_fluent_review(self):
        rows=[reviewed_row(self.case)]
        grade={**self.passgrade,"invented_experience":"yes"}
        self.update_review(rows,{(self.case["id"],"cerebras"):grade})
        s=quality_summary(rows,read_reviews(self.path,rows))
        self.assertEqual(s["overall_quality_passes"],0)
        self.assertEqual(s["invented_experience_reviewed"],1)
        self.assertEqual(s["grounding_passes"],0)

    def test_incomplete_or_wrong_identity_grade_rejected(self):
        rows=[reviewed_row(self.case)]
        self.update_review(rows,{(self.case["id"],"cerebras"):{"correctness":"pass"}})
        with self.assertRaises(ValueError):
            read_reviews(self.path,rows)
        self.update_review(rows,{(self.case["id"],"cerebras"):{**self.passgrade,"answer_sha256":"not-the-answer"}})
        with self.assertRaises(ValueError):
            read_reviews(self.path,rows)
        self.update_review(rows,{(self.case["id"],"cerebras"):{**self.passgrade,"answer":"Edited answer"}})
        with self.assertRaises(ValueError):
            read_reviews(self.path,rows)

    def test_grounding_cannot_be_na_for_required_case(self):
        rows=[reviewed_row(self.case)]
        self.update_review(rows,{(self.case["id"],"cerebras"):{**self.passgrade,"grounding":"na"}})
        with self.assertRaises(ValueError):
            read_reviews(self.path,rows)

    def test_paired_review_counts_only_matching_graded_pairs(self):
        rows=[reviewed_row(self.case,"cerebras"),reviewed_row(self.case,"groq")]
        self.update_review(rows,{(self.case["id"],"cerebras"):self.passgrade,
                          (self.case["id"],"groq"):{**self.passgrade,"correctness":"fail"}})
        report=make_report({"metadata":{},"rows":rows},read_reviews(self.path,rows))
        self.assertEqual(report["paired_reviewed_comparison"]["only_cerebras_pass"],1)
        self.assertEqual(report["paired_reviewed_comparison"]["pairs"],1)

    def test_latency_denominator_and_quantile(self):
        rows=[reviewed_row(self.case,latency=500),reviewed_row(self.case,latency=3500),
              reviewed_row(self.case,status="failed",latency=4000)]
        result=technical_summary(rows)
        self.assertEqual(result["completed_within_3s"],1)
        self.assertEqual(result["within_3s_of_timed_completed_pct"],50.)
        self.assertEqual(result["within_3s_of_attempted_pct"],33.3)
        self.assertEqual(result["eval_total_p95_ms"],3500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
