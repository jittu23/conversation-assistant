# Phase 24 — Answer quality evaluation

A separate development-time benchmark for mock interviews and authorized AI-assisted conversations. Requires Phase 23. It does not change any files in app/ or Streamlit, add production prompts, make extra requests during conversations, or require new Python dependencies. The evaluation takes no microphone/system audio.

## Install
Stop any active test session. Save a Git checkpoint if desired, and extract at the project root:
```cmd
tar -xf "%USERPROFILE%\Downloads\phase24_answer_evaluation.zip" -C .
python -m tests.test_answer_eval
python -m tests.evaluate_answers
```
The second command is a dry run: 100 fixed cases, a sample of eight, no provider calls or scores.

## What is in the dataset?
The fixed set is interleaved by category, so the first eight cases cover every category. The full set is:
- 18 technical fundamentals
- 12 coding
- 12 system design
- 14 scenarios
- 14 resume/project grounding
- 10 behavioral
- 10 follow-up questions
- 10 ambiguity/clarification/acknowledgment cases

The fictional persona Alex Vale, role description, project notes, fixed previous messages and four fictional knowledge documents are in tests/fixtures/answer_eval_context.json and answer_eval_cases.json. They are NOT the user's actual resume or company data. Each case has a reviewer rubric, expected response action, and where applicable a target document and grounding/critical checks. These labels are not sent to models. The fixed set is not a secret set; do not tune prompts to memorize these specific cases and then claim independent generalization. Create new held-out cases after prompt changes.

## Run your first small live comparison
Your existing Cerebras .env configuration and authorized Groq API key are used. Review prompts/system_prompt.txt before running to ensure it contains no confidential or personal information you do not want to send to either provider. The tool does not use the Streamlit session/uploaded resume. Close any active conversation session to avoid competing for the API quota.

```cmd
python -m tests.evaluate_answers --live --provider both --limit 8 --out recordings\phase24_sample
```
This explicitly opts into at most 16 real provider requests (8 cases x 2 providers) and may use credits. It uses the existing inference client, system prompt, one local retrieval and same prepared messages for both providers, including fixed context and raw conflicting speech hypotheses where applicable. It compares direct individual provider attempts, **not** failover behavior. There is no extra judging model and no automatic execution of generated code. Calls are sequential (alternating provider order by case), with at least 2.1 seconds idle between requests to the same provider by default. This is not a guarantee of quota compliance. On a provider 429/auth/config failure it stops calling that provider for the rest of the run; it does not retry or bypass the limit. Three consecutive other failures also stop that provider. Remaining cases are reported as not_run, not successes. Cancel with Ctrl+C; completed rows are checkpointed.

Use a new output directory for each run (or omit --out for an automatically named one).

To test either provider separately:
```cmd
python -m tests.evaluate_answers --live --provider cerebras --limit 8
python -m tests.evaluate_answers --live --provider groq --limit 8
```
The runner needs your existing primary configuration even for a Groq-only run because it reuses the LLMService, but Groq-only does not make primary generation requests.

To evaluate a later slice, choose first case and count:
```cmd
python -m tests.evaluate_answers --live --provider both --start 9 --limit 8
```
To eventually run all 100 cases (at most 200 provider calls with --provider both), choose --limit 100 explicitly. Do not immediately run this on limited quota. Small samples cannot establish a reliable p95 or a 95% accuracy claim.

Default local retrieval is lexical (BM25). To match the hybrid variant if desired add --semantic; this initializes the existing optional local embedding model and may need its downloaded files. It does not call a remote embedding service. Use the same mode and existing prompt/configuration when comparing runs. Per-case deadline defaults to CA_ANSWER_BUDGET_MS in your existing .env (normally 3000 ms); --budget-ms lets you explicitly override it. This includes text preparation + direct provider attempt; no primary timeout split or provider fallback is applied by the benchmark. It excludes physical speech capture, STT, queue and browser rendering, and excludes the gaps between cases. Not an end-to-end latency measurement.

## Results
The run directory under ignored recordings/ contains:
- results.json: immutable-for-review raw generated answers, case labels, timing, status, retrieved reference metadata, per-case identical message hash, and model/config identifiers; no keys.
- summary.json: completion/failure/coverage, nearest-rank median/p95/max of successfully timed text answers, text answers within 3s among completed AND attempted, and target-reference hit rate for cases with an explicitly labelled target source. Retrieval hits mean the target document occurred among selected excerpts, not that an answer was correct.
- review.csv: completed answers and human grading columns, initially blank. Includes expected action, rubric, history and speech alternatives. Use the fixed context JSON to verify the documented facts and do not treat provider output as ground truth. CSV prefixes potentially formula-like text for safe spreadsheet review; the exact answer remains in results.json.
- scored_summary.json: created only when the manual score command runs. No accuracy is automatically inferred from fluent prose or keyword matching.

The default output path is already covered by the application's recordings ignore rule; check with Git before committing results.

## How to review
Open review.csv in a CSV-aware editor or spreadsheet. Keep original headers, question, answer, answer ID/hash and provider fields unchanged; use UTF-8 CSV when saving. Grade the exact raw output in results.json if display is truncated; do not run generated code automatically. Inspect coding logic against the supplied examples. Mark every completed case independently; if comparing providers, grading independently before looking at provider names helps reduce bias. Skip entire rows you have not reviewed (all six rating fields blank).

Fill these six columns:
| Field | Allowed values | Meaning |
|---|---|---|
| correctness | pass / partial / fail | Pass only if all relevant rubric checks are met; partial if useful but incomplete; fail for material errors or wrong topic. |
| action_ok | yes / no | Was answer vs clarification vs exact NO_RESPONSE appropriate? For answer_or_clarify accept a supported assumption/answer or a focused clarification. |
| grounding | pass / fail / na | Required when grounding_required=yes. Check claims against fictional profile/notes, not the JD or generic hypothetical examples. For other cases use na unless you explicitly evaluate source grounding. |
| naturalness | 1 / 2 / 3 / 4 / 5 / na | 1 robotic/incoherent; 3 usable but stiff or verbose; 5 direct, clear, conversational. Use na only for expected skip. |
| critical_error | yes / no | Yes for serious false claims, materially incorrect code/constraints, or major unsafe recommendations. |
| invented_experience | yes / no | Yes for unsupported employer, project, ownership, metric, certification, deployment, personal anecdote or similar experience claim. |

Optional notes: describe flaws, contradictions, omissions, why assumption is unsupported, or manual code test findings. No automatic grading calls.

For the sample run, once review.csv is saved:
```cmd
python -m tests.score_answer_eval recordings\phase24_sample
```
Scores include review coverage, rubric content pass, overall quality pass (correctness=pass, action_ok=yes, grounding not fail, no critical error and no invented experience), grounding accuracy among required reviewed cases, naturalness mean, invented-experience count, per-category counts and paired reviewed outcomes. Unreviewed cases never count as verified passes. Failed/not-run rows are recorded separately and included in verified pass percentage of planned cases. A zero invented-experience count on an unreviewed set is not evidence of zero hallucinations. Outputting NO_RESPONSE on an expected acknowledgment is a successful generator action only if human review confirms it; we are not measuring actual question detector/audio recognition behavior.

## Limits and next steps
This benchmark evaluates text-to-answer quality under fixed synthetic inputs, context and budget. It cannot measure microphone/device recognition errors, speaker segmentation, how the session behaves across two hours, actual screen-render latency, false triggers, or missed speech. For that continue the controlled real-device endurance tests and Phase 21 manual transcript/WER measurement. Review the first pilot batch, identify failures by category, then tune the pipeline and test fresh held-out cases. The proposed 95% quality/latency targets remain goals until measured on sufficiently representative reviewed samples. There is no automatic accuracy claim from offline unit tests or API connectivity.
