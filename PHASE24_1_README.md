# Phase 24.1 — Answer quality and latency calibration

A small, reversible patch for the existing Phase 23/24 conversation assistant,
intended for mock interviews, learning and explicitly authorized conversations.
It does not replace your existing system prompt, change audio, STT, RAG,
conversation memory, turn detection or Streamlit, or add any dependencies.

## Why this patch

The first eight-case Cerebras pilot completed every direct request in about
0.52–1.23 s of text-to-answer latency, but only 5/8 answers fully satisfied the
provisional review rubric. Both tested providers omitted coding complexity;
Cerebras omitted access control on a system-design question and added an
undocumented anecdotal detail in a behavioral answer. These are pilot findings,
not population-wide quality estimates. Groq also encountered HTTP 429.

- Append a short, general-purpose answer-quality policy at LLMService startup,
  after the user's existing prompt. It guides the same model call to cover
  algorithmic complexity, practical architecture/security, scenario diagnosis,
  truthful project/behavioral answers, and focused follow-ups. It is not a
  keyword classifier, answer bank, question-specific mapping, second LLM call,
  or automatic correctness verifier.
- Keep existing speech alternatives, retrieval and profile messages separate
  and unchanged. Preserve the existing no-response and clarification protocol.
  Healthy primary generation still uses one request; optional fallback still
  sends the same prepared messages only after recognized operational failure.
- Make the new policy independently reversible. The base prompt file remains
  untouched, and the existing evaluation tool now records base/effective prompt
  hashes and policy version, plus live timeout settings for traceability.
- Change the default primary attempt cap from 1200 to 1700 ms. Two successful
  direct pilot responses took about 1206 and 1233 ms, so a 1200 ms cap could
  prematurely abandon an otherwise usable answer. The new cap is a candidate
  configuration to test; it may leave less time for a secondary attempt.
  Retain the default 800 ms fallback reserve and 3000 ms total answer budget.

## Install (Phase 24 required)

Stop Streamlit. Review Git status and back up any local customizations to these
three existing code files before extraction:

```cmd
git status
copy app\core\llm_service.py app\core\llm_service.py.phase24.bak
copy app\runtime_settings.py app\runtime_settings.py.phase24.bak
copy tests\evaluate_answers.py tests\evaluate_answers.py.phase24.bak
tar -xf "%USERPROFILE%\Downloads\phase24_1_answer_quality.zip" -C .
```

The archive contains only the new policy, small updates to the existing LLM
service/runtime settings/evaluator, tests and this README. It does not include
.env, keys, system_prompt.txt, personal documents, recordings or test outputs.
Do not add local backups or private evaluation data to Git.

## Configuration

Existing explicit environment or .env settings take precedence over new
defaults. If you previously set the 1200 ms timeout, edit that one entry. Do not
replace your entire private .env or add duplicate entries. Recommended values:

```env
CA_ANSWER_POLICY_ENABLED=1
CA_LLM_PRIMARY_ATTEMPT_MS=1700
CA_LLM_FALLBACK_RESERVE_MS=800
CA_ANSWER_BUDGET_MS=3000
```

Restart Python/Streamlit after updating .env. Check effective non-secret values:

```cmd
python -c "from app.runtime_settings import SETTINGS as s; print('Quality policy:', s.answer_policy_enabled, '| Primary ms:', s.llm_primary_attempt_ms, '| Reserve ms:', s.llm_fallback_reserve_ms, '| Total ms:', s.answer_budget_ms)"
```

Expected: 1, 1700, 800, 3000. Existing settings remain customizable. The
primary cap is applied only when Groq is explicitly authorized, available, and
enough budget remains to reserve a meaningful secondary window. The actual
primary allowance is bounded by remaining time minus the reserve. The default
total budget begins at orchestrator submission, not physical speech end.
Preparation/cancellation overhead or slow providers can still miss the
end-to-end target. Do not treat the budget as a real-time guarantee.

For an opt-out or controlled comparison, set CA_ANSWER_POLICY_ENABLED=0. This
disables only the added policy, not the user's original prompt, STT, RAG or
other features. To restore prior timeout behavior as well, set
CA_LLM_PRIMARY_ATTEMPT_MS=1200. Restart. Existing authorization and quotas apply.

## Offline tests

```cmd
python -m tests.test_answer_quality
python -m tests.test_llm_failover
python -m tests.test_answer_eval
```

The first command has 14 tests: configuration, base prompt preservation,
versioned composition, no test-answer leakage, actual service initialization
with a mocked HTTP transport, unchanged no-response marker, same one-time
retrieval/messages on fallback, evaluation fingerprints, and deterministic
budget arithmetic. Other tests cover pre-existing mocked failure/cancellation
and evaluator behavior. No live provider requests, audio devices or keys.
The local host regression suite ran 176 tests: 175 passed and one was skipped
because recording data was missing. This is not a Windows/device or live quality
validation.

## Re-run the pilot BEFORE introducing additional changes

Keep the same model, lexical retrieval (do not add --semantic for this specific
comparison), temperature, budget and fictional inputs as the original pilot.
Close live sessions first so API quotas are not shared with the test.
The updated evaluator still runs direct provider attempts, **not** production
failover. It uses the actual composed prompt and the existing app client:

```cmd
python -m tests.evaluate_answers --live --provider cerebras --limit 8 --out recordings\phase24_1_retest
```

At most eight real provider calls using fictional data; quota/billing may apply.
The evaluator stops on the same quota/auth/config failures as Phase 24.
Use a new output directory if it already exists. The old pilot is unchanged.
Review the outputs against the existing rubric; compare full-rubric passes,
unsupported experience, content length, naturalness and text latency. Compare
the new base_system_prompt_sha256 with the old pilot's system_prompt_sha256
to confirm the same original prompt; the new effective hash should differ.

If the pilot improves, test on questions from the original fixture that were not
previously run. The next slice includes an undocumented production-outage
question, which should not lead to fabricated experience:

```cmd
python -m tests.evaluate_answers --live --provider cerebras --start 9 --limit 8 --out recordings\phase24_1_fresh
```

Additional small samples can cover a clarification (case 40) and no-response
(case 64); their output/action still needs review. The existing 100-case set is
a development dataset, not an independent held-out validation. Use newly
collected, consented representative evaluation examples before certifying
accuracy. Compare hybrid retrieval separately with --semantic once the prompt
comparison is complete. No second judging model is required.

The prompt adds some tokens; the improvement and effect on model latency must
be measured, not assumed. No generated code is executed by evaluation.

## Start the application

```cmd
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Test with a mock/authorized session. Confirm output accuracy, missing-context
handling, and provider diagnostics. Actual two-hour sessions, real STT
recognition and end-to-end timing still need controlled Windows tests.
