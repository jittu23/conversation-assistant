# Phase 20 — Generalization and configurable runtime
Base: Phase 19 (v0.19.0). Intended for mock interviews and conversations where AI assistance and transcription are authorized.

## Installation
Stop Streamlit. From the Windows project root, verify your working tree is clean with `git status`. Your Phase 19 checkpoint already exists. Optionally create `git switch -c phase20-generalization` to isolate the changes. Extract this ZIP at the project root so `app/runtime_settings.py` appears alongside `app/config.py`. No new dependency is needed (python-dotenv was already installed). Existing `.env`, config.py, model IDs, API keys, prompt, audio routing and UI layout are preserved. Do not replace your .env.

Run:
```cmd
python -m tests.test_generalization
python -m tests.test_speech_vocabulary
python -m tests.test_knowledge_index
python -m tests.test_turn_assembler
python -m tests.test_live_alignment
python -m tests.test_streamlit_bridge
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The tests in the ZIP are new offline tests. Earlier tests should remain in your repo. The host verification used the Phase 19 development copies with a mock microphone, provider calls mocked, and some original application modules represented by test stubs. It is not a live Windows integration certification.

## Audit findings and decisions
| Area | Finding | Phase 20 treatment |
|---|---|---|
| Speech vocabulary | Fixed list of example domain terms, selected only when present in source | Removed list; evidence-based local extraction |
| Speech transport | Flux & Nova-3 use different protocol schemas, fixed URLs and timing settings | Preserve models and endpoints intentionally; configurable timing |
| Alignment | Bounded soft/hard waits, word timing thresholds | Make waits configurable; retain alignment logic |
| Turn assembly | English grammatical cues including specific count nouns | Keep conservative Phase 19 heuristics unchanged; configurable waits |
| Retrieval | BM25, semantic threshold, passage size, overlap, top-k, context and timeout budgets | Move these tuning values into runtime settings; preserve resource caps, RRF logic and embedding model |
| LLM service | Fixed temperature, provider configured in existing Config | Configurable temperature, keep provider/auth/model unchanged |
| Orchestration | History size, retry count/delay, answer budget | Configurable; preserve defaults and error semantics |
| UI | Sample project/technical names in placeholder | Replace placeholder with generic instructions |
| Privacy | Review and consent, some contact/credential filters | Preserve opt-in and improve obvious line filters; not a complete secret detector |
| Other | Audio device, config, context manager, question detector, system prompt, full user repo | Existing local versions not independently audited; do not overwrite them |

No prewritten runtime answer or direct transcript substitution was added. Fixed grammar rules, stopwords, ranking weights, provider protocol names, memory and privacy limits are still intentional static logic. This is not a claim that the entire local Git repository contains no hardcoding. An actual transcription accuracy evaluation across domains is still needed.

## Local vocabulary extraction
The setup panel uses reviewed resume, role description, project notes, discussion topic, and indexed knowledge. It ranks explicit labels (e.g. Skills:, Methods:, Tools:), acronym expansions with matching initials, project labels, mixed case, acronyms, hyphenated terms, capitalized words in context, and repeated phrases. It uses no external model, no extra API call, and does not run on the live question path. Suggestions remain editable and sending them requires existing consent. Limits remain 24 terms, 400 encoded bytes (including separators), 48 characters per term, 260,000 source characters. Extraction is heuristic and English/ASCII-oriented: it can miss ordinary lowercase terms, uncommon punctuation and non-English names; it can suggest irrelevant proper names. Always review/remove private names or secrets. No guarantee of better word error rate without real speech tests.

## Optional .env settings (no edits needed)
All options are independent of the existing Config and use CA_ prefix. Without overrides the previous values remain unchanged. Restart Streamlit after modifying them. Invalid or incompatible values produce a startup error identifying the option, without echoing its value. Application bounds are not a promise that every provider will accept every override.

| Variable | Default | Unit |
|---|---:|---|
| CA_AUDIO_BATCH_MS | 80 | ms |
| CA_FLUX_EOT_THRESHOLD | 0.6 | score |
| CA_FLUX_EAGER_THRESHOLD | 0.4 | score |
| CA_FLUX_EOT_TIMEOUT_MS | 1500 | ms |
| CA_NOVA_ENDPOINTING_MS | 300 | ms |
| CA_ALIGNMENT_SOFT_MS | 300 | ms |
| CA_ALIGNMENT_HARD_MS | 500 | ms |
| CA_CONTINUATION_SOFT_MS | 450 | ms |
| CA_CONTINUATION_HARD_MS | 2500 | ms |
| CA_RAG_CHUNK_CHARS | 1200 | chars |
| CA_RAG_OVERLAP_CHARS | 180 | chars |
| CA_RAG_TOP_K | 4 | passages |
| CA_RAG_MAX_REFERENCE_CHARS | 4500 | chars |
| CA_RAG_DENSE_WAIT_MS | 200 | ms |
| CA_RAG_DENSE_THRESHOLD | 0.60 | score |
| CA_HISTORY_TURNS | 10 | exchanges |
| CA_ANSWER_BUDGET_MS | 3000 | ms, from orchestrator submission (not speech end) |
| CA_RETRY_COUNT | 1 | retries |
| CA_RETRY_DELAY_MS | 150 | ms |
| CA_LLM_TEMPERATURE | 0.3 | score |

Recommended: leave defaults intact for the first test. Rebuild the knowledge index after changes to RAG configuration. Do not try new models by substituting a string in the Flux or Nova socket code: protocol compatibility must be verified separately.

## Acceptance checks on your Windows laptop
1. Start with a fresh session with no context. Enable vocabulary: suggestions must be empty.
2. In Additional context or knowledge notes, supply authorized sample text such as:
   `Methods: froth flotation, enthalpy balance, comminution. Equipment uses Variable Frequency Drive (VFD).`
   Rebuild the index if using notes, enable/regenerate vocabulary, review. Try a different domain in a new session and confirm old domain terms do not carry over.
3. Ask practice questions from the selected domain, plus unrelated everyday questions; verify that the transcript is not automatically rewritten. Test a pause and a genuine follow-up.
4. Record a small fixed consented test set (e.g. 10–15 varied questions, with manually written reference transcripts), replay both versions with identical inputs, and compare word error rate, technical term accuracy, answer correctness, skip/missed question rate, and median/p95 estimated speech-end-to-result time. Include questions absent from the resume and JD. Check real hardware and cloud provider latency separately. A small test set is not enough to certify p95 or production performance.
5. For experience questions, verify that the answer uses only genuine candidate details, distinguishes hypothetical plans from past work, and never invents achievements.

The 2–3 second target remains a target, not a guarantee; the answer budget alone does not cover audio capture, finalization or UI polling.
