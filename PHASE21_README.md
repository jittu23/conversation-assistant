# Phase 21 — Context-aware speech interpretation and measurement
For mock interviews and authorized AI-assisted conversations.

## What changed
This phase intentionally **does not rewrite speech-to-text output**. Previous logs show strong response times but several badly misrecognized technical phrases. We add a bounded advisory matcher that compares different same-turn Flux and Nova hypotheses with terms the user explicitly reviewed in the vocabulary panel. It matches localized conflicting spans with approximate spelling and consonant-shape similarity. Both variants must provide evidence. It adds at most two candidates to the existing question envelope, with matched spans and provenance. The existing LLM receives them in the same answer request; an extra system instruction identifies them as uncertain, not corrections.

No separate correction LLM, no new provider, no new package, no fixed mappings from misheard words to desired answers. No change to raw displayed transcript, conversation memory, RAG query variants, audio capture, timing or model. Hints are not treated as facts or stored in conversation history. Candidate terms can be reviewed under the Transcript workspace's collapsed Recognition details. If neither variant supports a proposed term, the typed question, a single available stream, matching variants, explicit number mismatches, or a timeout prevents safe matching, the old pipeline is used. The matcher cannot reliably recover extremely garbled terms (e.g. severely incorrect guesses in the Phase 20 log). The LLM must still ask clarification when needed. Agreement between recognizers is not proof of accuracy. Matching uses English orthography rather than audio/phoneme probabilities, so its scores are not calibrated confidence.

The user must opt in to vocabulary hints and review the list. The relevant approved terms are shared with the configured LLM only if matched. The consent note reflects this. Keep actual candidate experience separate from examples. No confidential reference text or recordings should be sent without permission.

## Installation
Stop Streamlit (Ctrl+C). Start from the Phase 20 branch. Review and commit your previous changes or create a backup first. This ZIP contains only updated files and new tests. Extract at the project root. Your existing .env, app/config.py, prompts and recordings are not replaced. No pip install required.

```cmd
tar -xf "%USERPROFILE%\Downloads\phase21_contextual_interpretation.zip" -C .
python -m tests.test_contextual_interpretation
python -m tests.test_generalization
python -m tests.test_session_profile
python -m tests.test_knowledge_index
python -m tests.test_live_alignment
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

## Optional settings
Defaults preserve Phase 20 latency configuration. In your existing .env, optionally use:
```env
CA_CONTEXTUAL_HINTS_ENABLED=1
CA_CONTEXTUAL_HINT_BUDGET_MS=20
```
Set CA_CONTEXTUAL_HINTS_ENABLED=0 to disable local suggestions without disabling STT vocabulary. Restart Streamlit. The time budget is a cooperative cutoff (not a real-time guarantee): partial searches are discarded on timeout; a single comparison can slightly overshoot. A bounded term list, short-turn limits and limited candidate windows prevent unbounded work. Provider latency is not controlled by this setting.

## Testing
New unit tests cover unseen names, unrelated topics, numeric mismatches, severe ambiguity, same-hypothesis agreement, absent terms, disabled mode, one answer request, raw memory preservation, approved terms delivery, snapshot isolation, WER calculation and term evaluation. Offline suite was tested with local development copies and mocked hardware/provider calls; one recording replay is skipped when the fixture is missing. Real Windows, microphone/system audio, provider acoustic behavior and browser timing must still be checked.

During a mock session, review terms from your own documents, enable hints, start talking. The terminal may show `[CONTEXT HINTS] 1 candidate(s) | ... ms` only for qualifying differences. No hint is expected on clean or identical recognition. The existence of a proposed term does not prove that it was said or that the final answer is correct.

## Offline transcription benchmark
Run the included **fictional** example:
```cmd
python -m tests.benchmark_transcription tests\fixtures\transcription_example.csv --vocabulary tests\fixtures\transcription_example_terms.txt
```
The example contains deliberate simulated errors, not recorded audio. It demonstrates the metric calculations only. The candidate matcher doesn't rewrite the transcripts, so WER will not improve simply because a suggestion was produced.

For real measurements, copy the empty template into the ignored recordings folder:
```cmd
if not exist recordings mkdir recordings
copy tests\fixtures\transcription_template.csv recordings\phase21_eval.csv
notepad recordings\phase21_eval.csv
```
Each CSV row is one real spoken turn, with these fields:
- reference: human-verified words actually spoken, typed after listening to the permitted recording
- flux: original Flux final for the same turn
- nova: aligned Nova hypothesis for the same turn (blank if missing)
- selected: displayed transcript for that turn (blank for missed turn)
- expected_terms: optional semicolon-separated exact terms that occur in the reference

Quote values containing commas, quotes or newlines using standard CSV rules. Use the Transcript workspace's recognition details and the original audio to label each turn; do not invent reference text by assuming the AI answer was right. To evaluate hints, save the exact approved list in `recordings\phase21_terms.txt`, one term per line, and run:
```cmd
python -m tests.benchmark_transcription recordings\phase21_eval.csv --vocabulary recordings\phase21_terms.txt
```
Without the vocabulary file, omit --vocabulary. Keep real audio, transcripts and reference labels out of Git.

Metrics: word error rate (normalized substitutions + insertions + deletions, divided by reference words); technical term recall (exact normalized word sequence matches among labelled terms); provider coverage (missing optional provider rows excluded, blank selected rows counted as deletions); advisory candidate occurrence in the reference. Punctuation/case normalization and @→at are for evaluation only. Compound terms split across multiple words can count as errors. Candidate occurrence is not evidence of correct interpretation or a verified LLM answer. Use a consented fixed audio set and score final answers independently for correctness, relevance, supported experience claims and uncertainty handling, with estimated speech-end-to-result timing separately. Compare Phase 20 and Phase 21 with identical audio and context, keeping question examples outside the training/development fixtures. A small set is a smoke test, not a reliable p95 or production guarantee.
