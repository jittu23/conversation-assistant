# Phase 18 — Contextual speech recognition vocabulary

This update requires the existing Phase 17 local RAG application. It changes
only speech vocabulary, WebSocket connection setup, the live-session bridge,
and the Streamlit settings. The existing hybrid RAG, LLM, prompt, audio source
and latency tracking are unchanged. No new packages or API keys are required.

## Install (Windows CMD, activated project environment)

Stop Streamlit first using Ctrl+C.

```cmd
copy app\core\speech_to_text.py app\core\speech_to_text.py.phase17.bak
copy app\core\live_session.py app\core\live_session.py.phase17.bak
copy streamlit_app.py streamlit_app.py.phase17.bak
tar -xf "%USERPROFILE%\Downloads\phase18_speech_accuracy.zip" -C .
python -m tests.test_speech_vocabulary
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

## Use

1. Load your permitted reference documents and build your hybrid knowledge index.
2. Open **Speech accuracy**, enable **Use speech vocabulary hints**.
3. Review the suggested terms. They are derived locally from the current
   resume, JD, project notes, topic and indexed knowledge chunks, using
   contextual terminology, distinctive mixed-case names and explicit
   labels such as "Project Name: Orchid AI Platform". Suggestions are
   heuristic, not complete entity recognition.
4. Edit them or add important missing terms, one per line. Remove personal
   names, credentials, and confidential terms. The selected words will be
   sent to both Deepgram endpoints as repeated keyterm query parameters.
   Do not include sensitive data. Deepgram usage-record redaction is
   requested, not guaranteed zero data retention.
5. Confirm permission and start. The status displays requested hint counts
   for each connected model. If a vocabulary parameter handshake is rejected
   with HTTP 400/422, the model attempts a plain connection before capture.
   An acceptance is not evidence that a hint was correctly recognized.
6. Stop before changing the vocabulary. Re-enable or regenerate suggestions
   after editing context as needed. There is no mid-stream update or forced
   transcript replacement.

We intentionally limit hints to 24 short terms and 400 UTF-8 bytes, well
within the documented keyterm budget for this use case. Non-ASCII terms
are not supported by this conservative first implementation. No LLM call
is made to derive terms, and no per-turn retrieval/model operation is added.

## Test accuracy and speed (controlled comparison)

Record yourself speaking a short fixed question list, with natural pauses,
using your existing recording test. Verify the original wording manually.
Use the same WAV playback twice through the Windows system audio source
or use microphone sessions for a quick less-controlled smoke test. Keep
the RAG index, profile, model, audio device, and recording identical.
Stop/restart the conversation between test runs.

Run A: Speech accuracy disabled.
Run B: Speech accuracy enabled with reviewed contextual hints.
Compare Flux/Nova/selected transcript and estimated result timing, not
only whether the LLM guessed the question correctly. Reference example:
- What is the Orchid AI Platform?
- What is the Redis cache TTL?
- How does LangGraph manage state?
- Explain cross-encoder reranking.
- What is LightGBM?
- Why is the sky blue? (unrelated control)
- What is a Python decorator? (generic control)

Use only terms actually relevant to the uploaded documents. Example
knowledge notes:
"Project Name: Orchid AI Platform. The fictional demo uses Redis,
PostgreSQL, LangGraph and cross-encoder reranking. LightGBM is covered
in separate technical notes."

Evaluate word error rate (substitutions + deletions + insertions divided
by reference word count), technical entity recognition rate, false
insertions of hinted terms in unrelated speech, and speech-end-to-answer
latency. Pilot with a few questions, then test several speakers and longer
recordings. Hints can improve rare terminology but may over-bias ordinary
speech. Keep them optional until a controlled test shows a net improvement.

## Validation and limits

11 new offline unit tests, 52 existing regression tests and host-only
mock UI checks passed. One recording-replay regression was skipped because
the user's recording was not present in the test environment. Actual
Deepgram calls and live audio on Windows must be tested on the laptop.
There is no measured WER improvement or end-to-end latency guarantee yet.
For practice and authorized AI-assisted conversations only.

Official API reference: https://developers.deepgram.com/docs/keyterm
