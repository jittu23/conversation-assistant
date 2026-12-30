# Phase 19 — Intelligent turn assembly and separate workspaces

Update for the existing Phase 18 Windows-local Streamlit Conversation
Assistant. This patch adds a conservative, bounded speech fragment assembler
between existing Flux/Nova alignment and the LLM orchestrator. It also splits
the UI into two selectable views in a single browser session. No new
dependencies, API keys, models, or changes to RAG, the LLM prompt or the audio
capture device.

## Installation (Windows CMD, existing activated virtual environment)

Stop Streamlit with Ctrl+C first.

```cmd
copy app\core\speech_to_text.py app\core\speech_to_text.py.phase18.bak
copy app\core\live_session.py app\core\live_session.py.phase18.bak
copy streamlit_app.py streamlit_app.py.phase18.bak
tar -xf "%USERPROFILE%\Downloads\phase19_turn_detection_ui.zip" -C .
python -m tests.test_turn_assembler
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

## New UI

- The default **Answers** workspace shows the latest completed answer in a
  wide reading panel. It has no live transcript, question text, or recognition
  diagnostics. Older completed answers are accessible under Previous answers.
  The last answer stays visible while the next is being generated.
- **Transcript** shows live speech, a pending fragment while waiting for a
  continuation, recognized turn history, recognition alternatives, retrieval
  references and estimated latency. Type or correct a question here.
- Audio source and consent are in the setup sidebar. Start/Stop and recording
  status stay visible in the shared main header. Switching views does not
  start another worker or audio stream. These are two views in the same
  browser tab, not two windows. No screen-capture exclusion or concealment.
- Review permitted documents and approved vocabulary hints, build the hybrid
  index if needed, confirm permission, then start a local practice session.

## Turn assembly behavior

1. Obvious complete questions go directly to the original orchestrator.
2. Clearly unfinished phrases such as "How many times" or "What is the
   difference between" receive a 450 ms continuation window after alignment.
3. If Deepgram reports the next speech beginning during/before that window,
   extend the hold up to a hard 2.5-second limit from the first buffered
   fragment. This is meant to allow speech to continue, not slow completed
   questions. The window never grows without bound.
4. Join related fragments and submit one assembled question, retaining
   the Flux/Nova hypotheses and using the last fragment's speech timestamp.
5. Submit a held phrase when the deadline expires, or before an independently
   phrased new question or typed input. Stopping the application cancels
   buffered speech. The current heuristic recognises only common English
   fragment patterns, not every semantic continuation.
6. Observe [TURN ASSEMBLER] Holding incomplete phrase / merged / timeout
   messages in the terminal. The Transcript workspace includes held/joined/
   timeout counts after the session. Existing intent detection and LLM
   recovery remain unchanged.

There is no deliberate wait for complete questions, but incomplete
utterances may be delayed or occasionally misclassified, long continuations
can exceed the hard limit, and independent questions can be misidentified.
The same 2–3 second end-to-end goal remains; not a guarantee. The phase 19
assembler applies to the Streamlit live session; the CLI main.py is not changed.

## Live smoke test

After selecting the Transcript view, speak:
- "What is RAG?" (normal complete question)
- "How many times" [short natural pause] "does the system retry failed reads?"
- "Can you explain me" [short pause] "that in simple terms?"
- "What is the difference between" [pause] "a list and a tuple in Python?"
- "Explain decorators in Python." (normal complete question)

Check for one [SPEAKER] entry for each joined question where timing permits,
and no additional wait for normal questions. Switch to Answers while the
session is active. The answer view should show only generated answers in
its main panel, and recognition should continue while switching views.
Compare estimated speech-end-to-result timings with the earlier baseline.
Use the same audio recording for a controlled test when possible.

Validation: 15 new offline tests passed, including a mocked live-session
integration. 63 existing regression tests passed, one earlier recording
replay was skipped because the WAV benchmark data was not available.
Mock Streamlit control-flow checks passed. Actual rendered UI, Windows
audio, Deepgram timing and latency remain to be verified on the laptop.
