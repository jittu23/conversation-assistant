# Phase 22 — Long-session reliability: speech recovery

For mock interviews and authorized conversational assistance. This is a reliability patch, not a certification that a real two-hour session will succeed.

## Changes
- A single session retains its orchestrator, LLM client, rolling conversation context, approved recognition vocabulary, resume/JD and knowledge index across speech reconnects.
- A transient primary speech connection failure, unexpected primary stream closure, or a stalled audio read now triggers bounded recovery. New epochs use new primary and optional secondary speech sockets, fresh audio capture and timestamp alignment. Confirmed queued final turns may finish dispatching before the interrupted epoch closes; unfinished fragments are discarded. No old audio is replayed.
- Audio capture is stopped between connection epochs; the chosen audio source is never silently switched to the microphone. A repeated device failure eventually stops the session. A device's driver must still release resources correctly.
- Retry delays default to 0.5, 1, 2 and 4 seconds, with a limit of 4 consecutive attempts and 12 attempts/session. After 60 seconds connected, the next interruption gets a new consecutive-retry allowance, subject to the total cap. These are backoff delays, not guarantees of time to recover. Socket connection/close timeouts and device startup add time. A network interruption can cause missed speech; ask the speaker to repeat it after recovery.
- Primary authorization, quota/credit rejection and invalid parameters are not retried by the recovery policy. Existing reviewed vocabulary negotiation is preserved. An unavailable Nova connection continues to use Flux, and Nova is attempted again on the next primary reconnect. Nova-only failures do not independently force a primary reconnect.
- The existing browser heartbeat and explicit consent remain required. Stop cancels recovery. Audio will not be silently captured while a browser session is abandoned; the existing watchdog requests stop on heartbeat timeout. Some device/socket shutdown time may still be needed.
- On the Transcript view a small session-health line shows elapsed time, answered/failed turns and successful reconnects. The Answers view stays uncluttered; interruption and recovery notices remain visible. Typed questions are accepted in the Transcript view during reconnect.
- No additional dependency, model, service, API credentials or background summarization call. Existing LLM retry/deadline logic stays unchanged. The displayed history and context remain bounded; this is not permanent full conversation memory.

## Installation (Phase 21 required)
Stop Streamlit with Ctrl+C. Run from your existing project root using your existing virtual environment. Review your Git status and save a checkpoint of any work you want to preserve. The ZIP contains only updated source files, tests and these instructions. Your .env, documents, recordings and credentials are not replaced.

```cmd
tar -xf "%USERPROFILE%\Downloads\phase22_session_recovery.zip" -C .
python -m tests.test_session_recovery
python -m tests.test_live_alignment
python -m tests.test_streamlit_bridge
python -m tests.test_turn_assembler
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

The automatic session supervisor runs in Streamlit, not in the standalone CLI main.py. The one-epoch speech service reports its own failures to callers. No new environment settings are required.

Optional .env settings (restart the application after changing):
```env
CA_SPEECH_RECONNECT_ATTEMPTS=4
CA_SPEECH_RECONNECT_TOTAL=12
CA_SPEECH_RECONNECT_BASE_MS=500
CA_SPEECH_RECONNECT_MAX_MS=4000
CA_AUDIO_STALL_MS=5000
```
Set both reconnect counts to 0 to disable automatic retry. The delay cap must be at least the base delay; the total cap must be at least the consecutive cap. The stall watchdog detects missing PCM data, not silence, and cannot reliably diagnose every driver or playback issue.

## Validation
Offline tests inject failures and cover bounded recovery, fatal statuses, cancellation, missing PCM, primary EOF, preservation of one orchestrator across epochs, a simulated 120-turn session and UI history bounds. No real device, live API call or actual two-hour wait is involved. The replay fixture from a local audio recording may be missing on another machine; its test is skipped rather than treated as successful audio validation.

### Real device test
Use a personal computer and a permitted mock conversation. Keep the browser page visibly active so its heartbeat runs. Load non-confidential test documents if desired. Try your usual microphone and separately the system audio source. Check that normal questions are processed. In a controlled test, turn off Wi-Fi for a few seconds and restore it; a connection failure may take longer than that to be detected. Expect Reconnecting if a primary failure is detected, then Listening after recovery, or an explicit error if exhausted. Repeat a question after recovery; previous completed answers should remain. Stop during a reconnect as a separate test. Do not carry out interruption tests during a real meeting.

### Endurance acceptance
Run authorized 30-, 60-, and 120-minute mock sessions, including pauses and mixed question lengths. Track:
- Expected, captured, missed, duplicate, skipped, answered and failed questions (compare against a manual ground-truth list; silent, skipped or missed turns are not successful answers).
- Estimated speech-end-to-complete-answer median and p95, fraction within 3 s, and unknown timestamps; browser display may lag terminal timing.
- Reconnect attempts, successful recoveries and questions missed during outages. Reconnection gap time is an estimate from failure detection/cleanup through recovery, not the true duration of lost speech.
- Task Manager CPU and RAM at regular intervals, audio queue drops, provider quota and billing, and whether Stop reliably releases the device.
- Test several separate sessions and real network variations before making any two-hour reliability claim. Proposed targets: no uncontrolled shutdown, no duplicate finalized turns, no runaway memory growth, at least 98% of answer-worthy turns correctly processed under stable network conditions, and at least 95% of timed successful answers within 3 seconds. Track recognition and factual answer accuracy separately. These are engineering targets, not measured results.

Remaining limitations: no automatic independent provider fallback for the LLM, no on-disk recovery if Python/Windows crashes, no full-session context summarizer, no automatic recovery on every possible driver error, and no guarantee of current provider availability or account credits. The existing LLM can still fail, render late, omit or hallucinate facts; verify important outputs.
