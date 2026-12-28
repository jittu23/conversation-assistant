# Phase 15 — Windows playback audio

This is a local Streamlit update for mock interviews and authorized conversations.
It preserves microphone capture, the resume/JD upload fix, existing prompt, Deepgram
Flux + Nova-3, Cerebras, and end-to-end timing code.

Install in the existing Python 3.12 project's activated venv:

    python -m pip install PyAudioWPatch

Back up streamlit_app.py and app/core/live_session.py, then extract the archive
into the project root (no extra enclosing folder).

    python -m tests.test_system_audio
    python -m streamlit run streamlit_app.py --server.address 127.0.0.1

Select **System audio (Windows playback)**, confirm permission, and start.
Play a recording you made yourself, or another authorized speech sample,
on the Windows default playback device. Use headphones if desired. Stop after testing.
Select Microphone and confirm permission again to return to microphone mode.

Important:
- The system audio mode records the default Windows render endpoint's mix, not a
  particular meeting app or microphone. Notifications and unrelated playback can be captured.
  Close unrelated audio and use only permitted material.
- Set the desired speaker/headphones as the default Windows output before starting.
  If a program routes audio to a different output device, use Windows sound settings
  to route it to the selected default device. Stop and restart after device changes.
- Only one audio source at a time is supported. No simultaneous speaker/microphone mixing.
- The loopback adapter sends mono 16-bit PCM at the existing target rate; it retains
  native rate/channel configuration, continuous anti-alias filtering, and sample-clock
  conversion. Silent-gap padding has no physical capture timestamp.
- No saved audio files are created by this patch. As before, audio is sent to
  Deepgram and transcripts/reference context to Cerebras.
- If system audio fails, stop and select microphone mode explicitly. No silent fallback.
- Offline tests use simulated audio, devices, and a session worker. Real Windows
  hardware compatibility and browser latency must be validated on the target laptop.

Files changed:
- app/core/system_audio_capture.py (new)
- app/core/live_session.py
- streamlit_app.py
- tests/test_system_audio.py (new)

Do not overwrite .env, config.py, prompts or any unrelated project files.
