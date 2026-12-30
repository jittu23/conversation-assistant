"""Thread-safe local Streamlit bridge.

The asyncio worker owns all speech and LLM services. Streamlit never calls
those services directly or executes Streamlit APIs in the worker thread.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

from app.core.audio_capture import AudioCapture
from app.core.system_audio_capture import SystemAudioCapture, LoopbackError
from app.core.orchestrator import Orchestrator
from app.core.speech_to_text import SpeechToText
from app.core.session_profile import SessionProfile
from app.core.knowledge_index import KnowledgeIndex
from app.core.speech_vocabulary import validate_terms
from app.core.turn_assembler import TurnAssembler

logger = logging.getLogger(__name__)

# A single local audio session per Python server process. Held for the
# entire background session, including shutdown.
_MIC_LOCK = threading.Lock()


@contextmanager
def _windows_audio_com():
    """Initialize COM on the thread that creates and starts WASAPI audio."""
    if sys.platform != "win32":
        yield
        return

    import ctypes

    ole32 = ctypes.WinDLL("ole32")
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None

    # COINIT_MULTITHREADED. The result is an HRESULT, interpreted as unsigned
    # for comparison even though Windows returns a signed LONG.
    result = ole32.CoInitializeEx(None, 0) & 0xFFFFFFFF
    owns_initialization = result in (0, 1)  # S_OK or S_FALSE
    if result == 0x80010106:
        # Already initialized in another apartment model. Do not balance a
        # failed call or attempt to change the existing thread's apartment.
        logger.warning("Audio worker COM was already initialized in a different apartment")
    elif not owns_initialization:
        raise OSError(f"Windows audio COM initialization failed: 0x{result:08X}")

    try:
        yield
    finally:
        if owns_initialization:
            # Balance successful initialization on this same worker thread,
            # after the asyncio session has closed its audio streams.
            ole32.CoUninitialize()


class LiveSession:
    def __init__(self, heartbeat_timeout=30.0, history_limit=50):
        self._lock = threading.Lock()
        self._heartbeat_timeout = heartbeat_timeout
        self._history_limit = history_limit
        self._thread = None
        self._stop_requested = threading.Event()
        self._loop = None
        self._orchestrator = None
        self._assembler = None
        self._pending_transcript = ""
        self._status = "idle"
        self._live = ""
        self._stage = "idle"
        self._nova_available = None
        self._turns = OrderedDict()
        self._error = ""
        self._notice = ""
        self._last_heartbeat = time.monotonic()
        self._summary = {}
        self._profile = None
        self._knowledge_index = None
        self._audio_source = "microphone"
        self._keyterms = ()
        self._vocabulary_status = {}

    def snapshot(self, *, heartbeat=True):
        with self._lock:
            if heartbeat:
                self._last_heartbeat = time.monotonic()
            return {
                "status": self._status,
                "audio_source": self._audio_source,
                "live": self._live,
                "pending_transcript": self._pending_transcript,
                "stage": self._stage,
                "nova_available": self._nova_available,
                "vocabulary_status": dict(self._vocabulary_status),
                "turns": [dict(turn, retrieved_sources=[dict(r) for r in turn.get("retrieved_sources", [])]) for turn in self._turns.values()],
                "error": self._error,
                "notice": self._notice,
                "summary": dict(self._summary),
            }

    def start(self, profile: SessionProfile | None = None, *, audio_source="microphone", knowledge_index: KnowledgeIndex | None = None, keyterms=()):
        keyterms = validate_terms(keyterms)
        if audio_source not in ("microphone", "system"):
            raise ValueError("Unknown audio source")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            if not _MIC_LOCK.acquire(blocking=False):
                self._notice = (
                    "Another local session is active. Stop it or wait for "
                    "its disconnected-browser timeout."
                )
                return False
            self._stop_requested.clear()
            self._profile = profile
            self._knowledge_index = knowledge_index
            self._keyterms = keyterms
            self._vocabulary_status.clear()
            self._audio_source = audio_source
            self._turns.clear()
            self._summary.clear()
            self._live = ""
            self._pending_transcript = ""
            self._stage = "connecting"
            self._error = ""
            self._notice = ""
            self._nova_available = None
            self._last_heartbeat = time.monotonic()
            self._status = "starting"
            self._thread = threading.Thread(
                target=self._thread_main, name="conversation-session", daemon=True
            )
            try:
                self._thread.start()
            except Exception:
                _MIC_LOCK.release()
                self._status = "error"
                self._error = "Could not start the background worker."
                self._knowledge_index = None
                self._keyterms = ()
                return False
            return True

    def stop(self):
        with self._lock:
            if self._status in ("starting", "listening"):
                self._status = "stopping"
                self._stop_requested.set()
                return True
            return False

    def submit_text(self, text):
        text = text.strip()
        if not text or len(text) > 4000:
            return False
        with self._lock:
            if self._status != "listening" or self._loop is None:
                return False
            loop = self._loop
        try:
            loop.call_soon_threadsafe(self._submit_on_loop, text)
            return True
        except RuntimeError:
            return False

    def _submit_on_loop(self, text):
        # Runs on the same event loop as the orchestrator queue.
        with self._lock:
            orchestrator = self._orchestrator
            assembler = self._assembler
            listening = self._status == "listening"
        if listening and assembler is not None:
            assembler.flush()
        if not listening or orchestrator is None or not orchestrator.submit_turn(text):
            with self._lock:
                self._notice = "Typed question was not accepted. Try again."

    def _event(self, event):
        kind = event.get("type")
        with self._lock:
            if kind == "listening":
                if not self._stop_requested.is_set():
                    self._status = "listening"
                    self._stage = "waiting"
            elif kind == "turn_pending":
                self._pending_transcript = event.get("transcript", "")
            elif kind == "vocabulary_status":
                self._vocabulary_status[event["model"]] = event["count"]
            elif kind == "nova_status":
                self._nova_available = event.get("available")
            elif kind == "live":
                self._live = event.get("transcript", "")
                self._stage = event.get("stage", "speaking")
            elif kind == "aligned":
                self._live = event.get("transcript", "")
                self._stage = "aligned"
            elif kind == "turn_queued":
                key = event["turn_id"]
                self._turns[key] = {
                    "turn_id": key,
                    "transcript": event.get("transcript", ""),
                    "source": event.get("source", "unknown"),
                    "flux_transcript": event.get("flux_transcript"),
                    "nova_transcript": event.get("nova_transcript"),
                    "outcome": "queued",
                    "response": None,
                    "latency_ms": None,
                }
                while len(self._turns) > self._history_limit:
                    self._turns.popitem(last=False)
            elif kind in ("turn_processing", "turn_result"):
                turn = self._turns.get(event["turn_id"])
                if turn is not None:
                    if kind == "turn_processing":
                        turn["outcome"] = "thinking"
                        turn["transcript"] = event.get("transcript", turn["transcript"])
                    else:
                        turn.update({
                            "outcome": event.get("outcome", "failed"),
                            "response": event.get("response"),
                            "latency_ms": event.get("latency_ms"),
                            "request_elapsed_ms": event.get("request_elapsed_ms"),
                            "retrieved_sources": [dict(r) for r in event.get("retrieved_sources", [])],
                            "retrieval_ms": event.get("retrieval_ms"),
                        })

    async def _watchdog(self):
        while not self._stop_requested.is_set():
            with self._lock:
                elapsed = time.monotonic() - self._last_heartbeat
            if elapsed >= self._heartbeat_timeout:
                with self._lock:
                    self._notice = "Stopped because the browser stopped refreshing."
                    self._status = "stopping"
                self._stop_requested.set()
                break
            await asyncio.sleep(0.2)

    async def _run(self):
        audio = None
        orchestrator = None
        assembler = None
        tasks = set()
        try:
            with self._lock:
                self._loop = asyncio.get_running_loop()
            if self._stop_requested.is_set():
                return
            with self._lock:
                audio_source = self._audio_source
            audio = SystemAudioCapture() if audio_source == "system" else AudioCapture()
            orchestrator = Orchestrator(on_event=self._event)
            with self._lock:
                self._orchestrator = orchestrator
                profile = self._profile
                knowledge_index = self._knowledge_index
                keyterms = self._keyterms
            if profile is not None and profile.has_context:
                orchestrator.llm.set_session_profile(profile)
            if knowledge_index is not None:
                orchestrator.llm.set_knowledge_index(knowledge_index)
            assembler = TurnAssembler(orchestrator.submit_turn, on_event=self._event)
            with self._lock:
                self._assembler = assembler

            def speech_event(event):
                assembler.note_event(event)
                self._event(event)

            speech = SpeechToText(
                audio_capture=audio,
                on_timed_transcript=assembler.accept,
                on_event=speech_event,
                **({"keyterms": keyterms} if keyterms else {}),
            )
            await orchestrator.start()
            if self._stop_requested.is_set():
                return
            speech_task = asyncio.create_task(speech.run())
            watchdog = asyncio.create_task(self._watchdog())
            tasks = {speech_task, watchdog}
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            if assembler is not None:
                assembler.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                if audio is not None:
                    audio.stop()
            finally:
                if orchestrator is not None:
                    await orchestrator.stop()
                    with self._lock:
                        self._summary = orchestrator.latency.summary()
                        if assembler is not None:
                            self._summary.update(
                                held_fragments=assembler.held_count,
                                merged_fragments=assembler.merged_count,
                                fragment_timeouts=assembler.timeout_count,
                            )

    def _thread_main(self):
        failed = False
        try:
            with _windows_audio_com():
                asyncio.run(self._run())
        except Exception as exc:
            failed = True
            logger.exception("Conversation session failed")
            with self._lock:
                self._error = (
                    str(exc) if isinstance(exc, LoopbackError)
                    else f"Session failed ({type(exc).__name__}). See the terminal log."
                )
        finally:
            with self._lock:
                self._loop = None
                self._orchestrator = None
                self._assembler = None
                self._pending_transcript = ""
                self._profile = None
                self._knowledge_index = None
                self._keyterms = ()
                self._status = "error" if failed else "stopped"
                self._stage = "idle"
                self._live = ""
                for turn in self._turns.values():
                    if turn["outcome"] in ("queued", "thinking"):
                        turn["outcome"] = "cancelled"
            _MIC_LOCK.release()
