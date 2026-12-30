"""Live Flux + Nova transcription with one microphone and one callback."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from contextlib import asynccontextmanager
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus
from app.core.speech_vocabulary import validate_terms
from app.core.speech_recovery import RecoverableSpeechError, transport_failure

from app.config import Config
from app.runtime_settings import SETTINGS
from app.core.audio_capture import AudioCapture
from app.core.transcript_aligner import TranscriptAligner
from app.core.latency_tracker import AudioTimeline, TurnTiming

logger = logging.getLogger(__name__)

BATCH_MS = SETTINGS.audio_batch_ms
NOVA_QUEUE_SIZE = 10
FLUX_TURN_QUEUE_SIZE = 64


def build_url(model, sample_rate, keyterms=()):
    params = {
        "model": model, "encoding": "linear16", "sample_rate": sample_rate,
    }
    if model == "flux-general-en":
        endpoint = "wss://api.deepgram.com/v2/listen"
        params.update({
            "eot_threshold": SETTINGS.flux_eot_threshold,
            "eager_eot_threshold": SETTINGS.flux_eager_threshold,
            "eot_timeout_ms": SETTINGS.flux_eot_timeout_ms,
        })
    elif model == "nova-3":
        endpoint = "wss://api.deepgram.com/v1/listen"
        params.update({
            "language": "en", "channels": 1,
            "interim_results": "true", "punctuate": "true",
            "smart_format": "true", "endpointing": SETTINGS.nova_endpointing_ms,
        })
    else:
        raise ValueError("Unsupported STT model")
    terms = validate_terms(keyterms)
    if terms:
        params["keyterm"] = terms
        # Redact supplied terms from Deepgram usage records, not from the
        # actual speech request. This is not a promise of zero retention.
        params["redact_usage"] = "true"
    return endpoint + "?" + urlencode(params, doseq=True)


def parse_flux(data, received_at):
    if data.get("type") != "TurnInfo":
        return None
    return {
        "event": data.get("event"),
        "received_at": received_at,
        "turn_index": data.get("turn_index"),
        "transcript": (data.get("transcript") or "").strip(),
        "confidence": data.get("end_of_turn_confidence"),
        "audio_start": data.get("audio_window_start"),
        "audio_end": data.get("audio_window_end"),
        "words": data.get("words") or [],
    }


def parse_nova(data, received_at):
    if data.get("type") != "Results":
        return None
    alternatives = (data.get("channel") or {}).get("alternatives") or []
    if not alternatives:
        return None
    best = alternatives[0]
    start, duration = data.get("start"), data.get("duration")
    end = start + duration if isinstance(start, (int, float)) and isinstance(duration, (int, float)) else None
    return {
        "received_at": received_at,
        "transcript": (best.get("transcript") or "").strip(),
        "is_final": bool(data.get("is_final")),
        "speech_final": bool(data.get("speech_final")),
        "confidence": best.get("confidence"),
        "audio_start": start,
        "audio_end": end,
        "words": best.get("words") or [],
    }


class SpeechToText:
    def __init__(self, audio_capture: AudioCapture, on_final_transcript=None,
                 *, on_timed_transcript=None, on_event=None, keyterms=()):
        self.audio_capture = audio_capture
        self.on_final_transcript = on_final_transcript
        self.on_timed_transcript = on_timed_transcript
        self.on_event = on_event
        self.keyterms = validate_terms(keyterms)
        self.url = build_url("flux-general-en", Config.TARGET_SAMPLE_RATE, self.keyterms)
        self.nova_url = build_url("nova-3", Config.TARGET_SAMPLE_RATE, self.keyterms)
        self._reset()

    def _emit(self, event_type, **fields):
        if self.on_event is not None:
            try:
                self.on_event({"type": event_type, **fields})
            except Exception:
                logger.exception("Speech event observer failed")

    def _reset(self):
        self.aligner = TranscriptAligner(soft_wait=SETTINGS.alignment_soft_ms / 1000,
                                         hard_wait=SETTINGS.alignment_hard_ms / 1000)
        self.audio_timeline = AudioTimeline(Config.TARGET_SAMPLE_RATE)
        self.nova_queue = asyncio.Queue(maxsize=NOVA_QUEUE_SIZE)
        self.turn_queue = asyncio.Queue(maxsize=FLUX_TURN_QUEUE_SIZE)
        self.nova_disabled = asyncio.Event()
        self.nova_task = None
        self.last_transcript = ""
        self.last_final_turn_index = None
        self.chunks_sent = 0
        self.bytes_sent = 0
        self.nova_chunks_sent = 0
        self.nova_bytes_sent = 0
        self.final_turns = 0
        self.submitted_turns = 0
        self.rejected_turns = 0
        self.alignment_sources = Counter()
        self.alignment_wait_total = 0.0
        self.alignment_wait_max = 0.0

    def disable_nova(self, reason):
        if not self.nova_disabled.is_set():
            self.nova_disabled.set()
            self.aligner.disable_nova()
            if reason == "session stopped":
                logger.info("Nova stream stopped")
            else:
                logger.warning("Nova disabled; continuing with Flux: %s", reason)
                self._emit("nova_status", available=False)

    async def send_audio(self, websocket):
        """Read PCM only once. A congested secondary cannot block Flux."""
        buffer = bytearray()
        batch_size = (Config.TARGET_SAMPLE_RATE * BATCH_MS // 1000) * 2
        last_pcm = time.monotonic()
        while True:
            try:
                chunk = await asyncio.to_thread(self.audio_capture.read, 0.1)
            except (ValueError, PermissionError):
                raise
            except Exception as exc:
                raise RecoverableSpeechError("audio_read_failed") from exc
            if not chunk:
                # Real mic silence still produces PCM and the loopback
                # driver synthesizes silence without physical timestamps.
                # A missing PCM stream is not a healthy muted conversation.
                if (time.monotonic() - last_pcm) * 1000 >= SETTINGS.audio_stall_ms:
                    raise RecoverableSpeechError("audio_stalled")
                continue
            last_pcm = time.monotonic()
            # Store PCM sample positions before either provider gets the audio.
            self.audio_timeline.append(
                len(chunk) // 2,
                getattr(self.audio_capture, "last_chunk_timing", None),
            )
            buffer.extend(chunk)
            while len(buffer) >= batch_size:
                payload = bytes(buffer[:batch_size])
                del buffer[:batch_size]
                # Enqueue the exact same audio without dropping individual
                # Nova frames. If its queue fills, stop Nova for this session.
                if not self.nova_disabled.is_set():
                    try:
                        self.nova_queue.put_nowait(payload)
                    except asyncio.QueueFull:
                        self.disable_nova("audio queue full")
                await websocket.send(payload)
                self.chunks_sent += 1
                self.bytes_sent += len(payload)

    async def _send_nova(self, websocket):
        while True:
            payload = await self.nova_queue.get()
            try:
                await websocket.send(payload)
                self.nova_chunks_sent += 1
                self.nova_bytes_sent += len(payload)
            finally:
                self.nova_queue.task_done()

    async def _receive_nova(self, websocket):
        async for message in websocket:
            received = time.perf_counter()
            data = json.loads(message)
            message_type = data.get("type")
            if message_type in ("Error", "FatalError"):
                raise RuntimeError(f"Nova error: {data}")
            if message_type == "Warning":
                logger.warning("Nova warning: %s", data)
            record = parse_nova(data, received)
            if record is not None:
                self.aligner.add_nova(record)

    async def _run_nova(self, websocket):
        """Supervise the optional secondary connection independently."""
        tasks = {
            asyncio.create_task(self._send_nova(websocket)),
            asyncio.create_task(self._receive_nova(websocket)),
            asyncio.create_task(self.nova_disabled.wait()),
        }
        reason = "connection ended"
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except asyncio.CancelledError:
            reason = "session stopped"
            raise
        except Exception as exc:
            reason = type(exc).__name__
            logger.warning("Nova stream failed: %s", exc)
        finally:
            # Wake an alignment currently awaiting Nova before closing the
            # socket, which may take longer than the per-turn deadline.
            self.disable_nova(reason)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            try:
                await websocket.close()
            except Exception:
                logger.debug("Nova close failed", exc_info=True)

    async def receive_transcription(self, websocket):
        """Read Flux continuously; alignment runs in a separate worker."""
        async for message in websocket:
            received = time.perf_counter()
            data = json.loads(message)
            message_type = data.get("type")
            if message_type == "Connected":
                logger.info("Deepgram Flux connection established")
                continue
            if message_type in ("Error", "FatalError"):
                if data.get("code") in ("NET-0001", "NET-0002") or data.get("err_code") in ("NET-0001", "NET-0002"):
                    raise RecoverableSpeechError("provider_idle_timeout")
                raise RuntimeError("Flux reported a fatal stream error; check provider status.")
            if message_type == "Warning":
                logger.warning("Flux warning: %s", data)
                continue
            turn = parse_flux(data, received)
            if turn is None:
                continue
            event, transcript = turn["event"], turn["transcript"]
            if event == "StartOfTurn":
                self.last_transcript = ""
                print("\n[START] Speaker started speaking", flush=True)
                self._emit("live", transcript="", stage="speaking", received_at=received)
            elif event == "Update":
                if transcript and transcript != self.last_transcript:
                    self.last_transcript = transcript
                    print(f"[LIVE] {transcript}", flush=True)
                    self._emit("live", transcript=transcript, stage="speaking", received_at=received)
            elif event == "EagerEndOfTurn" and transcript:
                print(f"\n[EAGER END] {transcript}", flush=True)
            elif event == "TurnResumed":
                print("[RESUMED] Speaker continued", flush=True)
            elif event == "EndOfTurn":
                self.last_transcript = ""
                if not transcript:
                    continue
                index = turn["turn_index"]
                # Flux sends ordered indices within a single connection.
                if isinstance(index, int) and isinstance(self.last_final_turn_index, int):
                    if index <= self.last_final_turn_index:
                        continue
                elif index is not None and index == self.last_final_turn_index:
                    continue
                if index is not None:
                    self.last_final_turn_index = index
                self.final_turns += 1
                word_end, estimate = self.audio_timeline.last_word_end(turn)
                turn["word_end_audio_seconds"] = word_end
                turn["speech_end_estimate"] = estimate
                print(f"\n[FLUX FINAL] {transcript}", flush=True)
                self._emit("live", transcript=transcript, stage="aligning", received_at=received)
                try:
                    self.turn_queue.put_nowait(turn)
                except asyncio.QueueFull:
                    raise RuntimeError("Flux turn queue full; stopping rather than losing turns")

    async def dispatch_turns(self):
        """One ordered dispatch per confirmed Flux turn; no second LLM call."""
        while True:
            turn = await self.turn_queue.get()
            try:
                aligned = await self.aligner.resolve(turn)
                elapsed = aligned.wait_seconds
                self.alignment_sources[aligned.source] += 1
                self.alignment_wait_total += elapsed
                self.alignment_wait_max = max(self.alignment_wait_max, elapsed)
                print(
                    f"[ALIGNED | {aligned.source} | {elapsed * 1000:.0f} ms] "
                    f"{aligned.transcript}",
                    flush=True,
                )
                self._emit(
                    "aligned", transcript=aligned.transcript,
                    source=aligned.source,
                )
                accepted = None
                if self.on_timed_transcript is not None:
                    estimate = turn.get("speech_end_estimate")
                    timing = TurnTiming(
                        speech_end_at=estimate.first_sample_at if estimate else None,
                        flux_final_at=turn["received_at"],
                        aligned_at=time.perf_counter(),
                        alignment_source=aligned.source,
                        clock_source=estimate.source if estimate else None,
                        word_end_audio_seconds=turn.get("word_end_audio_seconds"),
                        flux_transcript=turn["transcript"],
                        nova_transcript=(
                            aligned.transcript if aligned.source.startswith("nova_")
                            else None
                        ),
                    )
                    accepted = self.on_timed_transcript(aligned.transcript, timing)
                elif self.on_final_transcript is not None:
                    accepted = self.on_final_transcript(aligned.transcript)

                if accepted is not None:
                    if accepted:
                        self.submitted_turns += 1
                    else:
                        self.rejected_turns += 1
                        logger.warning("Final transcript rejected")
            finally:
                self.turn_queue.task_done()

    async def _open_socket(self, model, headers, **kwargs):
        url = self.url if model == "flux-general-en" else self.nova_url
        try:
            websocket = await connect(url, additional_headers=headers, **kwargs)
            count = len(self.keyterms)
        except InvalidStatus as exc:
            # Only retry a rejected parameter request at startup. Never
            # retry auth/quota failures or reconnect during live audio.
            if not self.keyterms or exc.response.status_code not in (400, 422):
                raise
            logger.warning("%s rejected vocabulary parameters; retrying without them", model)
            websocket = await connect(
                build_url(model, Config.TARGET_SAMPLE_RATE),
                additional_headers=headers, **kwargs,
            )
            count = 0
        logger.info("%s vocabulary hints in connection request: %d", model, count)
        self._emit("vocabulary_status", model=model, count=count)
        return websocket

    @asynccontextmanager
    async def _primary_socket(self, headers):
        websocket = await self._open_socket(
            "flux-general-en", headers, open_timeout=15,
            ping_interval=20, ping_timeout=20, close_timeout=5,
        )
        try:
            yield websocket
        finally:
            try:
                await websocket.close()
            except Exception:
                logger.warning("Primary socket close failed")

    async def run(self):
        try:
            await self._run_epoch()
        except RecoverableSpeechError:
            raise
        except Exception as exc:
            reason = transport_failure(exc)
            if reason is not None:
                raise RecoverableSpeechError(reason) from exc
            raise

    async def _run_epoch(self):
        if not Config.DEEPGRAM_API_KEY:
            raise ValueError("Deepgram API key is missing")
        self._reset()
        headers = {"Authorization": f"Token {Config.DEEPGRAM_API_KEY}"}
        logger.info("Connecting to Deepgram Flux...")
        async with self._primary_socket(headers) as flux_ws:
            # Connect both before the first PCM sample so their timestamps
            # describe the same audio timeline. No mid-session Nova reconnect.
            nova_ws = None
            tasks = set()
            try:
                try:
                    logger.info("Connecting to Deepgram Nova-3...")
                    nova_ws = await self._open_socket(
                        "nova-3", headers,
                        open_timeout=5, ping_interval=20, ping_timeout=20,
                        close_timeout=2,
                    )
                    self.nova_task = asyncio.create_task(self._run_nova(nova_ws))
                    logger.info("Deepgram Nova-3 connection established")
                    self._emit("nova_status", available=True)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.disable_nova(f"startup failure ({type(exc).__name__})")

                try:
                    self.audio_capture.start()
                except (ValueError, PermissionError):
                    raise
                except Exception as exc:
                    raise RecoverableSpeechError("audio_start_failed") from exc
                self._emit("listening")
                sender = asyncio.create_task(self.send_audio(flux_ws))
                receiver = asyncio.create_task(self.receive_transcription(flux_ws))
                dispatcher = asyncio.create_task(self.dispatch_turns())
                tasks = {sender, receiver, dispatcher}
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                # On a lost primary epoch, stop sending and receiving;
                # dispatch only already confirmed, queued final turns.
                # Never manufacture a final from partial words or replay old PCM.
                if (receiver in done or sender in done) and not dispatcher.done():
                    sender.cancel()
                    receiver.cancel()
                    self.disable_nova("primary epoch ended")
                    try:
                        await asyncio.wait_for(self.turn_queue.join(), timeout=0.7)
                    except asyncio.TimeoutError:
                        logger.warning("Pending alignment turns not drained on close")
                for task in done:
                    task.result()
                raise RecoverableSpeechError("primary_stream_ended")
            finally:
                for task in tasks:
                    task.cancel()
                if self.nova_task is not None:
                    self.nova_task.cancel()
                    tasks.add(self.nova_task)
                try:
                    await asyncio.gather(*tasks, return_exceptions=True)
                finally:
                    try:
                        self.audio_capture.stop()
                    except Exception as exc:
                        raise RuntimeError("Audio device did not release cleanly; restart the session.") from exc
                    finally:
                        if nova_ws is not None:
                            try:
                                await nova_ws.close()
                            except Exception:
                                logger.warning("Secondary socket close failed")
                        logger.info("Speech-to-text stopped")
