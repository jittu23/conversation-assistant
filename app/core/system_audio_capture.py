"""Windows default playback-device capture for authorized local sessions.

Same read/start/stop interface as AudioCapture; no extra STT connection.
WASAPI loopback may include all playback on the selected endpoint.
"""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
from scipy.signal import butter, sosfilt

from app.config import Config
from app.core.latency_tracker import CaptureTiming, estimate_capture_timing

logger = logging.getLogger(__name__)


class LoopbackError(RuntimeError):
    """Actionable system audio error."""


def _load_backend():
    if sys.platform != "win32":
        raise LoopbackError("System audio mode requires Windows WASAPI.")
    try:
        import pyaudiowpatch
    except ImportError as exc:
        raise LoopbackError(
            "Install PyAudioWPatch in your project virtual environment."
        ) from exc
    return pyaudiowpatch


class StreamingPCMResampler:
    """Stateful anti-alias filter + rational sample clock / interpolation.

    Native 44.1/48 kHz (and other supported rates) -> 16 kHz mono PCM.
    Carry the last filtered sample across blocks for fractional positions.
    The first returned offset may refer to the tail of the previous block.
    """
    def __init__(self, input_rate, target_rate):
        self.input_rate = int(input_rate)
        self.target_rate = int(target_rate)
        if not 0 < self.target_rate <= self.input_rate:
            raise ValueError("Unsupported playback sample rate")
        self.sos = butter(
            8, self.target_rate * 0.45, fs=self.input_rate, output="sos"
        )
        self.reset()

    def reset(self):
        self.state = np.zeros((self.sos.shape[0], 2))
        self.total_input = 0
        self.next_position = 0  # numerator, denominator = target rate
        self.previous_sample = None

    def convert(self, mono):
        if len(mono) == 0:
            return b"", 0.0
        filtered, self.state = sosfilt(
            self.sos, np.asarray(mono, dtype=np.float64), zi=self.state
        )
        start = self.total_input
        end = start + len(filtered) - 1
        positions = np.arange(
            self.next_position, end * self.target_rate + 1,
            self.input_rate, dtype=np.int64,
        )
        self.total_input += len(filtered)
        if len(positions) == 0:
            self.previous_sample = float(filtered[-1])
            return b"", 0.0

        offsets = (positions - start * self.target_rate) / self.target_rate
        if self.previous_sample is not None:
            samples = np.concatenate(([self.previous_sample], filtered))
            source_positions = np.arange(-1, len(filtered))
        else:
            samples = filtered
            source_positions = np.arange(len(filtered))
        converted = np.interp(offsets, source_positions, samples)
        self.next_position = int(positions[-1]) + self.input_rate
        self.previous_sample = float(filtered[-1])
        pcm = np.clip(np.rint(converted), -32768, 32767).astype("<i2")
        return pcm.tobytes(), float(offsets[0])


class SystemAudioCapture:
    """Capture the default WASAPI render endpoint, never the microphone."""

    def __init__(self):
        self.audio_queue = queue.Queue(maxsize=Config.AUDIO_QUEUE_SIZE)
        self.stream = None
        self._engine = None
        self._backend = None
        self._stopped = threading.Event()
        self._stopped.set()
        self._callback_error = None
        self._input_frames = 0
        self._expected_frame = None
        self._resampler = None
        self._silent_gap = False
        self._last_pcm_at = None
        self.dropped_chunks = 0
        self.audio_status = None
        self.last_chunk_timing = None
        self.device_name = None
        self.input_rate = None
        self.channels = None
        self.synthetic_silence_chunks = 0

    def start(self):
        if self.stream is not None:
            return
        self.audio_queue = queue.Queue(maxsize=Config.AUDIO_QUEUE_SIZE)
        self._backend = _load_backend()
        self._callback_error = None
        self._input_frames = 0
        self._expected_frame = None
        self._silent_gap = False
        self.dropped_chunks = 0
        self.audio_status = None
        self.synthetic_silence_chunks = 0
        self.last_chunk_timing = None

        try:
            self._engine = self._backend.PyAudio()
            device = self._engine.get_default_wasapi_loopback()
            if not device or not device.get("isLoopbackDevice"):
                raise LoopbackError("No default WASAPI playback loopback device was found.")
            self.input_rate = int(round(device["defaultSampleRate"]))
            self.channels = int(device["maxInputChannels"])
            if self.channels < 1:
                raise LoopbackError("The default playback device has no loopback input channels.")
            self.device_name = str(device["name"])
            self._resampler = StreamingPCMResampler(
                self.input_rate, Config.TARGET_SAMPLE_RATE
            )
            frames_per_buffer = max(1, self.input_rate // 50)  # about 20 ms
            self._stopped.clear()
            self._last_pcm_at = time.perf_counter()
            self.stream = self._engine.open(
                format=self._backend.paInt16,
                channels=self.channels,
                rate=self.input_rate,
                input=True,
                input_device_index=int(device["index"]),
                frames_per_buffer=frames_per_buffer,
                stream_callback=self._audio_callback,
                start=False,
            )
            self.stream.start_stream()
            logger.info(
                "System audio started | Device: %s | %d Hz | %d channels",
                self.device_name, self.input_rate, self.channels,
            )
        except Exception as exc:
            self.stop()
            if isinstance(exc, LoopbackError):
                raise
            raise LoopbackError(
                "Could not open the default Windows playback device. "
                "Check Windows sound output, then stop and restart listening."
            ) from exc

    def _audio_callback(self, in_data, frame_count, time_info, status_flags):
        backend = self._backend
        if self._stopped.is_set():
            return (None, backend.paComplete)
        try:
            # PyAudio supplies snake_case timing fields in a dictionary.
            clocks = SimpleNamespace(
                inputBufferAdcTime=(time_info or {}).get("input_buffer_adc_time"),
                currentTime=(time_info or {}).get("current_time"),
            )
            at = time.perf_counter()
            timing = estimate_capture_timing(at, clocks, frame_count, self.input_rate)
            timing = CaptureTiming(timing.first_sample_at, "loopback_" + timing.source)
            first_frame = self._input_frames
            self._input_frames += frame_count
            if status_flags:
                self.audio_status = status_flags

            # PyAudio's immutable bytes can safely be handed to the reader.
            # Never block the real-time callback.
            if not in_data or len(in_data) != frame_count * self.channels * 2:
                if frame_count:
                    self.dropped_chunks += 1
                return (None, backend.paContinue)
            try:
                self.audio_queue.put_nowait(
                    (in_data, frame_count, first_frame, timing, status_flags)
                )
            except queue.Full:
                self.dropped_chunks += 1
            return (None, backend.paContinue)
        except Exception as exc:
            self._callback_error = exc
            return (None, backend.paAbort)

    def read(self, timeout=1.0):
        if self._stopped.is_set():
            self.last_chunk_timing = None
            return None
        if self._callback_error is not None:
            raise LoopbackError("Windows system audio callback failed. Restart listening.") from self._callback_error

        # Do not wait longer than 100 ms when WASAPI has no playback packets.
        # Some loopback drivers stop emitting packets during silence.
        try:
            raw, frames, first_frame, timing, status = self.audio_queue.get(
                timeout=max(0.0, min(float(timeout), 0.1))
            )
        except queue.Empty:
            self.last_chunk_timing = None
            if self._stopped.is_set():
                return None
            if self._callback_error is not None:
                raise LoopbackError("Windows system audio callback failed. Restart listening.") from self._callback_error
            try:
                if self.stream is None or not self.stream.is_active():
                    raise LoopbackError("Playback capture stopped. Restart listening.")
            except LoopbackError:
                if self._stopped.is_set():
                    return None
                raise
            except Exception as exc:
                if self._stopped.is_set():
                    return None
                raise LoopbackError("Playback device is unavailable. Restart listening.") from exc
            now = time.perf_counter()
            # Supply bounded silence so the STT stream can recognize pauses
            # and stay alive. Synthetic samples have NO physical timestamp.
            elapsed = now - self._last_pcm_at
            if elapsed < 0.075:
                return None
            count = min(Config.TARGET_SAMPLE_RATE // 10,
                        int(elapsed * Config.TARGET_SAMPLE_RATE))
            self._last_pcm_at = now
            self._silent_gap = True
            self.synthetic_silence_chunks += 1
            return bytes(count * 2)

        if self._stopped.is_set():
            self.last_chunk_timing = None
            return None
        if (
            self._silent_gap or status
            or (self._expected_frame is not None and first_frame != self._expected_frame)
        ):
            self._resampler.reset()
        self._silent_gap = False
        self._expected_frame = first_frame + frames
        samples = np.frombuffer(raw, dtype="<i2").reshape(-1, self.channels)
        # Avoid integer overflow and clip only after conversion.
        mono = samples.mean(axis=1, dtype=np.float64)
        pcm, offset = self._resampler.convert(mono)
        self._last_pcm_at = time.perf_counter()
        self.last_chunk_timing = (
            CaptureTiming(timing.first_sample_at + offset / self.input_rate, timing.source)
            if pcm else None
        )
        return pcm or None

    def stop(self):
        self._stopped.set()
        stream, self.stream = self.stream, None
        engine, self._engine = self._engine, None
        if stream is not None:
            try:
                if stream.is_active():
                    stream.stop_stream()
            except Exception:
                logger.warning("Could not stop loopback stream cleanly", exc_info=True)
            finally:
                try:
                    stream.close()
                except Exception:
                    logger.warning("Could not close loopback stream cleanly", exc_info=True)
        if engine is not None:
            try:
                engine.terminate()
            except Exception:
                logger.warning("Could not release loopback engine cleanly", exc_info=True)
        if stream is not None:
            logger.info(
                "System audio stopped | Dropped chunks: %d | Silence chunks: %d",
                self.dropped_chunks, self.synthetic_silence_chunks,
            )
