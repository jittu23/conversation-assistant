import logging
import queue
import time

import numpy as np
import sounddevice as sd

from scipy.signal import sosfilt, butter
from app.config import Config
from app.core.latency_tracker import CaptureTiming, estimate_capture_timing


logger = logging.getLogger(__name__)


class AudioCapture:

    def __init__(self):

        self.audio_queue = queue.Queue(
            maxsize=Config.AUDIO_QUEUE_SIZE
        )

        self.stream = None
        self.dropped_chunks = 0
        self.audio_status = None

        # Validate resampling ratio
        if Config.INPUT_SAMPLE_RATE % Config.TARGET_SAMPLE_RATE:
            raise ValueError("Unsupported resampling ratio")

        self.ratio = (
            Config.INPUT_SAMPLE_RATE
            // Config.TARGET_SAMPLE_RATE
        )

        # Anti-aliasing filter
        self.sos = butter(
            8,
            Config.TARGET_SAMPLE_RATE * 0.45,
            fs=Config.INPUT_SAMPLE_RATE,
            output="sos"
        )

        # Preserve filter state between audio chunks
        self.filter_state = np.zeros(
            (self.sos.shape[0], 2)
        )

        self.sample_offset = 0
        self.last_chunk_timing = None

    def _audio_callback(
        self,
        indata,
        frames,
        time_info,
        status
    ):

        callback_at = time.perf_counter()
        timing = estimate_capture_timing(
            callback_at, time_info, frames, Config.INPUT_SAMPLE_RATE
        )

        if status:
            self.audio_status = status

        # Copy audio because callback memory is reused
        audio_data = indata.copy()

        try:
            self.audio_queue.put_nowait((audio_data, timing))

        except queue.Full:

            self.dropped_chunks += 1

    def start(self):

        if self.stream is not None:
            return

        # A new stream has a new audio-relative clock. Do not reuse old audio.
        self.audio_queue = queue.Queue(maxsize=Config.AUDIO_QUEUE_SIZE)
        self.filter_state.fill(0)
        self.sample_offset = 0
        self.last_chunk_timing = None
        self.dropped_chunks = 0
        self.audio_status = None

        self.stream = sd.InputStream(
            device=Config.AUDIO_DEVICE,
            samplerate=Config.INPUT_SAMPLE_RATE,
            channels=Config.CHANNELS,
            dtype=Config.DTYPE,
            blocksize=Config.INPUT_BLOCK_SIZE,
            callback=self._audio_callback
        )

        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            self.stream = None
            raise

        logger.info("Audio capture started")

    def read(self, timeout=1.0):

        try:

            audio_data, timing = self.audio_queue.get(
                timeout=timeout
            )

        except queue.Empty:

            self.last_chunk_timing = None
            return None

        # Convert mono audio into a one-dimensional array
        audio_data = audio_data.reshape(-1)

        # Apply anti-aliasing filter
        filtered_audio, self.filter_state = sosfilt(
            self.sos,
            audio_data.astype(np.float64),
            zi=self.filter_state
        )

        # Downsample while preserving sample alignment
        # Timestamp the first retained sample, including resampling phase.
        first_offset = self.sample_offset
        resampled_audio = filtered_audio[
            first_offset::self.ratio
        ]

        self.sample_offset = (
            self.sample_offset - len(filtered_audio)
        ) % self.ratio

        # Convert back to 16-bit PCM
        resampled_audio = np.clip(
            np.rint(resampled_audio),
            -32768,
            32767
        ).astype("<i2")

        self.last_chunk_timing = CaptureTiming(
            timing.first_sample_at + first_offset / Config.INPUT_SAMPLE_RATE,
            timing.source,
        )
        return resampled_audio.tobytes()

    def stop(self):

        if self.stream is not None:

            try:
                self.stream.stop()
            finally:
                self.stream.close()
                self.stream = None

            logger.info("Audio capture stopped")
