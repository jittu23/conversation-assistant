import time
import winsound
import numpy as np
from pathlib import Path

from app.core.system_audio_capture import SystemAudioCapture

audio = SystemAudioCapture()
recording = Path("recordings/audio_quality_test.wav").resolve()

if not recording.exists():
    raise FileNotFoundError(recording)

peak_rms = 0
active_chunks = 0

try:
    audio.start()

    print("Capture device:", audio.device_name)
    print("Playing recorded audio automatically...")

    winsound.PlaySound(
        str(recording),
        winsound.SND_FILENAME | winsound.SND_ASYNC
    )

    end = time.perf_counter() + 20

    while time.perf_counter() < end:
        chunk = audio.read(0.1)

        if chunk:
            samples = np.frombuffer(chunk, dtype="<i2")
            rms = float(
                np.sqrt(np.mean(samples.astype(float) ** 2))
            )

            peak_rms = max(peak_rms, rms)

            if rms > 50:
                active_chunks += 1

            print(
                f"RMS: {rms:.2f} | Peak: {peak_rms:.2f}",
                end="\r",
                flush=True
            )

finally:
    winsound.PlaySound(None, 0)
    audio.stop()

    print("\n\nPeak RMS:", peak_rms)
    print("Active chunks:", active_chunks)
    print("Dropped chunks:", audio.dropped_chunks)