
import sounddevice as sd

from app.config import Config


def test_microphone():

    device = sd.query_devices(
        Config.AUDIO_DEVICE,
        kind="input"
    )

    print("\nMicrophone Information")
    print("-" * 40)

    print("Device:", device["name"])
    print("Input channels:", device["max_input_channels"])
    print("Default sample rate:", device["default_samplerate"])

    print("\nTesting Audio Configuration")
    print("-" * 40)

    print("Input sample rate:", Config.INPUT_SAMPLE_RATE)
    print("Target sample rate:", Config.TARGET_SAMPLE_RATE)
    print("Channels:", Config.CHANNELS)
    print("Input block size:", Config.INPUT_BLOCK_SIZE)
    print("Target block size:", Config.TARGET_BLOCK_SIZE)

    try:

        sd.check_input_settings(
            device=Config.AUDIO_DEVICE,
            channels=Config.CHANNELS,
            samplerate=Config.INPUT_SAMPLE_RATE,
            dtype=Config.DTYPE
        )

        print("\nAudio configuration is supported.")

    except sd.PortAudioError as error:

        print("\nAudio configuration is not supported.")
        print("Error:", error)


if __name__ == "__main__":
    test_microphone()
