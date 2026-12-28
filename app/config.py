
import os

from dotenv import load_dotenv


load_dotenv()


class Config:

    # LLM Provider
    LLM_PROVIDER = os.getenv(
        "LLM_PROVIDER", "azure_openai"
    ).strip().lower()

    # Deepgram
    DEEPGRAM_API_KEY = os.getenv(
        "DEEPGRAM_API_KEY", ""
    )

    # Cerebras
    CEREBRAS_API_KEY = os.getenv(
        "CEREBRAS_API_KEY", ""
    )

    CEREBRAS_BASE_URL = (
        "https://api.cerebras.ai/v1"
    )

    CEREBRAS_MODEL = os.getenv(
        "CEREBRAS_MODEL", "gpt-oss-120b"
    )

    CEREBRAS_MAX_TOKENS = int(
        os.getenv("CEREBRAS_MAX_TOKENS", "1024")
    )

    # Azure OpenAI
    AZURE_OPENAI_ENDPOINT = os.getenv(
        "AZURE_OPENAI_ENDPOINT", ""
    ).strip().rstrip("/")

    AZURE_OPENAI_API_KEY = os.getenv(
        "AZURE_OPENAI_API_KEY", ""
    )

    AZURE_OPENAI_DEPLOYMENT = os.getenv(
        "AZURE_OPENAI_DEPLOYMENT", "gpt-4o"
    )

    AZURE_OPENAI_API_VERSION = os.getenv(
        "AZURE_OPENAI_API_VERSION",
        "2024-05-01-preview"
    )

    AZURE_OPENAI_MAX_TOKENS = int(
        os.getenv("AZURE_OPENAI_MAX_TOKENS", "1024")
    )

    # Common LLM Configuration
    LLM_TIMEOUT = 30.0

    # Audio Configuration
    AUDIO_DEVICE = int(
        os.getenv("AUDIO_DEVICE", "9")
    )

    INPUT_SAMPLE_RATE = int(
        os.getenv("INPUT_SAMPLE_RATE", "48000")
    )

    TARGET_SAMPLE_RATE = int(
        os.getenv("TARGET_SAMPLE_RATE", "16000")
    )

    CHANNELS = int(
        os.getenv("AUDIO_CHANNELS", "1")
    )

    CHUNK_MS = int(
        os.getenv("AUDIO_CHUNK_MS", "20")
    )

    DTYPE = "int16"

    INPUT_BLOCK_SIZE = (
        INPUT_SAMPLE_RATE * CHUNK_MS // 1000
    )

    TARGET_BLOCK_SIZE = (
        TARGET_SAMPLE_RATE * CHUNK_MS // 1000
    )

    AUDIO_QUEUE_SIZE = 100

    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
