"""Opt-in LIVE check: sends one fictional prompt to Groq. No conversation/audio."""
import asyncio
import logging
import time

from app.core.llm_service import LLMService, LLMError
from app.core.llm_failover import groq_key_configured


async def main():
    if not groq_key_configured():
        print("GROQ_API_KEY is missing. Add your own key to .env and try again.")
        return 1
    llm = None
    try:
        llm = LLMService()
        llm.enable_groq_fallback()
        # Isolate the secondary provider for this specific diagnostic.
        # This is NOT used by the production UI or ordinary conversations.
        llm._primary_blocked_until = float("inf")
        llm.system_prompt = "This is a synthetic API connectivity test."
        started = time.perf_counter()
        result, _ = await llm.generate_with_failover(
            "Reply with the word READY.", [], budget=10.0,
        )
        elapsed = time.perf_counter() - started
        if llm.last_provider != "groq" or not result:
            print("No valid Groq answer received.")
            return 1
        print("Groq connection: SUCCESS")
        print("Model:", llm.last_model)
        print("HTTP status:", llm.last_status_code)
        print(f"Complete response time: {elapsed:.3f} seconds")
        print("Answer:", result)
        return 0
    except LLMError as error:
        print(f"Groq check failed: {error.error_type} (HTTP status: {error.status_code})")
        return 1
    except Exception as error:
        print(f"Configuration or connectivity failed ({type(error).__name__}). "
              "Check your own Cerebras/Groq keys and model configuration.")
        return 1
    finally:
        if llm is not None:
            await llm.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    raise SystemExit(asyncio.run(main()))
