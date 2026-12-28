
from app.core.context_manager import ContextManager


def main():

    context = ContextManager(max_turns=2)

    context.add_exchange(
        "What is RAG?",
        "Retrieval-Augmented Generation."
    )

    context.add_exchange(
        "Give me an example.",
        "A chatbot retrieving company documents."
    )

    assert context.get_turn_count() == 2

    print("Conversation history:")
    print(context.get_history())

    print("\nLast exchange:")
    print(context.get_last_exchange())

    context.add_exchange(
        "What is compound interest?",
        "Interest calculated on accumulated interest."
    )

    assert context.get_turn_count() == 2

    assert context.get_history()[0]["content"] == (
        "Give me an example."
    )

    print("\nHistory limit test: PASSED")

    context.clear()

    assert context.get_turn_count() == 0
    assert context.get_history() == []

    print("Clear history test: PASSED")

    print("\nAll context manager tests passed.")


if __name__ == "__main__":
    main()
