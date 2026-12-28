
import json

from app.core.context_manager import ContextManager


def main():

    print("=" * 60)
    print("Phase 8.2: Advanced Conversation Memory")
    print("=" * 60)

    context = ContextManager(max_turns=5)

    # Test 1: Store a successful conversation.

    turn1 = context.add_turn(
        "What is RAG?"
    )

    context.mark_answered(
        turn1,
        "RAG combines retrieval with generation.",
    )

    assert context.get_turn_count() == 1

    print("[PASSED] Successful conversation")

    # Test 2: Preserve a failed question.

    turn2 = context.add_turn(
        "How would you implement RAG?"
    )

    context.mark_failed(
        turn2,
        "empty_response",
    )

    history = context.get_history()

    assert history[-1]["content"] == (
        "How would you implement RAG?"
    )

    assert history[-1]["role"] == "user"

    print("[PASSED] Failed question preserved")

    # Test 3: Preserve a skipped statement.

    turn3 = context.add_turn(
        "Okay, understood."
    )

    context.mark_skipped(turn3)

    assert context.get_statistics()["skipped"] == 1

    print("[PASSED] Skipped statement preserved")

    # Test 4: Preserve background information.

    turn4 = context.add_turn(
        "We are using Python and PostgreSQL."
    )

    context.mark_skipped(turn4)

    history = context.get_history()

    assert any(
        message["content"]
        == "We are using Python and PostgreSQL."
        for message in history
    )

    print("[PASSED] Background context preserved")

    # Test 5: Exclude current question from history.

    turn5 = context.add_turn(
        "Can you explain the implementation?"
    )

    history = context.get_history(
        exclude_turn_id=turn5
    )

    assert not any(
        message["content"]
        == "Can you explain the implementation?"
        for message in history
    )

    print("[PASSED] Current question excluded")

    context.mark_answered(
        turn5,
        "Use a retrieval pipeline and a language model.",
    )

    # Test 6: Verify statistics.

    statistics = context.get_statistics()

    assert statistics["total_events"] == 5
    assert statistics["answered"] == 2
    assert statistics["failed"] == 1
    assert statistics["skipped"] == 2
    assert statistics["pending"] == 0

    print("[PASSED] Conversation statistics")

    print("\nConversation events:")

    print(
        json.dumps(
            context.get_events(),
            indent=2,
        )
    )

    # Test 7: Verify bounded memory.

    turn6 = context.add_turn(
        "What is compound interest?"
    )

    context.mark_answered(
        turn6,
        "Interest earned on principal and prior interest.",
    )

    assert context.get_event_count() == 5

    assert not any(
        event["turn_id"] == turn1
        for event in context.get_events()
    )

    print("[PASSED] Bounded conversation memory")

    # Test 8: Verify backward compatibility.

    context.add_exchange(
        "What is Python?",
        "Python is a programming language.",
    )

    last_exchange = context.get_last_exchange()

    assert last_exchange["question"] == (
        "What is Python?"
    )

    print("[PASSED] Backward compatibility")

    # Test 9: Clear conversation memory.

    context.clear()

    assert context.get_event_count() == 0
    assert context.get_turn_count() == 0
    assert context.get_history() == []
    assert context.get_last_exchange() is None

    print("[PASSED] Clear conversation memory")

    print("\n" + "=" * 60)
    print("ALL 9 ADVANCED CONTEXT TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
