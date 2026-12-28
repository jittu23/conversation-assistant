
from app.core.question_detector import QuestionDetector


def main():

    detector = QuestionDetector()

    test_cases = [
        ("What is RAG?", 1, True),
        ("Can you explain further?", 2, True),
        ("Explain decorators.", 3, True),
        ("Okay, understood.", 4, True),
        ("Hmm", 5, True),
        ("Yes", 6, True),
        ("", 7, False),
        ("   ", 8, False),
        ("What is compound interest?", 9, True),
        ("What is compound interest?", 9, False),
        ("What is compound interest?", 10, True),
    ]

    print("Question Detector Tests")
    print("=" * 60)

    for transcript, turn_id, expected in test_cases:

        result = detector.evaluate(
            transcript=transcript,
            turn_id=turn_id
        )

        assert result.should_process == expected, (
            f"Test failed: {transcript}"
        )

        if result.should_process:
            detector.mark_processed(turn_id)

        print(
            f"Input: {transcript!r}\n"
            f"Process: {result.should_process}\n"
            f"Reason: {result.reason}\n"
            f"Status: PASSED\n"
        )

    assert detector.is_skip_response(
        "[NO_RESPONSE]"
    )

    assert not detector.is_skip_response(
        "Here is the answer."
    )

    print("Skip response detection: PASSED")

    detector.reset()

    assert detector.evaluate(
        "Repeated question",
        turn_id=10
    ).should_process

    print("Reset test: PASSED")

    print("=" * 60)
    print("All question detector tests passed.")


if __name__ == "__main__":
    main()
