
from dataclasses import dataclass


@dataclass(frozen=True)
class DetectionResult:
    should_process: bool
    text: str
    reason: str


class QuestionDetector:

    SKIP_RESPONSE = "[NO_RESPONSE]"

    def __init__(self):
        self.last_processed_turn = None

    def evaluate(
        self,
        transcript: str,
        turn_id: int | None = None
    ) -> DetectionResult:

        text = " ".join(
            (transcript or "").split()
        )

        if not text:
            return DetectionResult(
                should_process=False,
                text="",
                reason="empty_transcript"
            )

        if (
            turn_id is not None
            and turn_id == self.last_processed_turn
        ):
            return DetectionResult(
                should_process=False,
                text=text,
                reason="duplicate_turn"
            )

        return DetectionResult(
            should_process=True,
            text=text,
            reason="valid_transcript"
        )

    def mark_processed(
        self,
        turn_id: int | None
    ) -> None:

        if turn_id is not None:
            self.last_processed_turn = turn_id

    def is_skip_response(
        self,
        response: str
    ) -> bool:

        return (
            response.strip() == self.SKIP_RESPONSE
        )

    def reset(self) -> None:

        self.last_processed_turn = None
