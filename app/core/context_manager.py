
import time

from collections import deque
from dataclasses import dataclass, asdict


@dataclass
class ConversationEvent:

    turn_id: int
    transcript: str
    timestamp: float

    status: str = "pending"

    answer: str | None = None
    error_type: str | None = None


class ContextManager:

    def __init__(self, max_turns: int = 10):

        if max_turns < 1:
            raise ValueError(
                "max_turns must be at least 1"
            )

        self.max_turns = max_turns

        self.events = deque(
            maxlen=max_turns
        )

        self.turn_counter = 0

    def add_turn(
        self,
        transcript: str,
    ) -> int:

        transcript = transcript.strip()

        if not transcript:
            raise ValueError(
                "Transcript cannot be empty"
            )

        self.turn_counter += 1

        event = ConversationEvent(
            turn_id=self.turn_counter,
            transcript=transcript,
            timestamp=time.time(),
        )

        self.events.append(event)

        return event.turn_id

    def _find_turn(
        self,
        turn_id: int,
    ) -> ConversationEvent:

        for event in reversed(self.events):

            if event.turn_id == turn_id:
                return event

        raise KeyError(
            f"Conversation turn not found: {turn_id}"
        )

    def mark_answered(
        self,
        turn_id: int,
        answer: str,
    ) -> None:

        answer = answer.strip()

        if not answer:
            raise ValueError(
                "Answer cannot be empty"
            )

        event = self._find_turn(turn_id)

        event.status = "answered"
        event.answer = answer
        event.error_type = None

    def mark_skipped(
        self,
        turn_id: int,
    ) -> None:

        event = self._find_turn(turn_id)

        event.status = "skipped"
        event.answer = None
        event.error_type = None

    def mark_failed(
        self,
        turn_id: int,
        error_type: str,
    ) -> None:

        event = self._find_turn(turn_id)

        event.status = "failed"
        event.answer = None
        event.error_type = error_type

    def add_exchange(
        self,
        question: str,
        answer: str,
    ) -> None:

        question = question.strip()
        answer = answer.strip()

        if not question or not answer:
            return

        turn_id = self.add_turn(question)

        self.mark_answered(
            turn_id,
            answer,
        )

    def get_history(
        self,
        exclude_turn_id: int | None = None,
    ) -> list[dict]:

        messages = []

        for event in self.events:

            if event.turn_id == exclude_turn_id:
                continue

            messages.append(
                {
                    "role": "user",
                    "content": event.transcript,
                }
            )

            if (
                event.status == "answered"
                and event.answer
            ):

                messages.append(
                    {
                        "role": "assistant",
                        "content": event.answer,
                    }
                )

        return messages

    def get_events(self) -> list[dict]:

        return [
            asdict(event)
            for event in self.events
        ]

    def get_last_exchange(
        self,
    ) -> dict | None:

        for event in reversed(self.events):

            if (
                event.status == "answered"
                and event.answer
            ):

                return {
                    "question": event.transcript,
                    "answer": event.answer,
                }

        return None

    def get_turn_count(self) -> int:

        return sum(
            event.status == "answered"
            for event in self.events
        )

    def get_event_count(self) -> int:

        return len(self.events)

    def get_statistics(self) -> dict:

        statistics = {
            "total_events": len(self.events),
            "answered": 0,
            "skipped": 0,
            "failed": 0,
            "pending": 0,
        }

        for event in self.events:

            statistics[event.status] += 1

        return statistics

    def clear(self) -> None:

        self.events.clear()
