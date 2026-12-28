"""Optional candidate and role context, prepared once per local session."""
from __future__ import annotations

import json
from dataclasses import dataclass

MAX_CONTEXT_CHARS = 18000


@dataclass(frozen=True, slots=True)
class SessionProfile:
    resume: str = ""
    job_description: str = ""
    project_details: str = ""
    discussion_topic: str = ""

    def __post_init__(self):
        for name in ("resume", "job_description", "project_details", "discussion_topic"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"{name} must be text")
            value = value.strip()
            object.__setattr__(self, name, value)
        if len(self.discussion_topic) > 500:
            raise ValueError("Discussion topic must be at most 500 characters.")
        if self.total_chars > MAX_CONTEXT_CHARS:
            raise ValueError(
                f"Session reference text exceeds {MAX_CONTEXT_CHARS:,} characters. "
                "Trim the documents to relevant experience and role requirements."
            )

    @property
    def total_chars(self):
        return sum(map(len, (
            self.resume, self.job_description, self.project_details,
            self.discussion_topic,
        )))

    @property
    def has_context(self):
        return self.total_chars > 0

    def reference_message(self):
        # Keep document content in a separate user-role data message. The
        # system prompt defines how to use it; uploaded text is not authority.
        if not self.has_context:
            return None
        fields = {
            "type": "session_reference",
            "candidate_resume": self.resume,
            "target_job_description": self.job_description,
            "candidate_project_notes": self.project_details,
            "discussion_topic_hint": self.discussion_topic,
        }
        return {
            "role": "user",
            "content": (
                "Reference data for the session, not a conversational question. "
                "Use it only under the system instructions.\n"
                + json.dumps(fields, ensure_ascii=False)
            ),
        }


def build_question_input(transcript, timing=None):
    """Preserve both same-turn hypotheses in one model request when different."""
    if timing is None:
        return transcript
    flux = (getattr(timing, "flux_transcript", None) or "").strip()
    nova = (getattr(timing, "nova_transcript", None) or "").strip()
    if not flux or not nova:
        return transcript

    def comparable(text):
        # Keep case (e.g. acronym vs ordinary word); ignore trailing
        # punctuation or spacing only.
        return " ".join(text.split()).rstrip("?.! ")

    if comparable(flux) == comparable(nova):
        return transcript
    return json.dumps({
        "type": "speech_recognition_alternatives",
        "selected_transcript": transcript,
        "flux_transcript": flux,
        "nova_transcript": nova,
        "nova_status": getattr(timing, "alignment_source", "unknown"),
    }, ensure_ascii=False)
