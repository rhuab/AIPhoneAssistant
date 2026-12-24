from __future__ import annotations

import re
from dataclasses import dataclass

from phone_assistant.call.store import CallStore
from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.transcription.service import TranscriptionService


@dataclass(slots=True)
class ReviewResult:
    session_id: str
    key_facts: list[str]
    transcript_diffs: list[str]
    memory_suggestions: list[MemoryItem]


class ReviewService:
    def __init__(
        self,
        store: CallStore,
        memory_repository: MemoryRepository,
        transcription: TranscriptionService,
    ) -> None:
        self._store = store
        self._memory_repository = memory_repository
        self._transcription = transcription

    def review_session(self, session_id: str, rerecord_samples=None) -> ReviewResult:  # noqa: ANN001
        lines = self._store.list_lines(session_id)
        key_facts = []
        for line in lines:
            if line["text_en"]:
                key_facts.extend(_extract_key_facts(line["text_en"]))
        diffs: list[str] = []
        if rerecord_samples is not None:
            second_pass = self._transcription.retranscribe_segment(rerecord_samples, context="review")
            first = " ".join(line["text_en"] for line in lines if line["text_en"])
            if first.strip() != second_pass.text.strip():
                diffs.append(f"Live: {first}\nReview: {second_pass.text}")
        suggestions = [
            MemoryItem(
                id=None,
                layer=MemoryLayer.CALL,
                title=f"Call fact: {fact[:40]}",
                content=fact,
                source=f"session:{session_id}",
                status=MemoryStatus.PENDING,
                tags=["review"],
            )
            for fact in key_facts[:5]
        ]
        return ReviewResult(
            session_id=session_id,
            key_facts=key_facts,
            transcript_diffs=diffs,
            memory_suggestions=suggestions,
        )

    def persist_suggestions(self, suggestions: list[MemoryItem]) -> list[int]:
        return [self._memory_repository.upsert(item) for item in suggestions]


def _extract_key_facts(text: str) -> list[str]:
    facts: list[str] = []
    if re.search(r"\$?\d+k?|\d{4}-\d{2}-\d{2}", text, re.IGNORECASE):
        facts.append(text)
    if re.search(r"\b(monday|tuesday|wednesday|thursday|friday|january|february)\b", text, re.IGNORECASE):
        facts.append(text)
    return facts