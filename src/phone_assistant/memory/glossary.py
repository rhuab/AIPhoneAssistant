from __future__ import annotations

from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.memory.repository import MemoryRepository


class GlossaryService:
    def __init__(self, repository: MemoryRepository) -> None:
        self._repository = repository

    def add_term(self, term: str, note: str = "") -> int:
        item = MemoryItem(
            id=None,
            layer=MemoryLayer.JOB_CONTEXT,
            title=term,
            content=note or term,
            source="glossary",
            status=MemoryStatus.CONFIRMED,
            tags=["glossary", "hotword"],
        )
        return self._repository.upsert(item)

    def hotwords(self) -> list[str]:
        terms: list[str] = []
        for item in self._repository.list(MemoryStatus.CONFIRMED):
            if "hotword" in item.tags:
                terms.append(item.title)
        return terms