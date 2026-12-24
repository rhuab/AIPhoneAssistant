from __future__ import annotations

from pathlib import Path

from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.memory.repository import MemoryRepository


class MemoryImporter:
    def __init__(self, repository: MemoryRepository) -> None:
        self._repository = repository

    def import_text(self, text: str, source: str, layer: MemoryLayer = MemoryLayer.EXPERIENCE) -> list[int]:
        chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
        ids: list[int] = []
        for index, chunk in enumerate(chunks, start=1):
            title = chunk.splitlines()[0][:80]
            item = MemoryItem(
                id=None,
                layer=layer,
                title=title,
                content=chunk,
                source=source,
                status=MemoryStatus.PENDING,
                tags=[],
            )
            ids.append(self._repository.upsert(item))
        return ids

    def import_file(self, path: Path, layer: MemoryLayer = MemoryLayer.EXPERIENCE) -> list[int]:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return self.import_text(text, source=str(path), layer=layer)