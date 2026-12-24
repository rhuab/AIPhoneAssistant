from __future__ import annotations

import re

from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.memory.repository import MemoryRepository


class MemoryRetriever:
    def __init__(self, repository: MemoryRepository) -> None:
        self._repository = repository

    def retrieve_for_question(self, question: str, limit: int = 3) -> list[MemoryItem]:
        profile_items = [
            item
            for item in self._repository.list(MemoryStatus.CONFIRMED)
            if item.layer == MemoryLayer.PROFILE
        ]
        keywords = " OR ".join(token for token in _tokens(question) if len(token) > 2)
        fts_items = self._repository.search_fts(keywords, limit=limit * 3) if keywords else []
        merged: list[MemoryItem] = []
        seen: set[int] = set()
        for item in profile_items + fts_items:
            if item.id is None or item.id in seen:
                continue
            if item.layer == MemoryLayer.CALL:
                continue
            if item.status != MemoryStatus.CONFIRMED:
                continue
            seen.add(item.id)
            merged.append(item)
            if len(merged) >= limit:
                break
        return merged


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", text.lower())