from __future__ import annotations

from phone_assistant.memory.models import MemoryStatus
from phone_assistant.memory.repository import MemoryRepository


class MemoryApprovalService:
    def __init__(self, repository: MemoryRepository) -> None:
        self._repository = repository

    def confirm(self, item_id: int) -> None:
        item = self._repository.get(item_id)
        if item is None:
            return
        item.status = MemoryStatus.CONFIRMED
        self._repository.upsert(item)

    def reject(self, item_id: int) -> None:
        item = self._repository.get(item_id)
        if item is None:
            return
        item.status = MemoryStatus.SUPERSEDED
        self._repository.upsert(item)

    def list_pending(self):
        return self._repository.list(MemoryStatus.PENDING)

    def list_all(self):
        return self._repository.list()