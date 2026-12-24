from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MemoryLayer(str, Enum):
    PROFILE = "profile"
    EXPERIENCE = "experience"
    PREFERENCE = "preference"
    JOB_CONTEXT = "job_context"
    CALL = "call"


class MemoryStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    SUPERSEDED = "superseded"


@dataclass(slots=True)
class MemoryItem:
    id: int | None
    layer: MemoryLayer
    title: str
    content: str
    source: str
    status: MemoryStatus
    tags: list[str]
    vector: list[float] | None = None