from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AsrWord:
    text: str
    start_ms: int
    end_ms: int
    confidence: float


@dataclass(slots=True)
class AsrResult:
    text: str
    words: list[AsrWord]
    is_partial: bool = False