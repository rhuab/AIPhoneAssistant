from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SpeakerRole(str, Enum):
    HR = "hr"
    ME = "me"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class WordSpan:
    text: str
    start_ms: int
    end_ms: int
    confidence: float


@dataclass(slots=True)
class TranscriptLine:
    line_id: str
    speaker: SpeakerRole
    text_en: str
    is_partial: bool
    words: list[WordSpan] = field(default_factory=list)


@dataclass(slots=True)
class TranslationLine:
    line_id: str
    text_zh: str
    uncertain_tokens: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SuggestionPayload:
    question_en: str
    replies_en: list[str]
    keywords: list[str]
    memory_ids: list[int]
    basis_summaries: list[str]


@dataclass(slots=True)
class ClarificationPayload:
    line_id: str
    uncertain_text: str
    candidates: list[str]
    ask_repeat_en: str | None = None


@dataclass(slots=True)
class StatusPayload:
    mic_level: float = 0.0
    asr_latency_ms: float | None = None
    translate_latency_ms: float | None = None
    suggest_latency_ms: float | None = None
    asr_provider: str = "local"
    translate_provider: str = "local"
    suggest_provider: str = "cloud"
    local_only: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CallEvent:
    kind: str
    payload: Any