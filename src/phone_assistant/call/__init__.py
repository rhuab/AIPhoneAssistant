from typing import Any

from phone_assistant.call.events import (
    CallEvent,
    ClarificationPayload,
    SpeakerRole,
    StatusPayload,
    SuggestionPayload,
    TranscriptLine,
    TranslationLine,
)

__all__ = [
    "CallEvent",
    "CallSession",
    "CallStore",
    "ClarificationPayload",
    "SpeakerRole",
    "StatusPayload",
    "SuggestionPayload",
    "TranscriptLine",
    "TranslationLine",
]


def __getattr__(name: str) -> Any:
    if name == "CallSession":
        from phone_assistant.call.session import CallSession

        return CallSession
    if name == "CallStore":
        from phone_assistant.call.store import CallStore

        return CallStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
