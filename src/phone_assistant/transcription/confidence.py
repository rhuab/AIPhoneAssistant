from __future__ import annotations

from phone_assistant.call.events import WordSpan


def apply_confidence_markup(words: list[WordSpan], threshold: float) -> list[str]:
    return [word.text for word in words if word.confidence < threshold]


def markup_text(text: str, uncertain_words: list[str]) -> str:
    if not uncertain_words:
        return text
    result = text
    for word in uncertain_words:
        result = result.replace(word, f"[{word}?]")
    return result