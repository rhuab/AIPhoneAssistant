from __future__ import annotations

import re

from phone_assistant.call.events import ClarificationPayload, TranscriptLine
from phone_assistant.transcription.confidence import apply_confidence_markup


# Specs 10: salary|offer|date|name|range|$|\d+ — `$` is not a word character, so
# wrapping the whole group in `\b...\b` would miss `$`, `$120k`, and `120k`.
_KEYWORDS = re.compile(r"salary|offer|date|name|range|\$|\d+", re.IGNORECASE)


class ClarificationService:
    def analyze(self, line: TranscriptLine, threshold: float = 0.55) -> ClarificationPayload | None:
        uncertain = apply_confidence_markup(line.words, threshold=threshold)
        if not uncertain and not _KEYWORDS.search(line.text_en):
            return None
        candidates = [word.strip("?.,") for word in uncertain[:2]]
        ask_repeat = None
        if uncertain or _KEYWORDS.search(line.text_en):
            ask_repeat = "Sorry, could you repeat that part?"
            if "salary" in line.text_en.lower():
                ask_repeat = "Sorry, could you repeat the salary range?"
        return ClarificationPayload(
            line_id=line.line_id,
            uncertain_text=", ".join(uncertain) if uncertain else line.text_en,
            candidates=candidates,
            ask_repeat_en=ask_repeat,
        )