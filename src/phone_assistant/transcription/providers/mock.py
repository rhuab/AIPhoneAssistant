from __future__ import annotations

import numpy as np

from phone_assistant.transcription.providers.base import AsrResult, AsrWord


class MockAsrProvider:
    name = "mock"

    def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
        level = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
        if level < 0.01:
            return AsrResult(text="", words=[], is_partial=not is_final)
        text = "What is your expected salary range?" if is_final else "What is your expected"
        words = [
            AsrWord(text="What", start_ms=0, end_ms=200, confidence=0.96),
            AsrWord(text="salary", start_ms=200, end_ms=500, confidence=0.62),
            AsrWord(text="range?", start_ms=500, end_ms=800, confidence=0.95),
        ]
        return AsrResult(text=text, words=words, is_partial=not is_final)