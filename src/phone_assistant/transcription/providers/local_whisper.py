from __future__ import annotations

import inspect

import numpy as np

from phone_assistant.shared.paths import require_asr_model_path
from phone_assistant.transcription.providers.base import AsrResult, AsrWord


class LocalWhisperProvider:
    name = "local"

    def __init__(
        self, model_name: str, language: str, compute_type: str, beam_size: int, model_path: str
    ) -> None:
        self._model_name = model_name
        self._language = language
        self._compute_type = compute_type
        self._beam_size = beam_size
        self._model_path = model_path
        self._model = None
        self._hotwords: list[str] = []

    def set_hotwords(self, hotwords: list[str]) -> None:
        self._hotwords = list(hotwords)

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        model_dir = require_asr_model_path(self._model_path or self._model_name)
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install optional dependency: pip install .[asr]") from exc
        self._model = WhisperModel(
            str(model_dir),
            device="cuda",
            compute_type=self._compute_type,
            local_files_only=True,
        )

    def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
        self._ensure_model()
        assert self._model is not None
        segments, _info = self._model.transcribe(samples, **self._transcribe_kwargs(is_final))
        words: list[AsrWord] = []
        text_parts: list[str] = []
        for segment in segments:
            text_parts.append(segment.text.strip())
            if segment.words:
                for word in segment.words:
                    words.append(
                        AsrWord(
                            text=word.word.strip(),
                            start_ms=int(word.start * 1000),
                            end_ms=int(word.end * 1000),
                            confidence=float(getattr(word, "probability", 0.9)),
                        )
                    )
        return AsrResult(text=" ".join(text_parts).strip(), words=words, is_partial=not is_final)

    def _transcribe_kwargs(self, is_final: bool) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "language": self._language,
            "beam_size": self._beam_size,
            "word_timestamps": is_final,
            # Live captions already come from the silence segmenter; VAD adds a cold-start delay.
            "vad_filter": False,
        }
        transcribe = getattr(self._model, "transcribe", None)
        try:
            params = inspect.signature(transcribe).parameters if transcribe is not None else {}
        except (TypeError, ValueError):
            params = {}
        if "condition_on_previous_text" in params:
            kwargs["condition_on_previous_text"] = False
        if "without_timestamps" in params and not is_final:
            kwargs["without_timestamps"] = True
        kwargs.update(self._prompt_bias_kwargs())
        return kwargs

    def _prompt_bias_kwargs(self) -> dict[str, str]:
        if not self._hotwords:
            return {}
        joined = " ".join(term.strip() for term in self._hotwords if term and term.strip())
        if not joined:
            return {}
        transcribe = getattr(self._model, "transcribe", None)
        try:
            params = inspect.signature(transcribe).parameters if transcribe is not None else {}
        except (TypeError, ValueError):
            params = {}
        if "hotwords" in params:
            return {"hotwords": joined}
        return {"initial_prompt": joined}
