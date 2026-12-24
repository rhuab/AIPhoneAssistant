from __future__ import annotations

import io
import wave

import httpx
import numpy as np

from phone_assistant.transcription.providers.base import AsrResult, AsrWord


class CloudAsrProvider:
    name = "cloud"

    def __init__(self, base_url: str, api_key: str | None, model: str) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model

    def transcribe(self, samples: np.ndarray, is_final: bool) -> AsrResult:
        wav_bytes = self._to_wav(samples, sample_rate=16000)
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        files = {"file": ("chunk.wav", wav_bytes, "audio/wav")}
        data = {"model": self._model, "response_format": "verbose_json"}
        with httpx.Client(timeout=30.0) as client:
            response = client.post(f"{self._base_url}/audio/transcriptions", headers=headers, data=data, files=files)
            response.raise_for_status()
            payload = response.json()
        text = payload.get("text", "").strip()
        words = [
            AsrWord(
                text=word.get("word", "").strip(),
                start_ms=int(float(word.get("start", 0)) * 1000),
                end_ms=int(float(word.get("end", 0)) * 1000),
                confidence=0.85,
            )
            for word in payload.get("words", [])
        ]
        return AsrResult(text=text, words=words, is_partial=not is_final)

    @staticmethod
    def _to_wav(samples: np.ndarray, sample_rate: int) -> bytes:
        pcm = np.clip(samples.reshape(-1), -1.0, 1.0)
        pcm16 = (pcm * 32767).astype("<i2")
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16.tobytes())
        return buffer.getvalue()