from __future__ import annotations

import threading
import time
import uuid

import numpy as np

from phone_assistant.transcription.providers.base import AsrResult, AsrWord
from phone_assistant.transcription.providers.cloud import CloudAsrProvider
from phone_assistant.transcription.providers.local_whisper import LocalWhisperProvider
from phone_assistant.transcription.providers.mock import MockAsrProvider
from phone_assistant.transcription.worker import TranscriptionWorkerSupervisor, WorkerRequest


class TranscriptionService:
    def __init__(
        self,
        config: dict,
        local_provider: LocalWhisperProvider | MockAsrProvider | None = None,
        cloud_provider: CloudAsrProvider | None = None,
        hotwords: list[str] | None = None,
        worker: TranscriptionWorkerSupervisor | None = None,
    ) -> None:
        self._config = config
        self._hotwords = hotwords or []
        self._worker = worker
        self._providers: dict[str, object] = {}
        asr_cfg = config.get("asr") or {}
        app_cfg = config.get("app") or {}
        self._local_only = bool(app_cfg.get("local_only", False))
        self._local_init_failed = False
        self._asr_lock = threading.Lock()
        self._pending_responses: dict[str, object] = {}
        self._warmed = False
        if local_provider is not None:
            self._providers["local"] = local_provider
        else:
            data_dir = app_cfg.get("resolved_data_dir", "")
            try:
                self._providers["local"] = LocalWhisperProvider(
                    model_name=asr_cfg["local_model"],
                    language=asr_cfg["language"],
                    compute_type=asr_cfg["compute_type"],
                    beam_size=asr_cfg["beam_size"],
                    models_dir=f"{data_dir}/models" if data_dir else "models",
                )
            except Exception:
                self._local_init_failed = True
        if not self._local_only and cloud_provider is not None:
            self._providers["cloud"] = cloud_provider
        self._providers["mock"] = MockAsrProvider()
        requested = asr_cfg.get("provider", "local")
        if self._local_only and requested == "cloud":
            requested = "local" if "local" in self._providers else "mock"
        if requested == "local" and self._local_init_failed:
            requested = "mock"
        self.active_provider = requested

    def set_hotwords(self, hotwords: list[str]) -> None:
        self._hotwords = hotwords

    def stop(self) -> None:
        self._warmed = False
        if self._worker is None:
            return
        stop = getattr(self._worker, "stop", None)
        if callable(stop):
            stop()

    def warmup(self) -> None:
        if self._warmed and (self._worker is None or self._worker_is_alive()):
            return
        if self._worker is not None:
            start = getattr(self._worker, "start", None)
            if callable(start):
                start()
        # Non-silent audio forces the final path to load word alignment before the first utterance.
        tone = (0.1 * np.sin(np.linspace(0, 40 * np.pi, 6400, dtype=np.float32))).astype(np.float32)
        with self._asr_lock:
            self._restore_primary_if_possible()
            self._transcribe_current(tone, is_final=True, timeout_s=90, allow_fallback=False)
        expected = self._configured_primary_name()
        if expected == "local" and self.active_provider != "local":
            raise RuntimeError(f"ASR warmup fell back to {self.active_provider}")
        if self._worker is not None and expected == "local" and not self._worker_is_alive():
            raise RuntimeError("ASR worker is not running after warmup")
        self._warmed = True

    def transcribe(self, samples: np.ndarray, is_final: bool, timeout_s: float = 30) -> AsrResult:
        with self._asr_lock:
            self._restore_primary_if_possible()
            return self._transcribe_current(samples, is_final, timeout_s=timeout_s)

    def retranscribe_segment(self, samples: np.ndarray, context: str) -> AsrResult:
        _ = context
        return self.transcribe(samples, is_final=True)

    def _configured_primary_name(self) -> str:
        requested = (self._config.get("asr") or {}).get("provider", "local")
        if self._local_only and requested == "cloud":
            requested = "local" if self._local_available() else "mock"
        if requested == "local" and self._local_init_failed and self._worker is None:
            return "mock"
        return str(requested)

    def _local_available(self) -> bool:
        return self._worker is not None or "local" in self._providers

    def _restore_primary_if_possible(self) -> None:
        primary = self._configured_primary_name()
        if primary == "local" and self._local_available():
            self.active_provider = "local"
            return
        if primary == "cloud" and not self._local_only and "cloud" in self._providers:
            self.active_provider = "cloud"
            return
        if primary == "mock":
            self.active_provider = "mock"

    def _fallback_provider_name(self) -> str:
        fallback = (self._config.get("asr") or {}).get("fallback")
        if self._local_only or not fallback:
            return "mock"
        if fallback == "cloud" and "cloud" not in self._providers:
            return "mock"
        return str(fallback)

    def _transcribe_current(
        self,
        samples: np.ndarray,
        is_final: bool,
        timeout_s: float = 30,
        allow_fallback: bool = True,
    ) -> AsrResult:
        if self._worker is not None and self.active_provider == "local":
            return self._transcribe_via_worker(
                samples, is_final, timeout_s=timeout_s, allow_fallback=allow_fallback
            )
        provider_name = self.active_provider
        if self._local_only and provider_name == "cloud":
            provider_name = "mock"
            self.active_provider = "mock"
        provider = self._providers.get(provider_name) or self._providers["mock"]
        try:
            self._apply_hotwords(provider)
            result = provider.transcribe(samples, is_final)  # type: ignore[attr-defined]
            return result
        except Exception:
            if not allow_fallback:
                raise
            fallback_name = self._fallback_provider_name()
            self.active_provider = fallback_name
            fallback_provider = self._providers.get(fallback_name) or self._providers["mock"]
            self._apply_hotwords(fallback_provider)
            return fallback_provider.transcribe(samples, is_final)  # type: ignore[attr-defined]

    def _drain_worker_responses(self) -> None:
        if self._worker is None:
            return
        for _ in range(64):
            response = self._worker.poll()  # type: ignore[union-attr]
            if response is None:
                return
            self._pending_responses[response.request_id] = response

    def _take_worker_response(self, request_id: str):
        cached = self._pending_responses.pop(request_id, None)
        if cached is not None:
            return cached
        self._drain_worker_responses()
        return self._pending_responses.pop(request_id, None)

    def _apply_hotwords(self, provider: object) -> None:
        setter = getattr(provider, "set_hotwords", None)
        if callable(setter):
            setter(self._hotwords)

    def _worker_is_alive(self) -> bool:
        if self._worker is None:
            return False
        is_alive = getattr(self._worker, "is_alive", None)
        if callable(is_alive):
            return bool(is_alive())
        return True

    def _submit_worker_request(self, samples: np.ndarray, is_final: bool) -> str:
        request_id = str(uuid.uuid4())
        assert self._worker is not None
        self._worker.start()
        self._worker.submit(
            WorkerRequest(
                request_id=request_id,
                samples=samples,
                is_final=is_final,
                hotwords=self._hotwords,
            )
        )
        return request_id

    def _fallback_after_worker_failure(self, samples: np.ndarray, is_final: bool) -> AsrResult:
        self.active_provider = self._fallback_provider_name()
        return self._transcribe_current(samples, is_final)

    def _transcribe_via_worker(
        self,
        samples: np.ndarray,
        is_final: bool,
        timeout_s: float = 30,
        allow_fallback: bool = True,
    ) -> AsrResult:
        self._drain_worker_responses()
        request_id = self._submit_worker_request(samples, is_final)
        deadline = time.time() + timeout_s
        restarts = 0
        while time.time() < deadline:
            if not self._worker_is_alive():
                if restarts >= 1:
                    if not allow_fallback:
                        raise RuntimeError("ASR worker died during warmup")
                    return self._fallback_after_worker_failure(samples, is_final)
                restarts += 1
                request_id = self._submit_worker_request(samples, is_final)
                continue
            response = self._take_worker_response(request_id)
            if response is None:
                time.sleep(0.01)
                continue
            if response.error:
                if not allow_fallback:
                    raise RuntimeError(response.error)
                return self._fallback_after_worker_failure(samples, is_final)
            words = [
                AsrWord(
                    text=item["text"],
                    start_ms=item["start_ms"],
                    end_ms=item["end_ms"],
                    confidence=item["confidence"],
                )
                for item in response.result.get("words", [])
            ]
            self.active_provider = "local"
            return AsrResult(
                text=response.result.get("text", ""),
                words=words,
                is_partial=response.result.get("is_partial", False),
            )
        raise TimeoutError("ASR worker timeout")
