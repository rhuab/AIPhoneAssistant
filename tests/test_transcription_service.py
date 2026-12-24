import threading
import time

import numpy as np

from phone_assistant.transcription.providers.base import AsrResult
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.transcription.worker import WorkerResponse


class _OkLocal:
    name = "local"

    def transcribe(self, samples, is_final: bool) -> AsrResult:
        return AsrResult(text="local transcript", words=[], is_partial=not is_final)


class _FailingLocal:
    name = "local"

    def transcribe(self, samples, is_final: bool) -> AsrResult:
        raise RuntimeError("local asr failed")


class _TrackingCloud:
    name = "cloud"

    def __init__(self) -> None:
        self.calls = 0

    def transcribe(self, samples, is_final: bool) -> AsrResult:
        self.calls += 1
        return AsrResult(text="cloud transcript", words=[], is_partial=not is_final)


class _DyingThenOkWorker:
    def __init__(self) -> None:
        self.alive = True
        self.submits = 0
        self._request_id: str | None = None
        self._died = False

    def start(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def submit(self, request) -> None:
        self.submits += 1
        self._request_id = request.request_id
        if not self._died:
            self.alive = False
            self._died = True
            return
        self.alive = True

    def poll(self) -> WorkerResponse | None:
        if not self.alive or self._request_id is None:
            return None
        request_id = self._request_id
        self._request_id = None
        return WorkerResponse(
            request_id=request_id,
            result={"text": "recovered transcript", "is_partial": False, "words": []},
        )

    def stop(self) -> None:
        self.alive = False


class _ErrorThenOkWorker:
    def __init__(self) -> None:
        self.calls = 0
        self._request_id: str | None = None
        self.alive = True

    def start(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def submit(self, request) -> None:
        self.calls += 1
        self._request_id = request.request_id

    def poll(self) -> WorkerResponse | None:
        if self._request_id is None:
            return None
        request_id = self._request_id
        self._request_id = None
        if self.calls == 1:
            return WorkerResponse(request_id=request_id, result={}, error="worker failed")
        return WorkerResponse(
            request_id=request_id,
            result={"text": "worker recovered", "is_partial": False, "words": []},
        )

    def stop(self) -> None:
        self.alive = False


def test_worker_death_restarts_and_resubmits():
    worker = _DyingThenOkWorker()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local", "fallback": "cloud"}},
        local_provider=_OkLocal(),
        worker=worker,
    )
    result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert result.text == "recovered transcript"
    assert worker.submits >= 2
    assert service.active_provider == "local"


def test_worker_error_then_restores_local():
    worker = _ErrorThenOkWorker()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local", "fallback": "cloud"}},
        local_provider=_FailingLocal(),
        worker=worker,
    )
    first = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert first.text
    second = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert second.text == "worker recovered"
    assert service.active_provider == "local"


def test_local_only_still_holds_after_worker_recovery():
    cloud = _TrackingCloud()
    worker = _ErrorThenOkWorker()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local", "fallback": "cloud"}},
        local_provider=_FailingLocal(),
        cloud_provider=cloud,
        worker=worker,
    )
    service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert cloud.calls == 0
    assert service.active_provider != "cloud"


def test_local_init_failure_reports_mock(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise RuntimeError("whisper unavailable")

    monkeypatch.setattr(
        "phone_assistant.transcription.service.LocalWhisperProvider",
        _boom,
    )
    service = TranscriptionService(
        {
            "app": {"local_only": True, "resolved_data_dir": ""},
            "asr": {
                "provider": "local",
                "fallback": "cloud",
                "local_model": "tiny",
                "language": "en",
                "compute_type": "float16",
                "beam_size": 1,
            },
        }
    )
    assert service.active_provider == "mock"
    result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert result.text
    assert service.active_provider == "mock"


def test_cloud_provider_is_injected_and_not_used_under_local_only():
    cloud = _TrackingCloud()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "cloud", "fallback": "cloud"}},
        local_provider=_OkLocal(),
        cloud_provider=cloud,
    )
    result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert cloud.calls == 0
    assert result.text == "local transcript"


class _QueuedWorker:
    def __init__(self) -> None:
        self.alive = True
        self._requests: list = []
        self._lock = threading.Lock()

    def start(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def submit(self, request) -> None:
        with self._lock:
            self._requests.append(request)

    def poll(self) -> WorkerResponse | None:
        with self._lock:
            if not self._requests:
                return None
            request = self._requests.pop(0)
        time.sleep(0.05)
        return WorkerResponse(
            request_id=request.request_id,
            result={"text": f"text-{request.request_id[:4]}", "is_partial": False, "words": []},
        )

    def stop(self) -> None:
        self.alive = False


def test_concurrent_transcribe_keeps_each_worker_response():
    # Overlapping callers must not steal each other's ASR worker responses.
    worker = _QueuedWorker()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=_OkLocal(),
        worker=worker,
    )
    results: list[str] = []

    def _run() -> None:
        result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
        results.append(result.text)

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
    assert len(results) == 2
    assert all(text.startswith("text-") for text in results)


def test_warmup_transcribes_nonsilent_final_audio():
    # Warmup must exercise the final path with audible audio so alignment loads before the first utterance.
    captured: dict[str, object] = {}

    class _CaptureLocal:
        name = "local"

        def transcribe(self, samples, is_final: bool) -> AsrResult:
            captured["peak"] = float(np.max(np.abs(samples)))
            captured["is_final"] = is_final
            return AsrResult(text="", words=[], is_partial=False)

    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=_CaptureLocal(),
    )
    service.warmup()
    assert captured["is_final"] is True
    assert captured["peak"] > 0.01


def test_warmup_raises_when_local_provider_fails():
    # Init warmup must fail loudly so startup can retry instead of silently falling back.
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=_FailingLocal(),
    )
    try:
        service.warmup()
    except RuntimeError as exc:
        assert "local asr failed" in str(exc)
    else:
        raise AssertionError("warmup should raise when the local provider fails")


def test_warmup_skips_second_pass_when_already_warm():
    # A second warmup should not reload alignment if the worker is already warm.
    calls = {"count": 0}

    class _CountLocal:
        name = "local"

        def transcribe(self, samples, is_final: bool) -> AsrResult:
            calls["count"] += 1
            return AsrResult(text="", words=[], is_partial=False)

    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=_CountLocal(),
    )
    service.warmup()
    service.warmup()
    assert calls["count"] == 1


def test_transcription_stop_stops_worker():
    worker = _DyingThenOkWorker()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=_OkLocal(),
        worker=worker,
    )
    service.stop()
    assert worker.alive is False
