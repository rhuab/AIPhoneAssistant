import numpy as np

from phone_assistant.bootstrap import _build_llm_router
from phone_assistant.transcription.providers.base import AsrResult
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.transcription.worker import WorkerResponse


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


class _ErrorWorker:
    def __init__(self) -> None:
        self._request_id: str | None = None

    def start(self) -> None:
        return None

    def submit(self, request) -> None:
        self._request_id = request.request_id

    def poll(self) -> WorkerResponse | None:
        if self._request_id is None:
            return None
        request_id = self._request_id
        self._request_id = None
        return WorkerResponse(request_id=request_id, result={}, error="worker failed")


def test_local_only_cloud_provider_builds_non_cloud_router(monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_MOCK", "0")
    config = {
        "app": {"local_only": True},
        "llm": {
            "ollama_base_url": "http://127.0.0.1:11434/v1",
            "cloud_base_url": "https://api.openai.com/v1",
            "cloud_api_key_credential": "phone_assistant_cloud_api_key",
        },
    }
    router = _build_llm_router(config, "cloud", 1500)
    assert router.active_provider != "cloud"
    assert router._fallback is None
    assert router._primary.name != "cloud"
    assert router._primary._local_only is True


def test_missing_cloud_key_does_not_attach_cloud_fallback(monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_MOCK", "0")
    monkeypatch.setattr("phone_assistant.bootstrap.get_secret", lambda _name: None)
    config = {
        "app": {"local_only": False},
        "llm": {
            "ollama_base_url": "http://127.0.0.1:11434/v1",
            "cloud_base_url": "https://api.openai.com/v1",
            "cloud_api_key_credential": "phone_assistant_cloud_api_key",
        },
    }
    router = _build_llm_router(config, "local", 1500)
    assert router._fallback is None
    assert router._primary.name != "cloud"
    assert router._local_only is True


def test_transcription_fallback_under_local_only_does_not_call_cloud():
    cloud = _TrackingCloud()
    service = TranscriptionService(
        {
            "app": {"local_only": True},
            "asr": {"provider": "local", "fallback": "cloud"},
        },
        local_provider=_FailingLocal(),
        cloud_provider=cloud,
    )
    result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert cloud.calls == 0
    assert service.active_provider == "mock"
    assert result.text


def test_worker_error_fallback_under_local_only_does_not_call_cloud():
    cloud = _TrackingCloud()
    service = TranscriptionService(
        {
            "app": {"local_only": True},
            "asr": {"provider": "local", "fallback": "cloud"},
        },
        local_provider=_FailingLocal(),
        cloud_provider=cloud,
        worker=_ErrorWorker(),
    )
    result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert cloud.calls == 0
    assert service.active_provider != "cloud"
    assert result.text
