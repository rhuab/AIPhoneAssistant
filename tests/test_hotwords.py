import numpy as np

from phone_assistant.transcription.providers.base import AsrResult
from phone_assistant.transcription.providers.local_whisper import LocalWhisperProvider
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.transcription.worker import WorkerResponse


class _HotwordLocal:
    name = "local"

    def __init__(self) -> None:
        self.hotwords: list[str] | None = None

    def set_hotwords(self, hotwords: list[str]) -> None:
        self.hotwords = list(hotwords)

    def transcribe(self, samples, is_final: bool) -> AsrResult:
        return AsrResult(text="ok", words=[], is_partial=not is_final)


class _HotwordWorker:
    def __init__(self) -> None:
        self.alive = True
        self.last_request = None

    def start(self) -> None:
        self.alive = True

    def is_alive(self) -> bool:
        return self.alive

    def submit(self, request) -> None:
        self.last_request = request
        self._pending = request

    def poll(self) -> WorkerResponse | None:
        request = getattr(self, "_pending", None)
        if request is None:
            return None
        self._pending = None
        return WorkerResponse(
            request_id=request.request_id,
            result={"text": "worker ok", "is_partial": False, "words": []},
        )

    def stop(self) -> None:
        self.alive = False


def test_hotwords_reach_local_provider():
    provider = _HotwordLocal()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=provider,
        hotwords=["Kubernetes"],
    )
    service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert provider.hotwords == ["Kubernetes"]
    service.set_hotwords(["PyTorch"])
    service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert provider.hotwords == ["PyTorch"]


def test_hotwords_reach_worker_request():
    worker = _HotwordWorker()
    service = TranscriptionService(
        {"app": {"local_only": True}, "asr": {"provider": "local"}},
        local_provider=_HotwordLocal(),
        hotwords=["Kubernetes"],
        worker=worker,
    )
    result = service.transcribe(np.ones(1600, dtype=np.float32) * 0.2, is_final=True)
    assert result.text == "worker ok"
    assert worker.last_request is not None
    assert worker.last_request.hotwords == ["Kubernetes"]


def test_local_whisper_prompt_bias_uses_supported_hotword_option():
    class _HotwordModel:
        def transcribe(self, samples, language, beam_size, word_timestamps, vad_filter, hotwords=None):
            _ = (samples, language, beam_size, word_timestamps, vad_filter, hotwords)
            return [], None

    class _PromptModel:
        def transcribe(self, samples, language, beam_size, word_timestamps, vad_filter, initial_prompt=None):
            _ = (samples, language, beam_size, word_timestamps, vad_filter, initial_prompt)
            return [], None

    provider = LocalWhisperProvider("tiny", "en", "float16", 1, "models/tiny")
    provider.set_hotwords(["Kubernetes", " PyTorch "])
    provider._model = _HotwordModel()
    assert provider._prompt_bias_kwargs() == {"hotwords": "Kubernetes PyTorch"}
    provider._model = _PromptModel()
    assert provider._prompt_bias_kwargs() == {"initial_prompt": "Kubernetes PyTorch"}


def test_local_whisper_live_kwargs_skip_vad_and_partial_word_timestamps():
    # Live captions should avoid VAD cold-start and skip word timestamps on partials.
    class _Model:
        def transcribe(
            self,
            samples,
            language=None,
            beam_size=None,
            word_timestamps=None,
            vad_filter=None,
            without_timestamps=None,
            condition_on_previous_text=None,
        ):
            _ = (samples, language, beam_size, word_timestamps, vad_filter, without_timestamps, condition_on_previous_text)
            return [], None

    provider = LocalWhisperProvider("tiny", "en", "float16", 1, "models/tiny")
    provider._model = _Model()
    partial = provider._transcribe_kwargs(False)
    final = provider._transcribe_kwargs(True)
    assert partial["vad_filter"] is False
    assert final["vad_filter"] is False
    assert partial["word_timestamps"] is False
    assert final["word_timestamps"] is True
    assert partial["without_timestamps"] is True
