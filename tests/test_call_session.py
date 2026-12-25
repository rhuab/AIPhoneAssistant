import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from phone_assistant.call.events import CallEvent, SpeakerRole
from phone_assistant.call.session import CallSession
from phone_assistant.call.store import CallStore
from phone_assistant.capture.microphone import MicrophoneCapture
from phone_assistant.clarification.service import ClarificationService
from phone_assistant.llm.providers.mock import MockLLMProvider
from phone_assistant.llm.router import LLMRouter
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.memory.retrieval import MemoryRetriever
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.suggestion.service import SuggestionService
from phone_assistant.transcription.providers.mock import MockAsrProvider
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.transcription.worker import WorkerResponse
from phone_assistant.translation.service import TranslationService


def _config() -> dict:
    return {
        "audio": {
            "sample_rate": 16000,
            "channels": 1,
            "segment_silence_ms": 600,
            "clause_silence_ms": 350,
        },
        "asr": {"confidence_threshold": 0.55},
        "translate": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 1500},
        "suggest": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 4000},
        "app": {"local_only": True},
    }


def _build_session(tmp_path: Path, transcription: TranscriptionService | None = None):
    config = _config()
    events: list[CallEvent] = []
    db = tmp_path / "db.sqlite3"
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    store = CallStore(db, rec_dir)
    session = CallSession(
        config=config,
        store=store,
        recordings_dir=rec_dir,
        transcription=transcription or TranscriptionService(config, local_provider=MockAsrProvider()),
        translation=TranslationService(LLMRouter(MockLLMProvider(), None, True, 1500), config),
        suggestion=SuggestionService(
            LLMRouter(MockLLMProvider(), None, True, 4000),
            config,
            MemoryRetriever(MemoryRepository(db)),
        ),
        clarification=ClarificationService(),
        speaker_identifier=SpeakerIdentifier(tmp_path / "speaker_profile.npz"),
        on_event=events.append,
    )
    return session, store, events


def _voice(seconds: float = 0.3) -> np.ndarray:
    return np.ones(int(16000 * seconds), dtype=np.float32) * 0.2


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(16000 * seconds), dtype=np.float32)


def test_start_and_stop_are_idempotent_with_mocked_microphone(tmp_path: Path):
    session, store, events = _build_session(tmp_path)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True) as start_mic,
        patch.object(MicrophoneCapture, "stop", autospec=True) as stop_mic,
    ):
        first = session.start()
        second = session.start()
        assert first == second
        assert first
        assert start_mic.call_count == 1
        session.stop()
        session.stop()
        assert stop_mic.call_count == 1
    started = [event for event in events if event.kind == "session_started"]
    stopped = [event for event in events if event.kind == "session_stopped"]
    assert len(started) == 1
    assert len(stopped) == 1
    assert started[0].payload["session_id"] == first
    assert store.list_sessions()[0]["id"] == first
    assert store.list_sessions()[0]["ended_at"]


def test_event_order_partials_reuse_line_id_and_only_finals_persist(tmp_path: Path):
    session, store, events = _build_session(tmp_path)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(), 0.2)
        session._on_audio_chunk(_silence(0.35), 0.0)
        session.wait_until_idle()
        session._on_audio_chunk(_voice(), 0.2)
        session._on_audio_chunk(_silence(0.35), 0.0)
        session.wait_until_idle()
        session._on_audio_chunk(_silence(0.25), 0.0)
        session.wait_until_idle()
        session.stop()

    kinds = [event.kind for event in events if event.kind != "status"]
    assert kinds[0] == "session_started"
    assert "transcript" in kinds
    transcript_events = [event for event in events if event.kind == "transcript"]
    partials = [event.payload for event in transcript_events if event.payload.is_partial]
    finals = [event.payload for event in transcript_events if not event.payload.is_partial]
    assert len(partials) >= 2
    assert partials[0].line_id == partials[1].line_id
    assert len(finals) == 1
    assert finals[0].line_id != partials[0].line_id
    assert kinds.index("transcript") < kinds.index("translation")
    assert kinds.index("translation") < kinds.index("suggestion")
    assert kinds[-1] == "session_stopped"

    lines = store.list_lines(session.session_id or "")
    assert lines
    assert all(not line["is_partial"] for line in lines)
    assert lines[0]["line_id"] == finals[0].line_id
    assert lines[0]["text_en"] == finals[0].text_en


def test_remote_question_triggers_suggestion_and_regenerate(tmp_path: Path):
    session, store, events = _build_session(tmp_path)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(0.4), 0.2)
        session._on_audio_chunk(_silence(0.6), 0.0)
        session.wait_until_idle()
        suggestions = [event for event in events if event.kind == "suggestion"]
        assert len(suggestions) == 1
        assert suggestions[0].payload.question_en.endswith("?")
        session.request_regenerate()
        session.wait_until_idle()
        suggestions = [event for event in events if event.kind == "suggestion"]
        assert len(suggestions) == 2
        assert suggestions[1].payload.question_en == suggestions[0].payload.question_en
        session.stop()
    stored_lines = store.list_lines(session.session_id or "")
    assert stored_lines[-1]["speaker"] == SpeakerRole.REMOTE.value


def test_identify_is_the_only_speaker_source(tmp_path: Path):
    session, store, events = _build_session(tmp_path)
    assert not hasattr(session, "set_speaker_override")
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(0.4), 0.2)
        session._on_audio_chunk(_silence(0.6), 0.0)
        session.wait_until_idle()
        session.stop()
    finals = [
        event.payload
        for event in events
        if event.kind == "transcript" and not event.payload.is_partial
    ]
    assert finals
    assert finals[0].speaker == SpeakerRole.REMOTE
    stored_lines = store.list_lines(session.session_id or "")
    assert stored_lines[-1]["speaker"] == SpeakerRole.REMOTE.value
    assert any(event.kind == "suggestion" for event in events)


class _RestartableWorker:
    def __init__(self) -> None:
        self.alive = False
        self.starts = 0
        self.stops = 0
        self._request_id: str | None = None

    def start(self) -> None:
        self.alive = True
        self.starts += 1

    def is_alive(self) -> bool:
        return self.alive

    def restart_if_needed(self) -> None:
        if not self.alive:
            self.start()

    def submit(self, request) -> None:
        self.restart_if_needed()
        if not self.alive:
            raise RuntimeError("worker is stopped")
        self._request_id = request.request_id

    def poll(self) -> WorkerResponse | None:
        if self._request_id is None or not self.alive:
            return None
        request_id = self._request_id
        self._request_id = None
        return WorkerResponse(
            request_id=request_id,
            result={"text": "review transcript", "is_partial": False, "words": []},
        )

    def stop(self) -> None:
        self.alive = False
        self.stops += 1
        self._request_id = None


def test_stop_keeps_warm_asr_worker_for_review_retranscribe(tmp_path: Path):
    worker = _RestartableWorker()
    config = _config()
    transcription = TranscriptionService(
        config,
        local_provider=MockAsrProvider(),
        worker=worker,
    )
    session, _store, _events = _build_session(tmp_path, transcription=transcription)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(0.4), 0.2)
        session._on_audio_chunk(_silence(0.6), 0.0)
        session.wait_until_idle()
        session.stop()
    # Keep the warmed ASR worker alive so the next Start does not reload the model.
    assert worker.alive is True
    result = transcription.retranscribe_segment(np.ones(1600, dtype=np.float32) * 0.2, context="review")
    assert result.text == "review transcript"
    assert worker.alive is True


def test_slow_asr_does_not_drop_recorded_audio(tmp_path: Path):
    # Recording must keep every chunk even when transcription is slower than capture.
    class _SlowAsr(MockAsrProvider):
        def transcribe(self, samples, is_final: bool):  # noqa: ANN001
            time.sleep(0.05)
            return super().transcribe(samples, is_final)

    session, _store, events = _build_session(
        tmp_path, transcription=TranscriptionService(_config(), local_provider=_SlowAsr())
    )
    chunks = [_voice(0.2), _silence(0.35), _voice(0.2), _silence(0.6)]
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        for chunk in chunks:
            session._on_audio_chunk(chunk, 0.2)
        session.wait_until_idle()
        recording_path = session._recorder._path  # noqa: SLF001
        session.stop()
    saved = [event.payload["recording"] for event in events if event.kind == "session_stopped"][0]
    audio, sample_rate = sf.read(saved, dtype="float32")
    expected = sum(chunk.shape[0] for chunk in chunks)
    assert sample_rate == 16000
    assert audio.shape[0] == expected
    assert recording_path is not None


def test_backlogged_partials_transcribe_only_the_latest_snapshot(tmp_path: Path):
    # When ASR is slower than capture, only the newest partial in a backlog should be transcribed.
    class _CountingSlowAsr(MockAsrProvider):
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, samples, is_final: bool):  # noqa: ANN001
            self.calls += 1
            time.sleep(0.15)
            return super().transcribe(samples, is_final)

    asr = _CountingSlowAsr()
    session, _store, events = _build_session(
        tmp_path, transcription=TranscriptionService(_config(), local_provider=asr)
    )
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        asr.calls = 0
        session._on_audio_chunk(_voice(1.6), 0.2)
        session.wait_until_idle()
        speech_calls = asr.calls
        session.stop()
    partials = [
        event.payload
        for event in events
        if event.kind == "transcript" and event.payload.is_partial
    ]
    assert partials
    # 1.6s of speech would emit several 500ms snapshots if every stale partial were transcribed.
    assert speech_calls == 1


def test_continuous_speech_emits_english_partial_without_pause(tmp_path: Path):
    # English captions should appear while the speaker is still talking, not only after silence.
    session, _store, events = _build_session(tmp_path)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(0.7), 0.2)
        session.wait_until_idle()
        session.stop()
    partials = [
        event.payload
        for event in events
        if event.kind == "transcript" and event.payload.is_partial
    ]
    assert partials


def test_stop_returns_while_translation_is_still_running(tmp_path: Path):
    # Stop must not block on a slow translation; recording can end immediately.
    started = threading.Event()
    release = threading.Event()

    class _SlowTranslation(TranslationService):
        def translate(self, text_en: str, uncertain_words: list[str] | None = None) -> str:
            started.set()
            release.wait(timeout=5)
            return super().translate(text_en, uncertain_words)

    config = _config()
    events: list[CallEvent] = []
    db = tmp_path / "db.sqlite3"
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    store = CallStore(db, rec_dir)
    session = CallSession(
        config=config,
        store=store,
        recordings_dir=rec_dir,
        transcription=TranscriptionService(config, local_provider=MockAsrProvider()),
        translation=_SlowTranslation(LLMRouter(MockLLMProvider(), None, True, 1500), config),
        suggestion=SuggestionService(
            LLMRouter(MockLLMProvider(), None, True, 4000),
            config,
            MemoryRetriever(MemoryRepository(db)),
        ),
        clarification=ClarificationService(),
        speaker_identifier=SpeakerIdentifier(tmp_path / "speaker_profile.npz"),
        on_event=events.append,
    )
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(0.4), 0.2)
        session._on_audio_chunk(_silence(0.6), 0.0)
        assert started.wait(timeout=2)
        t0 = time.perf_counter()
        session.stop()
        elapsed = time.perf_counter() - t0
        release.set()
    assert elapsed < 1.0
    stopped = [event for event in events if event.kind == "session_stopped"]
    assert len(stopped) == 1
    assert store.list_sessions()[0]["ended_at"]


def test_start_does_not_warmup_asr(tmp_path: Path):
    # Start must not load the ASR model; warmup belongs only to process initialization.
    calls = {"count": 0}

    class _CountingTranscription(TranscriptionService):
        def warmup(self) -> None:
            calls["count"] += 1
            super().warmup()

    session, _store, _events = _build_session(
        tmp_path,
        transcription=_CountingTranscription(_config(), local_provider=MockAsrProvider()),
    )
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session.stop()
    assert calls["count"] == 0


def test_unavailable_translation_llm_skips_api_during_transcription(tmp_path: Path):
    # Startup already found the translation LLM unusable, so finals must not call the API.
    config = _config()
    events: list[CallEvent] = []
    db = tmp_path / "db.sqlite3"
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    store = CallStore(db, rec_dir)
    translate_llm = MockLLMProvider()
    translate_llm.calls = 0
    original_stream = translate_llm.stream_chat

    def _count_translate(messages, model, temperature=0.2):
        translate_llm.calls += 1
        yield from original_stream(messages, model, temperature)

    translate_llm.stream_chat = _count_translate  # type: ignore[method-assign]
    translation = TranslationService(
        LLMRouter(translate_llm, None, True, 1500), config, enabled=False
    )
    suggestion = SuggestionService(
        LLMRouter(MockLLMProvider(), None, True, 4000),
        config,
        MemoryRetriever(MemoryRepository(db)),
        enabled=False,
    )
    session = CallSession(
        config=config,
        store=store,
        recordings_dir=rec_dir,
        transcription=TranscriptionService(config, local_provider=MockAsrProvider()),
        translation=translation,
        suggestion=suggestion,
        clarification=ClarificationService(),
        speaker_identifier=SpeakerIdentifier(tmp_path / "speaker_profile.npz"),
        on_event=events.append,
    )
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(_voice(0.4), 0.2)
        session._on_audio_chunk(_silence(0.6), 0.0)
        session.wait_until_idle()
        session.stop()

    kinds = [event.kind for event in events if event.kind != "status"]
    assert "transcript" in kinds
    assert "translation" not in kinds
    assert "suggestion" not in kinds
    assert translate_llm.calls == 0
    lines = store.list_lines(session.session_id or "")
    assert lines
    assert lines[0]["text_en"]
