from unittest.mock import patch

import numpy as np

from phone_assistant.call.events import CallEvent
from phone_assistant.capture.microphone import MicrophoneCapture
from phone_assistant.call.session import CallSession
from phone_assistant.call.store import CallStore
from phone_assistant.clarification.service import ClarificationService
from phone_assistant.llm.providers.mock import MockLLMProvider
from phone_assistant.llm.router import LLMRouter
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.memory.retrieval import MemoryRetriever
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.suggestion.service import SuggestionService
from phone_assistant.transcription.providers.mock import MockAsrProvider
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.translation.service import TranslationService


def test_call_session_processes_mock_segment(tmp_path):
    config = {
        "audio": {"sample_rate": 16000, "channels": 1, "segment_silence_ms": 100, "clause_silence_ms": 50},
        "asr": {"confidence_threshold": 0.55},
        "translate": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 1500},
        "suggest": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 4000},
        "app": {"local_only": True},
    }
    events: list[CallEvent] = []
    db = tmp_path / "db.sqlite3"
    rec_dir = tmp_path / "rec"
    store = CallStore(db, rec_dir)
    transcription = TranscriptionService(config, local_provider=MockAsrProvider())
    translation = TranslationService(LLMRouter(MockLLMProvider(), None, True, 1500), config)
    suggestion = SuggestionService(
        LLMRouter(MockLLMProvider(), None, True, 4000),
        config,
        MemoryRetriever(MemoryRepository(db)),
    )
    session = CallSession(
        config=config,
        store=store,
        recordings_dir=rec_dir,
        transcription=transcription,
        translation=translation,
        suggestion=suggestion,
        clarification=ClarificationService(),
        speaker_identifier=SpeakerIdentifier(tmp_path / "speaker_profile.npz"),
        on_event=events.append,
    )
    voice = np.ones(int(16000 * 0.4), dtype=np.float32) * 0.2
    silence = np.zeros(int(16000 * 0.15), dtype=np.float32)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(voice, 0.2)
        session._on_audio_chunk(silence, 0.0)
        session.wait_until_idle()
        session.stop()
    kinds = [event.kind for event in events]
    assert "transcript" in kinds
    assert "translation" in kinds
    transcript_indexes = [index for index, kind in enumerate(kinds) if kind == "transcript"]
    translation_indexes = [index for index, kind in enumerate(kinds) if kind == "translation"]
    assert transcript_indexes
    assert translation_indexes
    assert transcript_indexes[0] < translation_indexes[0]


def test_call_session_passes_configured_clarification_threshold(tmp_path):
    captured: dict[str, float] = {}

    class _CaptureClarification:
        def analyze(self, line, threshold: float = 0.55):
            captured["threshold"] = threshold

    config = {
        "audio": {"sample_rate": 16000, "channels": 1, "segment_silence_ms": 100, "clause_silence_ms": 50},
        "asr": {"confidence_threshold": 0.81},
        "translate": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 1500},
        "suggest": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 4000},
        "app": {"local_only": True},
    }
    db = tmp_path / "db.sqlite3"
    rec_dir = tmp_path / "rec"
    store = CallStore(db, rec_dir)
    session = CallSession(
        config=config,
        store=store,
        recordings_dir=rec_dir,
        transcription=TranscriptionService(config, local_provider=MockAsrProvider()),
        translation=TranslationService(LLMRouter(MockLLMProvider(), None, True, 1500), config),
        suggestion=SuggestionService(
            LLMRouter(MockLLMProvider(), None, True, 4000),
            config,
            MemoryRetriever(MemoryRepository(db)),
        ),
        clarification=_CaptureClarification(),
        speaker_identifier=SpeakerIdentifier(tmp_path / "speaker_profile.npz"),
        on_event=lambda _event: None,
    )
    voice = np.ones(int(16000 * 0.4), dtype=np.float32) * 0.2
    silence = np.zeros(int(16000 * 0.15), dtype=np.float32)
    with (
        patch.object(MicrophoneCapture, "start", autospec=True),
        patch.object(MicrophoneCapture, "stop", autospec=True),
    ):
        session.start()
        session._on_audio_chunk(voice, 0.2)
        session._on_audio_chunk(silence, 0.0)
        session.wait_until_idle()
        session.stop()
    assert captured["threshold"] == 0.81
