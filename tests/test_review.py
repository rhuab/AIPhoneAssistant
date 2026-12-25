from pathlib import Path

from phone_assistant.call.events import SpeakerRole, TranscriptLine
from phone_assistant.call.store import CallStore
from phone_assistant.memory.models import MemoryStatus
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.review.service import ReviewService
from phone_assistant.transcription.providers.base import AsrResult
from phone_assistant.transcription.providers.mock import MockAsrProvider
from phone_assistant.transcription.service import TranscriptionService


def test_review_extracts_date_facts(tmp_path: Path):
    config = {"asr": {}, "app": {"resolved_data_dir": str(tmp_path)}}
    db = tmp_path / "db.sqlite3"
    store = CallStore(db, tmp_path / "rec")
    session_id = store.start_session()
    store.save_transcript(
        session_id,
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="The start date is 2026-03-01.",
            is_partial=False,
        ),
    )
    review = ReviewService(
        store,
        MemoryRepository(db),
        TranscriptionService(config, local_provider=MockAsrProvider()),
    )
    result = review.review_session(session_id)
    assert any("2026-03-01" in fact for fact in result.key_facts)
    assert all(item.status == MemoryStatus.PENDING for item in result.memory_suggestions)


def test_review_extracts_key_facts(tmp_path: Path):
    config = {"asr": {}, "app": {"resolved_data_dir": str(tmp_path)}}
    db = tmp_path / "db.sqlite3"
    store = CallStore(db, tmp_path / "rec")
    session_id = store.start_session()
    store.save_transcript(
        session_id,
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="We can offer $120k base.",
            is_partial=False,
        ),
    )
    review = ReviewService(
        store,
        MemoryRepository(db),
        TranscriptionService(config, local_provider=MockAsrProvider()),
    )
    result = review.review_session(session_id)
    assert result.key_facts
    assert result.memory_suggestions
    assert all(item.status == MemoryStatus.PENDING for item in result.memory_suggestions)


class _SecondPassAsr:
    name = "local"

    def transcribe(self, samples, is_final: bool) -> AsrResult:
        _ = samples
        return AsrResult(text="We can offer $130k base.", words=[], is_partial=not is_final)


def test_review_second_pass_diff_and_pending_suggestions(tmp_path: Path):
    import numpy as np

    config = {"asr": {}, "app": {"resolved_data_dir": str(tmp_path)}}
    db = tmp_path / "db.sqlite3"
    store = CallStore(db, tmp_path / "rec")
    session_id = store.start_session()
    store.save_transcript(
        session_id,
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="We can offer $120k base.",
            is_partial=False,
        ),
    )
    memory = MemoryRepository(db)
    review = ReviewService(
        store,
        memory,
        TranscriptionService(config, local_provider=_SecondPassAsr()),
    )
    result = review.review_session(session_id, rerecord_samples=np.ones(1600, dtype=np.float32) * 0.2)
    assert result.transcript_diffs
    assert "$130k" in result.transcript_diffs[0]
    ids = review.persist_suggestions(result.memory_suggestions)
    assert ids
    for item_id in ids:
        stored = memory.get(item_id)
        assert stored is not None
        assert stored.status == MemoryStatus.PENDING
