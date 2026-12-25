import sqlite3
from pathlib import Path

from phone_assistant.call.events import SpeakerRole, TranscriptLine
from phone_assistant.call.store import CallStore


def test_legacy_hr_speaker_migrates_to_remote_on_store_init(tmp_path: Path):
    db_path = tmp_path / "db.sqlite3"
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    store = CallStore(db_path, rec_dir)
    session_id = store.start_session()
    store.save_transcript(
        session_id,
        TranscriptLine(
            line_id="1",
            speaker=SpeakerRole.REMOTE,
            text_en="Tell me about yourself.",
            is_partial=False,
        ),
    )
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE call_lines SET speaker = 'hr'")
    conn.commit()
    leftover = conn.execute("SELECT speaker FROM call_lines").fetchone()
    conn.close()
    assert leftover is not None
    assert leftover[0] == "hr"

    migrated = CallStore(db_path, rec_dir)
    assert migrated.list_lines(session_id)[0]["speaker"] == "remote"

    reopened = CallStore(db_path, rec_dir)
    assert reopened.list_lines(session_id)[0]["speaker"] == "remote"
