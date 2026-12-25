from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from phone_assistant.call.events import (
    ClarificationPayload,
    SuggestionPayload,
    TranscriptLine,
    TranslationLine,
)
from phone_assistant.shared.database import connect


class CallStore:
    def __init__(self, db_path: Path, recordings_dir: Path) -> None:
        self._conn = connect(db_path)
        self._recordings_dir = recordings_dir
        self._lock = threading.Lock()
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._lock:
            self._ensure_schema_locked()

    def _ensure_schema_locked(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS call_sessions (
                id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                recording_path TEXT
            );
            CREATE TABLE IF NOT EXISTS call_lines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                line_id TEXT NOT NULL,
                speaker TEXT NOT NULL,
                text_en TEXT NOT NULL,
                text_zh TEXT,
                is_partial INTEGER NOT NULL,
                metadata_json TEXT,
                FOREIGN KEY(session_id) REFERENCES call_sessions(id)
            );
            CREATE TABLE IF NOT EXISTS call_suggestions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question_en TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                FOREIGN KEY(session_id) REFERENCES call_sessions(id)
            );
            """
        )
        self._conn.commit()
        self._conn.execute("UPDATE call_lines SET speaker = 'remote' WHERE speaker = 'hr'")
        self._conn.commit()

    def start_session(self) -> str:
        session_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT INTO call_sessions (id, started_at) VALUES (?, ?)",
                (session_id, now),
            )
            self._conn.commit()
        return session_id

    def end_session(self, session_id: str, recording_path: str | None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "UPDATE call_sessions SET ended_at = ?, recording_path = ? WHERE id = ?",
                (now, recording_path, session_id),
            )
            self._conn.commit()

    def save_transcript(self, session_id: str, line: TranscriptLine) -> None:
        with self._lock:
            self._save_transcript_locked(session_id, line)

    def _save_transcript_locked(self, session_id: str, line: TranscriptLine) -> None:
        self._conn.execute(
            """
            INSERT INTO call_lines (session_id, line_id, speaker, text_en, is_partial, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                line.line_id,
                line.speaker.value,
                line.text_en,
                int(line.is_partial),
                json.dumps({"words": [asdict(w) for w in line.words]}, ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def save_translation(self, session_id: str, line: TranslationLine) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE call_lines SET text_zh = ? WHERE session_id = ? AND line_id = ?",
                (line.text_zh, session_id, line.line_id),
            )
            self._conn.commit()

    def save_suggestion(self, session_id: str, suggestion: SuggestionPayload) -> None:
        with self._lock:
            self._save_suggestion_locked(session_id, suggestion)

    def _save_suggestion_locked(self, session_id: str, suggestion: SuggestionPayload) -> None:
        self._conn.execute(
            """
            INSERT INTO call_suggestions (session_id, question_en, payload_json)
            VALUES (?, ?, ?)
            """,
            (
                session_id,
                suggestion.question_en,
                json.dumps(asdict(suggestion), ensure_ascii=False),
            ),
        )
        self._conn.commit()

    def list_lines(self, session_id: str) -> list[dict]:
        with self._lock:
            return self._list_lines_locked(session_id)

    def _list_lines_locked(self, session_id: str) -> list[dict]:
        rows = self._conn.execute(
            """
            SELECT line_id, speaker, text_en, text_zh, is_partial, metadata_json
            FROM call_lines WHERE session_id = ? ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_sessions(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, started_at, ended_at, recording_path FROM call_sessions ORDER BY started_at DESC"
            ).fetchall()
            return [dict(row) for row in rows]