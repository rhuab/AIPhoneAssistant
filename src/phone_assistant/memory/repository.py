from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.shared.database import connect


class MemoryRepository:
    def __init__(self, db_path: Path) -> None:
        self._conn = connect(db_path)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                layer TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source TEXT NOT NULL,
                status TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                vector_json TEXT,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                title, content, tags_json, content='memory_items', content_rowid='id'
            );
            """
        )
        self._conn.commit()

    def upsert(self, item: MemoryItem) -> int:
        tags_json = json.dumps(item.tags, ensure_ascii=False)
        vector_json = json.dumps(item.vector) if item.vector else None
        if item.id is None:
            cursor = self._conn.execute(
                """
                INSERT INTO memory_items (layer, title, content, source, status, tags_json, vector_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (item.layer.value, item.title, item.content, item.source, item.status.value, tags_json, vector_json),
            )
            item_id = int(cursor.lastrowid)
        else:
            existing = self._conn.execute(
                "SELECT title, content, tags_json FROM memory_items WHERE id = ?",
                (item.id,),
            ).fetchone()
            if existing is not None:
                self._conn.execute(
                    """
                    INSERT INTO memory_fts(memory_fts, rowid, title, content, tags_json)
                    VALUES ('delete', ?, ?, ?, ?)
                    """,
                    (item.id, existing["title"], existing["content"], existing["tags_json"]),
                )
            self._conn.execute(
                """
                UPDATE memory_items
                SET layer=?, title=?, content=?, source=?, status=?, tags_json=?, vector_json=?, updated_at=CURRENT_TIMESTAMP
                WHERE id=?
                """,
                (
                    item.layer.value,
                    item.title,
                    item.content,
                    item.source,
                    item.status.value,
                    tags_json,
                    vector_json,
                    item.id,
                ),
            )
            item_id = item.id
        self._conn.execute(
            "INSERT INTO memory_fts(rowid, title, content, tags_json) VALUES (?, ?, ?, ?)",
            (item_id, item.title, item.content, tags_json),
        )
        self._conn.commit()
        return item_id

    def list(self, status: MemoryStatus | None = None) -> list[MemoryItem]:
        if status is None:
            rows = self._conn.execute("SELECT * FROM memory_items ORDER BY id DESC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM memory_items WHERE status = ? ORDER BY id DESC",
                (status.value,),
            ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def get(self, item_id: int) -> MemoryItem | None:
        row = self._conn.execute("SELECT * FROM memory_items WHERE id = ?", (item_id,)).fetchone()
        return self._row_to_item(row) if row else None

    def search_fts(self, query: str, limit: int = 10) -> list[MemoryItem]:
        try:
            rows = self._conn.execute(
                """
                SELECT m.*
                FROM memory_fts f
                JOIN memory_items m ON m.id = f.rowid
                WHERE memory_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [self._row_to_item(row) for row in rows]

    def _row_to_item(self, row) -> MemoryItem:
        return MemoryItem(
            id=row["id"],
            layer=MemoryLayer(row["layer"]),
            title=row["title"],
            content=row["content"],
            source=row["source"],
            status=MemoryStatus(row["status"]),
            tags=json.loads(row["tags_json"]),
            vector=json.loads(row["vector_json"]) if row["vector_json"] else None,
        )