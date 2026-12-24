import sqlite3
from pathlib import Path

from phone_assistant.shared.database import connect
from phone_assistant.shared.paths import (
    database_path,
    default_config_path,
    logs_dir,
    models_dir,
    project_root,
    recordings_dir,
    user_config_path,
    user_data_dir,
)


def test_path_construction_uses_data_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(tmp_path / "dev-data"))
    data_dir = user_data_dir()
    assert data_dir == tmp_path / "dev-data"
    assert user_config_path(data_dir) == data_dir / "config.yaml"
    assert database_path(data_dir) == data_dir / "data.db"
    assert recordings_dir(data_dir) == data_dir / "recordings"
    assert models_dir(data_dir) == data_dir / "models"
    assert logs_dir(data_dir) == data_dir / "logs"
    assert recordings_dir(data_dir).is_dir()
    assert default_config_path() == project_root() / "config" / "default.yaml"


def test_database_connection_settings(tmp_path: Path):
    conn = connect(tmp_path / "nested" / "data.db")
    assert conn.row_factory is sqlite3.Row
    enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    assert enabled == 1
    conn.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
    conn.execute(
        "CREATE TABLE child (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parent(id))"
    )
    try:
        conn.execute("INSERT INTO child (parent_id) VALUES (1)")
        conn.commit()
        raised = False
    except sqlite3.IntegrityError:
        raised = True
    assert raised
    conn.close()
