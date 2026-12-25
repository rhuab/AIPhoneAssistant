import sqlite3
from pathlib import Path

import pytest

from phone_assistant.shared.database import connect
from phone_assistant.shared.paths import (
    asr_model_path,
    bundled_models_dir,
    database_path,
    default_config_path,
    logs_dir,
    models_dir,
    project_root,
    recordings_dir,
    require_asr_model_path,
    user_config_path,
    user_data_dir,
)


def test_frozen_default_config_path_uses_meipass(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "bundle"
    config_dir = bundle / "config"
    config_dir.mkdir(parents=True)
    default_file = config_dir / "default.yaml"
    default_file.write_text("app: {}\n", encoding="utf-8")
    exe = tmp_path / "phone-assistant.exe"
    monkeypatch.setattr("phone_assistant.shared.paths.sys.frozen", True, raising=False)
    monkeypatch.setattr("phone_assistant.shared.paths.sys.executable", str(exe))
    monkeypatch.setattr("phone_assistant.shared.paths.sys._MEIPASS", str(bundle), raising=False)
    assert default_config_path() == default_file


def test_path_construction_uses_data_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(tmp_path / "dev-data"))
    monkeypatch.delenv("PHONE_ASSISTANT_MODELS_DIR", raising=False)
    data_dir = user_data_dir()
    assert data_dir == tmp_path / "dev-data"
    assert user_config_path(data_dir) == data_dir / "config.yaml"
    assert database_path(data_dir) == data_dir / "data.db"
    assert recordings_dir(data_dir) == data_dir / "recordings"
    assert models_dir(data_dir) == data_dir / "models"
    assert logs_dir(data_dir) == data_dir / "logs"
    assert recordings_dir(data_dir).is_dir()
    assert default_config_path() == project_root() / "config" / "default.yaml"
    assert bundled_models_dir() == project_root() / "models"
    assert asr_model_path("large-v3-turbo") == project_root() / "models" / "large-v3-turbo"


def test_bundled_models_dir_honors_override(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(tmp_path / "custom-models"))
    assert bundled_models_dir() == tmp_path / "custom-models"
    assert asr_model_path("large-v3-turbo") == tmp_path / "custom-models" / "large-v3-turbo"


def test_frozen_models_dir_uses_folder_beside_executable(tmp_path: Path, monkeypatch):
    exe = tmp_path / "phone-assistant.exe"
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.delenv("PHONE_ASSISTANT_MODELS_DIR", raising=False)
    monkeypatch.setattr("phone_assistant.shared.paths.sys.frozen", True, raising=False)
    monkeypatch.setattr("phone_assistant.shared.paths.sys.executable", str(exe))
    assert bundled_models_dir() == models


def test_require_asr_model_path_raises_when_weights_are_missing(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(tmp_path / "models"))
    with pytest.raises(FileNotFoundError, match="does not download"):
        require_asr_model_path("large-v3-turbo")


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
