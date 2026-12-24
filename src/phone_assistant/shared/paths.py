from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_config_path() -> Path:
    return project_root() / "config" / "default.yaml"


def user_data_dir(override: str | None = None) -> Path:
    env_override = os.environ.get("PHONE_ASSISTANT_DATA_DIR", "").strip()
    if env_override:
        path = Path(env_override)
    elif override:
        path = Path(override)
    else:
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        path = base / "AIPhoneAssistant"
    path.mkdir(parents=True, exist_ok=True)
    return path


def user_config_path(data_dir: Path) -> Path:
    return data_dir / "config.yaml"


def database_path(data_dir: Path) -> Path:
    return data_dir / "data.db"


def recordings_dir(data_dir: Path) -> Path:
    path = data_dir / "recordings"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(data_dir: Path) -> Path:
    path = data_dir / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir(data_dir: Path) -> Path:
    path = data_dir / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path