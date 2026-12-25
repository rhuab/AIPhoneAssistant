from __future__ import annotations

import os
import sys
from pathlib import Path

_ASR_MODEL_MARKER = "model.bin"


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _frozen_bundle_root() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(sys.executable).resolve().parent


def default_config_path() -> Path:
    bundle = _frozen_bundle_root()
    if bundle is not None:
        return bundle / "config" / "default.yaml"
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


def bundled_models_dir() -> Path:
    override = os.environ.get("PHONE_ASSISTANT_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        beside_exe = exe_dir / "models"
        if beside_exe.is_dir():
            return beside_exe
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            packed = Path(meipass) / "models"
            if packed.is_dir():
                return packed
        return beside_exe
    return project_root() / "models"


def asr_model_path(model_name: str) -> Path:
    name = model_name.strip()
    candidate = Path(name)
    if candidate.is_absolute() or len(candidate.parts) > 1:
        return candidate
    return bundled_models_dir() / name


def require_asr_model_path(model_name: str) -> Path:
    path = asr_model_path(model_name)
    marker = path / _ASR_MODEL_MARKER
    if not marker.is_file():
        raise FileNotFoundError(
            f"Bundled ASR model not found at {path}. "
            "Download the faster-whisper CTranslate2 files with scripts/fetch_asr_model.py; "
            "the application does not download models at runtime."
        )
    return path


def logs_dir(data_dir: Path) -> Path:
    path = data_dir / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path
