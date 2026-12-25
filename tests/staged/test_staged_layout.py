from __future__ import annotations

from pathlib import Path


def _staged_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "dist" / "phone-assistant"


def test_staged_runtime_files_exist():
    staged = _staged_dir()
    required = [
        staged / "phone-assistant.exe",
        staged / "models" / "large-v3-turbo" / "model.bin",
        staged / "_internal" / "config" / "default.yaml",
        staged / "_internal" / "PySide6" / "plugins" / "platforms" / "qwindows.dll",
        staged / "_internal" / "PySide6" / "Qt6Core.dll",
        staged / "_internal" / "vcruntime140.dll",
        staged / "_internal" / "ctranslate2" / "ctranslate2.dll",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    assert not missing, "staged deploy missing files:\n" + "\n".join(missing)