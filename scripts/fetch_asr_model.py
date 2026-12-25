"""Fetch local ASR weights into models/ when the on-disk cache is missing.

The application still loads weights from models/<local_model>/ and never
downloads at runtime. Development scripts call this before start, test, and
package. A complete local directory is reused as-is.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

import httpx
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_MODEL = "large-v3-turbo"
_REQUIRED_FILES = (
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
)
_MIN_MODEL_BIN_BYTES = 1_000_000
_HF_REPOS = {
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "tiny": "Systran/faster-whisper-tiny",
    "base.en": "Systran/faster-whisper-base.en",
    "base": "Systran/faster-whisper-base",
    "small.en": "Systran/faster-whisper-small.en",
    "small": "Systran/faster-whisper-small",
    "medium.en": "Systran/faster-whisper-medium.en",
    "medium": "Systran/faster-whisper-medium",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

Downloader = Callable[[str, Path], None]


def models_root() -> Path:
    override = os.environ.get("PHONE_ASSISTANT_MODELS_DIR", "").strip()
    if override:
        return Path(override)
    return _REPO_ROOT / "models"


def configured_model_name() -> str:
    config_path = _REPO_ROOT / "config" / "default.yaml"
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return _DEFAULT_MODEL
    name = str((payload.get("asr") or {}).get("local_model") or _DEFAULT_MODEL).strip()
    return name or _DEFAULT_MODEL


def model_dir(model_name: str) -> Path:
    return models_root() / model_name


def is_model_cached(path: Path) -> bool:
    model_bin = path / "model.bin"
    if not model_bin.is_file() or model_bin.stat().st_size < _MIN_MODEL_BIN_BYTES:
        return False
    return all((path / name).is_file() and (path / name).stat().st_size > 0 for name in _REQUIRED_FILES)


def resolve_repo_id(model_name: str) -> str:
    if model_name in _HF_REPOS:
        return _HF_REPOS[model_name]
    if "/" in model_name:
        return model_name
    raise ValueError(f"Unknown ASR model {model_name!r}")


def huggingface_base_url() -> str:
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def ensure_asr_model(
    model_name: str | None = None,
    *,
    downloader: Downloader | None = None,
) -> Path:
    name = (model_name or configured_model_name()).strip() or _DEFAULT_MODEL
    dest = model_dir(name)
    if is_model_cached(dest):
        print(f"Using cached ASR model: {dest}")
        return dest
    print(f"Downloading ASR model {name} to {dest}...")
    dest.mkdir(parents=True, exist_ok=True)
    download = downloader or download_asr_model
    download(name, dest)
    if not is_model_cached(dest):
        raise RuntimeError(f"ASR model download did not produce a complete cache at {dest}")
    print(f"ASR model ready: {dest}")
    return dest


def download_asr_model(model_name: str, dest: Path) -> None:
    repo_id = resolve_repo_id(model_name)
    try:
        _download_via_huggingface_hub(repo_id, dest)
        return
    except ImportError:
        pass
    _download_via_httpx(repo_id, dest)


def _download_via_huggingface_hub(repo_id: str, dest: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        allow_patterns=list(_REQUIRED_FILES),
    )


def _download_via_httpx(repo_id: str, dest: Path) -> None:
    base = huggingface_base_url()
    timeout = httpx.Timeout(60.0, read=600.0)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for filename in _REQUIRED_FILES:
            url = f"{base}/{repo_id}/resolve/main/{filename}"
            target = dest / filename
            partial = dest / f"{filename}.partial"
            print(f"Fetching {filename}...")
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        handle.write(chunk)
            partial.replace(target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download local ASR weights if they are not cached.")
    parser.add_argument("--model", default=None, help="Model directory name (default: asr.local_model)")
    args = parser.parse_args(argv)
    try:
        ensure_asr_model(args.model)
    except Exception as exc:  # noqa: BLE001
        print(str(exc) or exc.__class__.__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
