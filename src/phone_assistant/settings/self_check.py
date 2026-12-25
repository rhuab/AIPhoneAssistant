from __future__ import annotations

import shutil
import socket
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import sounddevice as sd

from phone_assistant.shared.paths import asr_model_path


@dataclass
class SelfCheckResult:
    ok: bool
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def run_self_check(config: dict, data_dir: Path) -> SelfCheckResult:
    result = SelfCheckResult(ok=True)
    try:
        sd.query_devices()
        result.messages.append("Microphone subsystem is available.")
    except Exception as exc:  # noqa: BLE001
        result.ok = False
        result.messages.append(f"Microphone check failed: {exc}")

    if shutil.which("ffmpeg") is None:
        result.warnings.append("ffmpeg not found in PATH; some audio features may be limited.")

    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        test_file = data_dir / ".write_test"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink()
        result.messages.append(f"Data directory writable: {data_dir}")
    except OSError as exc:
        result.ok = False
        result.messages.append(f"Cannot write to data directory: {exc}")

    asr_cfg = config.get("asr") or {}
    model_name = str(asr_cfg.get("local_model") or "large-v3-turbo")
    model_path = asr_model_path(model_name)
    if (model_path / "model.bin").is_file():
        result.messages.append(f"Bundled ASR model found: {model_path}")
    else:
        result.warnings.append(
            f"Bundled ASR model missing at {model_path}; local Whisper cannot start without it."
        )

    if not config.get("app", {}).get("local_only"):
        ollama_url = config.get("llm", {}).get("ollama_base_url", "")
        if _reachable(ollama_url):
            result.messages.append("Ollama endpoint reachable.")
        else:
            result.warnings.append("Ollama endpoint not reachable; local LLM will use fallback.")

    return result


def _reachable(url: str) -> bool:
    if not url:
        return False
    try:
        with httpx.Client(timeout=1.5) as client:
            response = client.get(url.replace("/v1", "/api/tags"))
        return response.status_code < 500
    except (httpx.HTTPError, socket.gaierror, OSError):
        return False
