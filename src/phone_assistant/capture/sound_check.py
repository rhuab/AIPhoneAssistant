from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

_check_lock = threading.Lock()


@dataclass(slots=True)
class SoundCheckResult:
    ok: bool
    peak_level: float
    message: str


def _resolve_device(device: int | str | None) -> int | None:
    if device is None:
        return None
    if isinstance(device, str) and device.strip() == "":
        return None
    return device  # type: ignore[return-value]


def run_sound_check(seconds: float = 3.0, sample_rate: int = 16000, device: int | str | None = None) -> SoundCheckResult:
    if not _check_lock.acquire(blocking=False):
        return SoundCheckResult(
            False,
            0.0,
            "A sound check is already running. Please wait for it to finish.",
        )
    try:
        return _run_sound_check_locked(seconds, sample_rate, device)
    finally:
        _check_lock.release()


def _run_sound_check_locked(
    seconds: float,
    sample_rate: int,
    device: int | str | None,
) -> SoundCheckResult:
    frames = int(seconds * sample_rate)
    resolved = _resolve_device(device)
    try:
        sd.stop()
        recording = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=resolved,
            blocking=True,
        )
    except Exception as exc:  # noqa: BLE001
        return SoundCheckResult(False, 0.0, f"Sound check failed: {exc}")

    if recording is None or recording.size == 0:
        return SoundCheckResult(False, 0.0, "No audio buffer returned from the microphone.")

    peak = float(np.max(np.abs(recording)))
    if peak < 0.005:
        return SoundCheckResult(
            False,
            peak,
            "Almost no input detected. Move the phone closer to the microphone, then try again.",
        )
    if peak > 0.98:
        return SoundCheckResult(False, peak, "Input is clipping. Lower phone speaker volume.")
    return SoundCheckResult(True, peak, f"Sound check passed (peak={peak:.3f}).")