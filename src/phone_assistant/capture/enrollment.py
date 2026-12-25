from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sounddevice as sd

from phone_assistant.capture.sound_check import _check_lock, _resolve_device


@dataclass(slots=True)
class EnrollmentRecording:
    ok: bool
    samples: np.ndarray | None
    peak_level: float
    message: str


def record_enrollment(
    seconds: float = 5.0,
    sample_rate: int = 16000,
    device: int | str | None = None,
) -> EnrollmentRecording:
    if not _check_lock.acquire(blocking=False):
        return EnrollmentRecording(
            False,
            None,
            0.0,
            "A sound check or voice enrollment is already running. Please wait for it to finish.",
        )
    try:
        return _record_enrollment_locked(seconds, sample_rate, device)
    finally:
        _check_lock.release()


def _record_enrollment_locked(
    seconds: float,
    sample_rate: int,
    device: int | str | None,
) -> EnrollmentRecording:
    frames = int(seconds * sample_rate)
    resolved = _resolve_device(device)
    recording: np.ndarray | None = None
    try:
        sd.stop()
        try:
            recording = sd.rec(
                frames,
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=resolved,
                blocking=True,
            )
        finally:
            sd.stop()
    except Exception as exc:  # noqa: BLE001
        return EnrollmentRecording(False, None, 0.0, f"Voice enrollment recording failed: {exc}")

    if recording is None or recording.size == 0:
        return EnrollmentRecording(
            False,
            None,
            0.0,
            "No audio buffer returned from the microphone.",
        )

    samples = np.asarray(recording, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(samples)))
    if peak < 0.005:
        return EnrollmentRecording(
            False,
            samples,
            peak,
            "Almost no input detected. Speak into the microphone, then try again.",
        )
    if peak > 0.98:
        return EnrollmentRecording(
            False,
            samples,
            peak,
            "Input is clipping. Speak more quietly into the microphone.",
        )
    return EnrollmentRecording(
        True,
        samples,
        peak,
        f"Voice enrollment recording passed (peak={peak:.3f}).",
    )
