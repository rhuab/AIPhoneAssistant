from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from phone_assistant.call.events import SpeakerRole


class SpeakerIdentifier:
    def __init__(self, enrollment_path: Path) -> None:
        self._enrollment_path = enrollment_path
        self._profile: np.ndarray | None = None
        if enrollment_path.exists():
            self._profile = self._load_profile(enrollment_path)

    def enroll(self, audio_path: Path) -> None:
        profile = self._load_profile(audio_path)
        self._profile = profile
        self._enrollment_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self._enrollment_path, profile)

    def identify(self, samples: np.ndarray) -> SpeakerRole:
        if self._profile is None:
            return SpeakerRole.HR
        feature = self._feature(samples)
        similarity = float(np.dot(feature, self._profile) / (np.linalg.norm(feature) * np.linalg.norm(self._profile) + 1e-8))
        if similarity > 0.92:
            return SpeakerRole.ME
        return SpeakerRole.HR

    def _load_profile(self, path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(path)
        audio, _ = sf.read(path, dtype="float32")
        return self._feature(audio)

    def _feature(self, samples: np.ndarray) -> np.ndarray:
        flat = samples.reshape(-1).astype(np.float32)
        if flat.size == 0:
            return np.zeros(8, dtype=np.float32)
        spectrum = np.abs(np.fft.rfft(flat))
        if spectrum.size < 8:
            spectrum = np.pad(spectrum, (0, 8 - spectrum.size))
        bands = spectrum[:8]
        return bands / (np.linalg.norm(bands) + 1e-8)