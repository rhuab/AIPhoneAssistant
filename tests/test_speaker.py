from pathlib import Path

import numpy as np
import soundfile as sf

from phone_assistant.call.events import SpeakerRole
from phone_assistant.speaker.identifier import SpeakerIdentifier


def _samples() -> np.ndarray:
    return (np.sin(np.linspace(0, 40, 1600)) * 0.2).astype(np.float32)


def test_identify_returns_hr_when_not_enrolled(tmp_path: Path):
    identifier = SpeakerIdentifier(tmp_path / "speaker.npy")
    assert identifier.identify(_samples()) == SpeakerRole.HR


def test_enroll_wav_then_identify_me(tmp_path: Path):
    samples = _samples()
    wav_path = tmp_path / "enroll.wav"
    sf.write(wav_path, samples, 16000)
    identifier = SpeakerIdentifier(tmp_path / "speaker.npy")
    identifier.enroll(wav_path)
    assert (tmp_path / "speaker.npy").exists()
    assert identifier.identify(samples) == SpeakerRole.ME


def test_identify_me_when_saved_profile_matches_feature(tmp_path: Path):
    samples = _samples()
    identifier = SpeakerIdentifier(tmp_path / "speaker.npy")
    profile = identifier._feature(samples)
    np.save(tmp_path / "matching.npy", profile)
    identifier.enroll(tmp_path / "matching.npy")
    feature = identifier._feature(samples)
    similarity = float(
        np.dot(feature, profile) / (np.linalg.norm(feature) * np.linalg.norm(profile) + 1e-8)
    )
    assert similarity > 0.92
    assert identifier.identify(samples) == SpeakerRole.ME
