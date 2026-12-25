from pathlib import Path

import numpy as np
import pytest

from phone_assistant.call.events import SpeakerRole
from phone_assistant.speaker.identifier import SpeakerIdentifier

SAMPLE_RATE = 16000


def test_identify_returns_remote_when_not_enrolled(tmp_path: Path, same_voice: np.ndarray):
    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    assert identifier.is_enrolled is False
    assert identifier.identify(same_voice[: SAMPLE_RATE * 3]) == SpeakerRole.REMOTE


def test_enroll_same_voice_later_slice_is_me(tmp_path: Path, same_voice: np.ndarray):
    peak = float(np.max(np.abs(same_voice)))
    assert 0.005 < peak < 0.98
    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    identifier.enroll_samples(same_voice[: SAMPLE_RATE * 14], SAMPLE_RATE)
    assert identifier.is_enrolled is True
    assert (tmp_path / "speaker_profile.npz").is_file()
    later_slice = same_voice[SAMPLE_RATE * 15 : SAMPLE_RATE * 19]
    assert identifier.identify(later_slice) == SpeakerRole.ME


def test_different_synthetic_voice_is_remote(
    tmp_path: Path, same_voice: np.ndarray, other_voice: np.ndarray
):
    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    identifier.enroll_samples(same_voice[: SAMPLE_RATE * 14], SAMPLE_RATE)
    assert identifier.identify(other_voice) == SpeakerRole.REMOTE


def test_legacy_npy_or_invalid_npz_is_not_enrolled(tmp_path: Path, same_voice: np.ndarray):
    npy_path = tmp_path / "speaker_profile.npy"
    np.save(npy_path, np.ones(8, dtype=np.float32))
    npy_identifier = SpeakerIdentifier(npy_path)
    assert npy_identifier.is_enrolled is False
    assert npy_identifier.identify(same_voice[: SAMPLE_RATE * 3]) == SpeakerRole.REMOTE

    npz_path = tmp_path / "speaker_profile.npz"
    np.savez(npz_path, feature=np.ones(8, dtype=np.float32), version=np.int32(1))
    npz_identifier = SpeakerIdentifier(npz_path)
    assert npz_identifier.is_enrolled is False
    assert npz_identifier.identify(same_voice[: SAMPLE_RATE * 3]) == SpeakerRole.REMOTE


def test_enroll_rejects_too_little_voiced_audio(tmp_path: Path, synth_voice):
    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    short = synth_voice(1.0, f0=120.0, formants=(700.0, 1220.0, 2600.0))
    peak = float(np.max(np.abs(short)))
    assert 0.005 < peak < 0.98
    with pytest.raises(ValueError, match="at least 2 seconds"):
        identifier.enroll_samples(short, SAMPLE_RATE)
    assert identifier.is_enrolled is False
    assert not (tmp_path / "speaker_profile.npz").exists()


def test_enroll_accepts_five_second_recording(tmp_path: Path, same_voice: np.ndarray):
    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    clip = same_voice[: SAMPLE_RATE * 5]
    identifier.enroll_samples(clip, SAMPLE_RATE)
    assert identifier.is_enrolled is True
    assert (tmp_path / "speaker_profile.npz").is_file()
    later_slice = same_voice[SAMPLE_RATE * 15 : SAMPLE_RATE * 19]
    assert identifier.identify(later_slice) == SpeakerRole.ME


def test_enroll_rejects_clipping(tmp_path: Path, same_voice: np.ndarray):
    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    window = same_voice[: SAMPLE_RATE * 12]
    clipped = (window * (0.99 / float(np.max(np.abs(window))))).astype(np.float32)
    assert float(np.max(np.abs(clipped))) > 0.98
    with pytest.raises(ValueError, match="clipping"):
        identifier.enroll_samples(clipped, SAMPLE_RATE)
    assert identifier.is_enrolled is False


def test_delete_profile_removes_file_and_identify_returns_remote(
    tmp_path: Path, same_voice: np.ndarray
):
    profile_path = tmp_path / "speaker_profile.npz"
    identifier = SpeakerIdentifier(profile_path)
    identifier.enroll_samples(same_voice[: SAMPLE_RATE * 14], SAMPLE_RATE)
    later_slice = same_voice[SAMPLE_RATE * 15 : SAMPLE_RATE * 19]
    assert identifier.identify(later_slice) == SpeakerRole.ME
    identifier.delete_profile()
    assert not profile_path.exists()
    assert identifier.is_enrolled is False
    assert identifier.identify(later_slice) == SpeakerRole.REMOTE
