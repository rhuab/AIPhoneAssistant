from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from phone_assistant.call.events import SpeakerRole

_FEATURE_SIZE = 38
_N_MELS = 40
_N_MFCC = 20
_PROFILE_VERSION = 2
_IDENTIFY_SAMPLE_RATE = 16000
_FRAME_MS = 25.0
_HOP_MS = 10.0
_ENERGY_DROP_DB = 35.0
_MIN_ENROLL_VOICED_S = 2.0
_MIN_IDENTIFY_VOICED_S = 0.3
_WINDOW_S = 3.0
_MIN_TRAILING_WINDOW_S = 1.5
_DEFAULT_THRESHOLD = 0.75
_THRESHOLD_MIN = 0.5
_THRESHOLD_MAX = 0.95
_PEAK_MIN = 0.005
_PEAK_MAX = 0.98
_LOG_FLOOR = 1e-10


class SpeakerIdentifier:
    """Enroll and identify the user from mono float32 audio.

    ``identify`` and the intended setup path expect 16000 Hz. No resampling is
    performed. ``enroll`` / ``enroll_samples`` apply the same 25 ms / 10 ms
    framing at the actual WAV or sample rate so fixtures at other rates work.
    """

    def __init__(self, enrollment_path: Path) -> None:
        self._enrollment_path = Path(enrollment_path)
        self._profile: np.ndarray | None = None
        self._threshold = _DEFAULT_THRESHOLD
        loaded = _load_profile(self._enrollment_path)
        if loaded is not None:
            self._profile, self._threshold = loaded

    @property
    def is_enrolled(self) -> bool:
        return self._profile is not None

    def enroll(self, audio_path: Path) -> None:
        path = Path(audio_path)
        if path.suffix.lower() != ".wav":
            raise ValueError("Enrollment audio must be a .wav file.")
        audio, sample_rate = sf.read(path, dtype="float32")
        self.enroll_samples(_as_mono(audio), int(sample_rate))

    def enroll_samples(self, samples: np.ndarray, sample_rate: int) -> None:
        flat = _as_mono(samples)
        if flat.size == 0:
            raise ValueError("Enrollment recording is empty.")
        if sample_rate <= 0:
            raise ValueError("Sample rate must be positive.")

        peak = float(np.max(np.abs(flat)))
        if peak < _PEAK_MIN:
            raise ValueError("Almost no input detected. Speak into the microphone, then try again.")
        if peak > _PEAK_MAX:
            raise ValueError("Input is clipping. Speak more quietly into the microphone.")

        hop_s = _HOP_MS / 1000.0
        voiced_count = _voiced_frame_count(flat, sample_rate)
        voiced_duration = voiced_count * hop_s
        if voiced_duration < _MIN_ENROLL_VOICED_S:
            raise ValueError(
                "Not enough speech in the enrollment recording. Speak for at least 2 seconds."
            )

        profile = _feature(flat, sample_rate)
        threshold = _enrollment_threshold(flat, sample_rate, profile)
        self._enrollment_path.parent.mkdir(parents=True, exist_ok=True)
        with self._enrollment_path.open("wb") as handle:
            np.savez(
                handle,
                version=np.int32(_PROFILE_VERSION),
                feature=np.asarray(profile, dtype=np.float32),
                threshold=np.float64(threshold),
            )
        self._profile = np.asarray(profile, dtype=np.float32)
        self._threshold = float(threshold)

    def identify(self, samples: np.ndarray) -> SpeakerRole:
        if self._profile is None:
            return SpeakerRole.REMOTE
        flat = _as_mono(samples)
        hop_s = _HOP_MS / 1000.0
        voiced_duration = _voiced_frame_count(flat, _IDENTIFY_SAMPLE_RATE) * hop_s
        if voiced_duration < _MIN_IDENTIFY_VOICED_S:
            return SpeakerRole.REMOTE
        feature = _feature(flat, _IDENTIFY_SAMPLE_RATE)
        similarity = _cosine(feature, self._profile)
        if similarity >= self._threshold:
            return SpeakerRole.ME
        return SpeakerRole.REMOTE

    def delete_profile(self) -> None:
        self._profile = None
        self._threshold = _DEFAULT_THRESHOLD
        self._enrollment_path.unlink(missing_ok=True)


def _as_mono(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        if audio.shape[0] == 1 or audio.shape[1] == 1:
            audio = audio.reshape(-1)
        else:
            audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)


def _frame_params(sample_rate: int) -> tuple[int, int]:
    frame_len = max(1, round(sample_rate * _FRAME_MS / 1000.0))
    hop = max(1, round(sample_rate * _HOP_MS / 1000.0))
    return frame_len, hop


def _frames(samples: np.ndarray, frame_len: int, hop: int) -> np.ndarray:
    if samples.size < frame_len:
        return np.zeros((0, frame_len), dtype=np.float32)
    n_frames = 1 + (samples.size - frame_len) // hop
    offsets = hop * np.arange(n_frames)[:, None]
    indices = offsets + np.arange(frame_len)[None, :]
    return samples[indices]


def _frame_energies(frames: np.ndarray) -> np.ndarray:
    if frames.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.sum(np.square(frames, dtype=np.float64), axis=1)


def _voiced_mask(energies: np.ndarray) -> np.ndarray:
    if energies.size == 0:
        return np.zeros(0, dtype=bool)
    peak = float(np.max(energies))
    if peak <= 0.0:
        return np.zeros(energies.size, dtype=bool)
    threshold = peak * (10.0 ** (-_ENERGY_DROP_DB / 10.0))
    return energies > threshold


def _voiced_frame_count(samples: np.ndarray, sample_rate: int) -> int:
    frame_len, hop = _frame_params(sample_rate)
    energies = _frame_energies(_frames(samples, frame_len, hop))
    return int(np.count_nonzero(_voiced_mask(energies)))


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (np.power(10.0, np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _n_fft(frame_len: int) -> int:
    n_fft = 1
    while n_fft < frame_len:
        n_fft *= 2
    return n_fft


def _mel_filterbank(sample_rate: int, n_fft: int) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    nyquist = sample_rate / 2.0
    mel_points = np.linspace(float(_hz_to_mel(0.0)), float(_hz_to_mel(nyquist)), _N_MELS + 2)
    hz_points = _mel_to_hz(mel_points)
    freqs = np.linspace(0.0, nyquist, n_bins)
    filters = np.zeros((_N_MELS, n_bins), dtype=np.float64)
    for index in range(_N_MELS):
        left, center, right = hz_points[index], hz_points[index + 1], hz_points[index + 2]
        up = (freqs - left) / max(center - left, 1e-12)
        down = (right - freqs) / max(right - center, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(up, down))
    return filters


def _dct2_matrix(n_mels: int, n_ceps: int) -> np.ndarray:
    n = np.arange(n_mels, dtype=np.float64)
    k = np.arange(n_ceps, dtype=np.float64)[:, None]
    basis = np.cos(np.pi * (n + 0.5) * k / n_mels)
    scale = np.full(n_ceps, np.sqrt(2.0 / n_mels), dtype=np.float64)
    scale[0] = np.sqrt(1.0 / n_mels)
    return scale[:, None] * basis


def _mfcc_frames(frames: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_len = frames.shape[1]
    n_fft = _n_fft(frame_len)
    window = np.hamming(frame_len).astype(np.float64)
    spectrum = np.abs(np.fft.rfft(frames.astype(np.float64) * window, n=n_fft, axis=1)) ** 2
    mel = spectrum @ _mel_filterbank(sample_rate, n_fft).T
    log_mel = np.log(np.maximum(mel, _LOG_FLOOR))
    cepstra = log_mel @ _dct2_matrix(_N_MELS, _N_MFCC).T
    return cepstra[:, 1:]


def _feature(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    frame_len, hop = _frame_params(sample_rate)
    frames = _frames(samples, frame_len, hop)
    energies = _frame_energies(frames)
    voiced = _voiced_mask(energies)
    if not np.any(voiced):
        return np.zeros(_FEATURE_SIZE, dtype=np.float32)
    coeffs = _mfcc_frames(frames[voiced], sample_rate)
    mean = np.mean(coeffs, axis=0)
    std = np.std(coeffs, axis=0)
    feature = np.concatenate([mean, std]).astype(np.float64)
    norm = float(np.linalg.norm(feature))
    if norm == 0.0:
        return np.zeros(_FEATURE_SIZE, dtype=np.float32)
    return (feature / norm).astype(np.float32)


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def _enrollment_threshold(samples: np.ndarray, sample_rate: int, profile: np.ndarray) -> float:
    window = round(_WINDOW_S * sample_rate)
    min_trailing = round(_MIN_TRAILING_WINDOW_S * sample_rate)
    hop_s = _HOP_MS / 1000.0
    similarities: list[float] = []
    start = 0
    while start < samples.size:
        remaining = samples.size - start
        if remaining < min_trailing:
            break
        end = start + min(window, remaining)
        chunk = samples[start:end]
        voiced_duration = _voiced_frame_count(chunk, sample_rate) * hop_s
        if voiced_duration >= _MIN_IDENTIFY_VOICED_S:
            similarities.append(_cosine(_feature(chunk, sample_rate), profile))
        start += window
    if len(similarities) < 2:
        return _DEFAULT_THRESHOLD
    values = np.asarray(similarities, dtype=np.float64)
    threshold = float(np.mean(values) - 2.0 * np.std(values))
    return float(np.clip(threshold, _THRESHOLD_MIN, _THRESHOLD_MAX))


def _load_profile(path: Path) -> tuple[np.ndarray, float] | None:
    if not path.exists() or not path.is_file():
        return None
    loaded: object | None = None
    try:
        loaded = np.load(path, allow_pickle=False)
        files = getattr(loaded, "files", None)
        if files is None:
            return None
        if "version" not in files or "feature" not in files or "threshold" not in files:
            return None
        version = np.asarray(loaded["version"])
        feature = np.asarray(loaded["feature"])
        threshold = np.asarray(loaded["threshold"])
        if version.size != 1 or int(version.reshape(-1)[0]) != _PROFILE_VERSION:
            return None
        if feature.shape != (_FEATURE_SIZE,):
            return None
        if threshold.size != 1:
            return None
        threshold_value = float(threshold.reshape(-1)[0])
        if not np.isfinite(threshold_value):
            return None
        feature_f32 = np.asarray(feature, dtype=np.float32).reshape(_FEATURE_SIZE)
        if not np.all(np.isfinite(feature_f32)):
            return None
        return feature_f32, threshold_value
    except Exception:  # noqa: BLE001
        return None
    finally:
        close = getattr(loaded, "close", None)
        if callable(close):
            close()
