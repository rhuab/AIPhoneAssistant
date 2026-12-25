import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PHONE_ASSISTANT_MOCK", "1")


def synth_voiced_audio(
    seconds: float,
    *,
    f0: float,
    formants: tuple[float, float, float],
    sample_rate: int = 16000,
    peak: float = 0.25,
) -> np.ndarray:
    n_samples = int(round(seconds * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / sample_rate
    inst_f0 = f0 * (
        1.0 + 0.03 * np.sin(2.0 * np.pi * 4.0 * t) + 0.015 * np.sin(2.0 * np.pi * 0.35 * t)
    )
    phase = 2.0 * np.pi * np.cumsum(inst_f0) / sample_rate
    harmonics = np.arange(1, 13, dtype=np.float64)[:, None]
    freq = harmonics * inst_f0[None, :]
    gain = np.full(freq.shape, 0.05, dtype=np.float64)
    for index, formant in enumerate(formants):
        center = formant * (
            1.0 + 0.04 * np.sin(2.0 * np.pi * (0.6 + 0.2 * index) * t + index)
        )
        bandwidth = 80.0 + 40.0 * index
        gain += (1.0 / (1.0 + index)) / (1.0 + ((freq - center[None, :]) / bandwidth) ** 2)
    signal = np.sum((gain / harmonics) * np.sin(harmonics * phase[None, :]), axis=0)
    signal *= 0.85 + 0.15 * np.sin(2.0 * np.pi * 2.5 * t)
    signal = signal / (float(np.max(np.abs(signal))) + 1e-12) * peak
    return signal.astype(np.float32)


@pytest.fixture
def same_voice() -> np.ndarray:
    return synth_voiced_audio(20.0, f0=120.0, formants=(700.0, 1220.0, 2600.0))


@pytest.fixture
def other_voice() -> np.ndarray:
    return synth_voiced_audio(4.0, f0=220.0, formants=(400.0, 1900.0, 3400.0))


@pytest.fixture
def synth_voice():
    return synth_voiced_audio
