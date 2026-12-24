import threading
from unittest.mock import patch

import numpy as np

from phone_assistant.capture import sound_check as sound_check_module
from phone_assistant.capture.sound_check import SoundCheckResult, run_sound_check


def test_run_sound_check_rejects_overlapping_calls():
    lock = threading.Lock()
    lock.acquire()
    with patch.object(sound_check_module, "_check_lock", lock):
        result = run_sound_check(seconds=0.1)
    assert not result.ok
    assert "already running" in result.message.lower()
    lock.release()


def test_run_sound_check_passes_with_loud_input():
    fake = np.ones((1600, 1), dtype=np.float32) * 0.2
    with patch("phone_assistant.capture.sound_check.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = run_sound_check(seconds=0.1, sample_rate=16000)
    assert result.ok
    sd_mock.stop.assert_called_once()


def test_run_sound_check_rejects_low_input():
    fake = np.ones((1600, 1), dtype=np.float32) * 0.001
    with patch("phone_assistant.capture.sound_check.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = run_sound_check(seconds=0.1, sample_rate=16000)
    assert not result.ok
    assert result.peak_level < 0.005
    assert "no input" in result.message.lower()


def test_run_sound_check_rejects_clipping():
    fake = np.ones((1600, 1), dtype=np.float32) * 0.99
    with patch("phone_assistant.capture.sound_check.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = run_sound_check(seconds=0.1, sample_rate=16000)
    assert not result.ok
    assert result.peak_level > 0.98
    assert "clipping" in result.message.lower()