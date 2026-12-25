import inspect
from unittest.mock import patch

import numpy as np
import pytest

from phone_assistant.capture.enrollment import record_enrollment
from phone_assistant.capture.sound_check import _check_lock


def test_record_enrollment_defaults_to_five_seconds():
    assert inspect.signature(record_enrollment).parameters["seconds"].default == 5.0
    fake = np.ones((80000, 1), dtype=np.float32) * 0.2
    with patch("phone_assistant.capture.enrollment.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = record_enrollment()
    assert result.ok
    sd_mock.rec.assert_called_once()
    assert sd_mock.rec.call_args.args[0] == 5 * 16000


def test_record_enrollment_passes_with_usable_peak():
    fake = np.ones((1600, 1), dtype=np.float32) * 0.2
    with patch("phone_assistant.capture.enrollment.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = record_enrollment(seconds=0.1, sample_rate=16000)
    assert result.ok
    assert result.samples is not None
    assert result.peak_level == pytest.approx(0.2)
    assert "passed" in result.message.lower()


def test_record_enrollment_rejects_low_peak():
    fake = np.ones((1600, 1), dtype=np.float32) * 0.001
    with patch("phone_assistant.capture.enrollment.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = record_enrollment(seconds=0.1, sample_rate=16000)
    assert not result.ok
    assert result.peak_level < 0.005
    assert "no input" in result.message.lower()


def test_record_enrollment_rejects_clipping():
    fake = np.ones((1600, 1), dtype=np.float32) * 0.99
    with patch("phone_assistant.capture.enrollment.sd") as sd_mock:
        sd_mock.rec.return_value = fake
        result = record_enrollment(seconds=0.1, sample_rate=16000)
    assert not result.ok
    assert result.peak_level > 0.98
    assert "clipping" in result.message.lower()


def test_record_enrollment_reports_recording_exception():
    with patch("phone_assistant.capture.enrollment.sd") as sd_mock:
        sd_mock.rec.side_effect = RuntimeError("device missing")
        result = record_enrollment(seconds=0.1, sample_rate=16000)
    assert not result.ok
    assert result.samples is None
    assert "device missing" in result.message


def test_record_enrollment_rejects_overlapping_calls():
    acquired = _check_lock.acquire(blocking=False)
    assert acquired
    try:
        with patch("phone_assistant.capture.enrollment.sd") as sd_mock:
            result = record_enrollment(seconds=0.1, sample_rate=16000)
        assert not result.ok
        assert "already running" in result.message.lower()
        sd_mock.rec.assert_not_called()
    finally:
        _check_lock.release()
