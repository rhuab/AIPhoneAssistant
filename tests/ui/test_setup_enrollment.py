import gc
from pathlib import Path
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from phone_assistant.capture.enrollment import EnrollmentRecording
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.ui.settings_window.window import SettingsPage
from phone_assistant.ui.setup_wizard.wizard import EnrollmentWorker, SetupPage


def _config() -> dict:
    return {
        "app": {"local_only": True},
        "audio": {"device": None, "sample_rate": 16000},
        "llm": {"cloud_api_key_credential": "k"},
        "translate": {"provider": "local"},
        "suggest": {"provider": "local"},
    }


def _voice_clip(same_voice):
    return same_voice[: 16000 * 5]


def test_setup_page_enrollment_strings_use_five_seconds(qtbot, tmp_path: Path):
    page = SetupPage(_config(), tmp_path)
    qtbot.addWidget(page)
    page.next_button.click()
    page.next_button.click()
    texts = [child.text() for child in page.findChildren(type(page._enroll_result))]
    joined = " ".join(texts + [page._enroll_button.text(), page._enroll_result.text()])
    assert "5 seconds" in joined
    assert "30 seconds" not in joined


def test_enrollment_worker_records_five_seconds(qtbot, tmp_path: Path, same_voice):
    captured: dict[str, float] = {}
    clip = _voice_clip(same_voice)

    def fake_record(seconds=5.0, sample_rate=16000, device=None):
        captured["seconds"] = seconds
        return EnrollmentRecording(True, clip.copy(), 0.25, "passed")

    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    worker = EnrollmentWorker(
        tmp_path / "speaker_profile.npz",
        16000,
        None,
        identifier=identifier,
    )
    outcomes: list[object] = []
    worker.finished.connect(outcomes.append)
    with patch("phone_assistant.ui.setup_wizard.wizard.record_enrollment", side_effect=fake_record):
        worker.run_enrollment()
    assert captured["seconds"] == 5.0
    assert identifier.is_enrolled is True
    assert outcomes and outcomes[0].ok is True


def test_setup_enrollment_finish_survives_garbage_collection(qtbot, tmp_path: Path, same_voice):
    # Regression: dropping the worker/thread Python refs in the finished slot
    # crashed the GUI after recording completed.
    clip = _voice_clip(same_voice)

    def fake_record(seconds=5.0, sample_rate=16000, device=None):
        assert seconds == 5.0
        return EnrollmentRecording(True, clip.copy(), 0.25, "passed")

    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    page = SetupPage(_config(), tmp_path, speaker_identifier=identifier)
    qtbot.addWidget(page)
    page.show()
    page.next_button.click()
    page.next_button.click()

    with patch("phone_assistant.ui.setup_wizard.wizard.record_enrollment", side_effect=fake_record):
        for _ in range(12):
            qtbot.waitUntil(lambda: page._enroll_thread is None, timeout=5000)
            page._enroll_button.click()
            qtbot.waitUntil(
                lambda: page._enroll_result.text() == "Voice enrollment saved.",
                timeout=5000,
            )
            gc.collect()
            QApplication.processEvents()
            qtbot.waitUntil(lambda: page._enroll_thread is None, timeout=5000)
            gc.collect()
            QApplication.processEvents()

    assert identifier.is_enrolled is True
    assert page.finish_button.isEnabled()
    assert page._enroll_button.isEnabled()


def test_settings_reenroll_finish_survives_garbage_collection(qtbot, tmp_path: Path, same_voice):
    clip = _voice_clip(same_voice)

    def fake_record(seconds=5.0, sample_rate=16000, device=None):
        assert seconds == 5.0
        return EnrollmentRecording(True, clip.copy(), 0.25, "passed")

    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    page = SettingsPage(_config(), tmp_path, identifier)
    qtbot.addWidget(page)
    page.show()

    with patch("phone_assistant.ui.setup_wizard.wizard.record_enrollment", side_effect=fake_record):
        for _ in range(8):
            qtbot.waitUntil(lambda: page._enroll_thread is None, timeout=5000)
            page.reenroll_button.click()
            qtbot.waitUntil(
                lambda: page.voice_status.text() == "Voice enrollment saved.",
                timeout=5000,
            )
            gc.collect()
            QApplication.processEvents()
            qtbot.waitUntil(lambda: page._enroll_thread is None, timeout=5000)
            gc.collect()
            QApplication.processEvents()

    assert identifier.is_enrolled is True
    assert page.reenroll_button.isEnabled()
