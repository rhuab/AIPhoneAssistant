from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWizard, QWizardPage

from phone_assistant.capture.sound_check import SoundCheckResult, run_sound_check
from phone_assistant.settings.self_check import run_self_check
from phone_assistant.speaker.identifier import SpeakerIdentifier


class SoundCheckWorker(QObject):
    finished = Signal(object)

    def __init__(self, device: int | str | None) -> None:
        super().__init__()
        self._device = device

    def run_check(self) -> None:
        try:
            result = run_sound_check(device=self._device)
        except Exception as exc:  # noqa: BLE001
            result = SoundCheckResult(False, 0.0, f"Sound check failed: {exc}")
        self.finished.emit(result)


class SetupWizard(QWizard):
    def __init__(self, config: dict, data_dir: Path, parent=None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self._config = config
        self._data_dir = data_dir
        self._sound_thread: QThread | None = None
        self._sound_worker: SoundCheckWorker | None = None
        self._sound_button: QPushButton | None = None
        self.setWindowTitle("First-time Setup")
        self.addPage(self._check_page())
        self.addPage(self._sound_page())
        self.addPage(self._voice_page())

    def _check_page(self) -> QWizardPage:
        page = QWizardPage()
        page.setTitle("Environment Check")
        layout = QVBoxLayout(page)
        result = run_self_check(self._config, self._data_dir)
        text = "\n".join(result.messages + result.warnings)
        layout.addWidget(QLabel(text or "Check complete."))
        return page

    def _sound_page(self) -> QWizardPage:
        page = QWizardPage()
        page.setTitle("Sound Check")
        layout = QVBoxLayout(page)
        self._sound_result = QLabel("Click the button and speak near the mic for about 3 seconds.")
        self._sound_button = QPushButton("Run sound check")
        self._sound_button.clicked.connect(self._start_sound_check)
        layout.addWidget(self._sound_result)
        layout.addWidget(self._sound_button)
        return page

    def _voice_page(self) -> QWizardPage:
        page = QWizardPage()
        page.setTitle("Voice Enrollment")
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Record ~30s of your own voice later in settings if needed."))
        self._enroll_button = QPushButton("Create placeholder enrollment")
        self._enroll_button.clicked.connect(self._create_placeholder_enrollment)
        layout.addWidget(self._enroll_button)
        return page

    def _start_sound_check(self) -> None:
        if self._sound_thread is not None and self._sound_thread.isRunning():
            self._sound_result.setText("Sound check in progress…")
            return
        if self._sound_button is not None:
            self._sound_button.setEnabled(False)
        self._sound_result.setText("Recording for 3 seconds… keep the phone near the microphone.")

        self._sound_thread = QThread(self)
        self._sound_worker = SoundCheckWorker(self._config["audio"].get("device"))
        self._sound_worker.moveToThread(self._sound_thread)
        self._sound_thread.started.connect(self._sound_worker.run_check)
        self._sound_worker.finished.connect(self._on_sound_check_finished)
        self._sound_worker.finished.connect(self._sound_thread.quit)
        self._sound_worker.finished.connect(self._sound_worker.deleteLater)
        self._sound_thread.finished.connect(self._sound_thread.deleteLater)
        self._sound_thread.start()

    def _on_sound_check_finished(self, result: SoundCheckResult) -> None:
        self._sound_result.setText(result.message)
        if self._sound_button is not None:
            self._sound_button.setEnabled(True)
        self._sound_thread = None
        self._sound_worker = None

    def _create_placeholder_enrollment(self) -> None:
        import numpy as np

        path = self._data_dir / "speaker_profile.npy"
        np.save(path, np.ones(8, dtype=np.float32))
        _ = SpeakerIdentifier(path)