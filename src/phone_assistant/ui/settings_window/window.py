from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from phone_assistant.settings.config import save_user_config
from phone_assistant.settings.credentials import set_secret
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.ui.setup_wizard.wizard import EnrollmentOutcome, EnrollmentWorker


class SettingsPage(QWidget):
    def __init__(self, config: dict, data_dir, speaker_identifier: SpeakerIdentifier | None = None) -> None:  # noqa: ANN001
        super().__init__()
        self._config = config
        self._data_dir = Path(data_dir)
        self._speaker_identifier = speaker_identifier
        self._enroll_thread: QThread | None = None
        self._enroll_worker: EnrollmentWorker | None = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.local_only = QCheckBox()
        self.local_only.setChecked(config.get("app", {}).get("local_only", False))
        self.cloud_key = QLineEdit()
        self.cloud_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.translate_provider = QLineEdit(config.get("translate", {}).get("provider", "local"))
        self.suggest_provider = QLineEdit(config.get("suggest", {}).get("provider", "cloud"))
        form.addRow("Local only", self.local_only)
        form.addRow("Cloud API key", self.cloud_key)
        form.addRow("Translate provider", self.translate_provider)
        form.addRow("Suggest provider", self.suggest_provider)
        layout.addLayout(form)
        save_btn = QPushButton("Save")
        save_btn.clicked.connect(self._save)
        layout.addWidget(save_btn)

        self.voice_status = QLabel("")
        self.voice_status.setWordWrap(True)
        self.reenroll_button = QPushButton("Re-enroll voice")
        self.delete_voice_button = QPushButton("Delete voiceprint")
        self.reenroll_button.clicked.connect(self._start_reenroll)
        self.delete_voice_button.clicked.connect(self._delete_voiceprint)
        layout.addWidget(self.voice_status)
        layout.addWidget(self.reenroll_button)
        layout.addWidget(self.delete_voice_button)
        self._refresh_voice_status()

    def _profile_path(self) -> Path:
        return self._data_dir / "speaker_profile.npz"

    def _identifier(self) -> SpeakerIdentifier:
        if self._speaker_identifier is not None:
            return self._speaker_identifier
        return SpeakerIdentifier(self._profile_path())

    def _refresh_voice_status(self) -> None:
        if self._identifier().is_enrolled:
            self.voice_status.setText("Voiceprint enrolled.")
        else:
            self.voice_status.setText("No voiceprint enrolled. The next launch will require enrollment again.")

    def _save(self) -> None:
        self._config.setdefault("app", {})["local_only"] = self.local_only.isChecked()
        self._config.setdefault("translate", {})["provider"] = self.translate_provider.text().strip()
        self._config.setdefault("suggest", {})["provider"] = self.suggest_provider.text().strip()
        key = self.cloud_key.text().strip()
        if key:
            set_secret(self._config["llm"]["cloud_api_key_credential"], key)
        save_user_config(self._config, self._data_dir)

    def _start_reenroll(self) -> None:
        if self._enroll_thread is not None:
            self.voice_status.setText("Voice recording in progress…")
            return
        self.reenroll_button.setEnabled(False)
        self.delete_voice_button.setEnabled(False)
        self.voice_status.setText("Recording for 5 seconds… read aloud near the microphone.")

        sample_rate = int(self._config.get("audio", {}).get("sample_rate", 16000))
        self._enroll_thread = QThread(self)
        self._enroll_worker = EnrollmentWorker(
            self._profile_path(),
            sample_rate,
            self._config.get("audio", {}).get("device"),
            identifier=self._identifier(),
        )
        self._enroll_worker.moveToThread(self._enroll_thread)
        self._enroll_thread.started.connect(self._enroll_worker.run_enrollment)
        self._enroll_worker.finished.connect(
            self._on_reenroll_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self._enroll_worker.finished.connect(self._enroll_thread.quit)
        self._enroll_worker.finished.connect(self._enroll_worker.deleteLater)
        self._enroll_thread.finished.connect(self._release_enroll_thread)
        self._enroll_thread.finished.connect(self._enroll_thread.deleteLater)
        self._enroll_thread.start()

    def _on_reenroll_finished(self, result: EnrollmentOutcome) -> None:
        self.voice_status.setText(result.message)
        self.reenroll_button.setEnabled(True)
        self.delete_voice_button.setEnabled(True)

    def _release_enroll_thread(self) -> None:
        # Keep Python references until the worker thread has stopped. Dropping
        # them in the finished slot lets GC destroy the QObject on the GUI
        # thread while deleteLater is still pending on the worker thread.
        self._enroll_thread = None
        self._enroll_worker = None

    def _delete_voiceprint(self) -> None:
        if self._enroll_thread is not None:
            self.voice_status.setText("Voice recording in progress…")
            return
        try:
            self._identifier().delete_profile()
        except Exception as exc:  # noqa: BLE001
            self.voice_status.setText(str(exc) or exc.__class__.__name__)
            return
        self.voice_status.setText("Voiceprint deleted. The next launch will require enrollment again.")
