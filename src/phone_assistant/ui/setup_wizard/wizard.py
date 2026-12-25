from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from phone_assistant.capture.enrollment import record_enrollment
from phone_assistant.capture.sound_check import SoundCheckResult, run_sound_check
from phone_assistant.settings.self_check import run_self_check
from phone_assistant.speaker.identifier import SpeakerIdentifier


@dataclass(slots=True)
class EnrollmentOutcome:
    ok: bool
    message: str


class SoundCheckWorker(QObject):
    finished = Signal(object)

    def __init__(self, device: int | str | None) -> None:
        super().__init__()
        self._device = device

    @Slot()
    def run_check(self) -> None:
        try:
            result = run_sound_check(device=self._device)
        except Exception as exc:  # noqa: BLE001
            result = SoundCheckResult(False, 0.0, f"Sound check failed: {exc}")
        self.finished.emit(result)


class EnrollmentWorker(QObject):
    finished = Signal(object)

    def __init__(
        self,
        profile_path: Path,
        sample_rate: int,
        device: int | str | None,
        identifier: SpeakerIdentifier | None = None,
    ) -> None:
        super().__init__()
        self._profile_path = profile_path
        self._sample_rate = sample_rate
        self._device = device
        self._identifier = identifier

    @Slot()
    def run_enrollment(self) -> None:
        try:
            recording = record_enrollment(
                seconds=5.0,
                sample_rate=self._sample_rate,
                device=self._device,
            )
        except Exception as exc:  # noqa: BLE001
            self.finished.emit(EnrollmentOutcome(False, f"Voice recording failed: {exc}"))
            return
        if not recording.ok:
            self.finished.emit(EnrollmentOutcome(False, recording.message))
            return
        if recording.samples is None:
            self.finished.emit(EnrollmentOutcome(False, recording.message or "No audio buffer returned from the microphone."))
            return
        identifier = self._identifier or SpeakerIdentifier(self._profile_path)
        try:
            identifier.enroll_samples(recording.samples, self._sample_rate)
        except ValueError as exc:
            self.finished.emit(EnrollmentOutcome(False, str(exc)))
            return
        except Exception as exc:  # noqa: BLE001
            self.finished.emit(EnrollmentOutcome(False, f"Voice enrollment failed: {exc}"))
            return
        if not identifier.is_enrolled:
            self.finished.emit(EnrollmentOutcome(False, "Voice enrollment did not produce a valid profile."))
            return
        self.finished.emit(EnrollmentOutcome(True, "Voice enrollment saved."))


class SetupPage(QWidget):
    setup_finished = Signal()

    def __init__(
        self,
        config: dict,
        data_dir: Path,
        parent=None,  # noqa: ANN001
        speaker_identifier: SpeakerIdentifier | None = None,
    ) -> None:
        super().__init__(parent)
        self._config = config
        self._data_dir = data_dir
        self._speaker_identifier = speaker_identifier
        self._sound_thread: QThread | None = None
        self._sound_worker: SoundCheckWorker | None = None
        self._sound_button: QPushButton | None = None
        self._enroll_thread: QThread | None = None
        self._enroll_worker: EnrollmentWorker | None = None
        self._enroll_button: QPushButton | None = None
        self._step_index = 0

        root = QVBoxLayout(self)
        self.title_label = QLabel("First-time Setup")
        root.addWidget(self.title_label)

        self._steps = QStackedWidget()
        self._steps.addWidget(self._check_page())
        self._steps.addWidget(self._sound_page())
        self._steps.addWidget(self._voice_page())
        root.addWidget(self._steps)

        buttons = QHBoxLayout()
        self.back_button = QPushButton("Back")
        self.next_button = QPushButton("Next")
        self.finish_button = QPushButton("Finish")
        buttons.addWidget(self.back_button)
        buttons.addStretch()
        buttons.addWidget(self.next_button)
        buttons.addWidget(self.finish_button)
        root.addLayout(buttons)

        self.back_button.clicked.connect(self._go_back)
        self.next_button.clicked.connect(self._go_next)
        self.finish_button.clicked.connect(self.setup_finished.emit)
        self._sync_step()

    def _profile_path(self) -> Path:
        return self._data_dir / "speaker_profile.npz"

    def _identifier(self) -> SpeakerIdentifier:
        if self._speaker_identifier is not None:
            return self._speaker_identifier
        return SpeakerIdentifier(self._profile_path())

    def _is_enrolled(self) -> bool:
        return self._identifier().is_enrolled

    def _check_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Environment Check"))
        result = run_self_check(self._config, self._data_dir)
        text = "\n".join(result.messages + result.warnings)
        self.check_result = QLabel(text or "Check complete.")
        self.check_result.setWordWrap(True)
        layout.addWidget(self.check_result)
        layout.addStretch()
        return page

    def _sound_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Sound Check"))
        self._sound_result = QLabel("Click the button and speak near the mic for about 3 seconds.")
        self._sound_result.setWordWrap(True)
        self._sound_button = QPushButton("Run sound check")
        self._sound_button.clicked.connect(self._start_sound_check)
        layout.addWidget(self._sound_result)
        layout.addWidget(self._sound_button)
        layout.addStretch()
        return page

    def _voice_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(QLabel("Voice Enrollment"))
        instruction = QLabel("Read aloud for 5 seconds so the assistant can recognize your voice.")
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        if self._is_enrolled():
            initial = "A voice profile is already enrolled. You can record again."
        else:
            initial = "Click the button and read aloud for 5 seconds."
        self._enroll_result = QLabel(initial)
        self._enroll_result.setWordWrap(True)
        self._enroll_button = QPushButton("Record voice (5 seconds)")
        self._enroll_button.clicked.connect(self._start_enrollment)
        layout.addWidget(self._enroll_result)
        layout.addWidget(self._enroll_button)
        layout.addStretch()
        return page

    def _go_back(self) -> None:
        if self._step_index > 0:
            self._step_index -= 1
            self._sync_step()

    def _go_next(self) -> None:
        if self._step_index < self._steps.count() - 1:
            self._step_index += 1
            self._sync_step()

    def _sync_step(self) -> None:
        self._steps.setCurrentIndex(self._step_index)
        last = self._step_index == self._steps.count() - 1
        self.back_button.setEnabled(self._step_index > 0)
        self.next_button.setVisible(not last)
        self.finish_button.setVisible(last)
        self.finish_button.setEnabled(last and self._is_enrolled())

    def _start_sound_check(self) -> None:
        if self._sound_thread is not None:
            self._sound_result.setText("Sound check in progress…")
            return
        if self._sound_button is not None:
            self._sound_button.setEnabled(False)
        self._sound_result.setText("Recording for 3 seconds… keep the phone near the microphone.")

        self._sound_thread = QThread(self)
        self._sound_worker = SoundCheckWorker(self._config["audio"].get("device"))
        self._sound_worker.moveToThread(self._sound_thread)
        self._sound_thread.started.connect(self._sound_worker.run_check)
        self._sound_worker.finished.connect(
            self._on_sound_check_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self._sound_worker.finished.connect(self._sound_thread.quit)
        self._sound_worker.finished.connect(self._sound_worker.deleteLater)
        self._sound_thread.finished.connect(self._release_sound_thread)
        self._sound_thread.finished.connect(self._sound_thread.deleteLater)
        self._sound_thread.start()

    def _on_sound_check_finished(self, result: SoundCheckResult) -> None:
        self._sound_result.setText(result.message)
        if self._sound_button is not None:
            self._sound_button.setEnabled(True)

    def _release_sound_thread(self) -> None:
        # Keep Python references until the worker thread has stopped. Dropping
        # them in the finished slot lets GC destroy the QObject on the GUI
        # thread while deleteLater is still pending on the worker thread.
        self._sound_thread = None
        self._sound_worker = None

    def _start_enrollment(self) -> None:
        if self._enroll_thread is not None:
            self._enroll_result.setText("Voice recording in progress…")
            return
        if self._enroll_button is not None:
            self._enroll_button.setEnabled(False)
        self.finish_button.setEnabled(False)
        self._enroll_result.setText("Recording for 5 seconds… read aloud near the microphone.")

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
            self._on_enrollment_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self._enroll_worker.finished.connect(self._enroll_thread.quit)
        self._enroll_worker.finished.connect(self._enroll_worker.deleteLater)
        self._enroll_thread.finished.connect(self._release_enroll_thread)
        self._enroll_thread.finished.connect(self._enroll_thread.deleteLater)
        self._enroll_thread.start()

    def _on_enrollment_finished(self, result: EnrollmentOutcome) -> None:
        self._enroll_result.setText(result.message)
        if self._enroll_button is not None:
            self._enroll_button.setEnabled(True)
        self._sync_step()

    def _release_enroll_thread(self) -> None:
        # Keep Python references until the worker thread has stopped. Dropping
        # them in the finished slot lets GC destroy the QObject on the GUI
        # thread while deleteLater is still pending on the worker thread.
        self._enroll_thread = None
        self._enroll_worker = None
