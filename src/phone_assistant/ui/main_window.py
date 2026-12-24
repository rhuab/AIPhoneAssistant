from __future__ import annotations

import threading

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMainWindow, QMessageBox

from phone_assistant.call.events import CallEvent, SpeakerRole
from phone_assistant.call.session import CallSession
from phone_assistant.ui.bridge import EventBridge
from phone_assistant.ui.call_window.window import CallWindow
from phone_assistant.ui.hotkeys import HotkeyManager
from phone_assistant.ui.memory_window.window import MemoryWindow
from phone_assistant.ui.review_window.window import ReviewWindow
from phone_assistant.ui.settings_window.window import SettingsWindow


class MainWindow(QMainWindow):
    def __init__(
        self,
        call_session: CallSession,
        bridge: EventBridge,
        call_window: CallWindow,
        memory_window: MemoryWindow,
        settings_window: SettingsWindow,
        review_window: ReviewWindow,
        hotkeys: HotkeyManager,
    ) -> None:
        super().__init__()
        self._session = call_session
        self._bridge = bridge
        self._call_window = call_window
        self._memory_window = memory_window
        self._settings_window = settings_window
        self._review_window = review_window
        self._hotkeys = hotkeys
        self._hotkeys_bound = False
        self.setWindowTitle("AIPhoneAssistant")
        self.resize(960, 640)
        self._build_menu()
        self._wire_events()
        self._call_window.set_recording(False)
        self._call_window.show()

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("Windows")
        for label, slot in [
            ("Call", self._call_window.show),
            ("Memory", self._memory_window.show),
            ("Review", self._review_window.show),
            ("Settings", self._settings_window.show),
        ]:
            action = QAction(label, self)
            action.triggered.connect(slot)
            menu.addAction(action)

    def _wire_events(self) -> None:
        self._call_window.start_button.clicked.connect(self._start_call)
        self._call_window.stop_button.clicked.connect(self._stop_call)
        self._bridge.event_emitted.connect(self._on_event)

    def _wire_hotkeys(self) -> None:
        self._hotkeys.bind("regenerate", self._session.request_regenerate)
        self._hotkeys.bind("repeat_request", lambda: self._call_window.repeat_requested.emit())
        self._hotkeys.bind("shorter", lambda: self._call_window.shorter_requested.emit())
        self._hotkeys.bind("i_am_speaking", lambda: self._session.set_speaker_override(SpeakerRole.ME))

    def _start_call(self) -> None:
        try:
            session_id = self._session.start()
        except Exception:
            self._call_window.set_recording(False)
            raise
        self._review_window.set_session(session_id)
        self._call_window.set_recording(True)

    def _stop_call(self) -> None:
        self._call_window.set_recording(False)
        threading.Thread(target=self._session.stop, name="call-stop", daemon=True).start()

    def _on_event(self, event: CallEvent) -> None:
        if event.kind == "transcript":
            self._call_window.handle_transcript(event.payload)
        elif event.kind == "translation":
            self._call_window.handle_translation(event.payload)
        elif event.kind == "suggestion":
            self._call_window.handle_suggestion(event.payload)
        elif event.kind == "clarification":
            self._call_window.handle_clarification(event.payload)
        elif event.kind == "status":
            self._call_window.handle_status(event.payload)

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        if not self._hotkeys_bound:
            self._wire_hotkeys()
            self._hotkeys_bound = True

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._session.session_id:
            answer = QMessageBox.question(self, "Exit", "A call may still be active. Exit anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._hotkeys.clear()
        self._session.stop()
        self._call_window.set_recording(False)
        event.accept()