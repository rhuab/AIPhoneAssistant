from __future__ import annotations

import threading
from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from phone_assistant.call.events import CallEvent, SpeakerRole
from phone_assistant.call.session import CallSession
from phone_assistant.ui.bridge import EventBridge
from phone_assistant.ui.call_window.window import CallPage
from phone_assistant.ui.hotkeys import HotkeyManager
from phone_assistant.ui.memory_window.window import MemoryPage
from phone_assistant.ui.review_window.window import ReviewPage
from phone_assistant.ui.settings_window.window import SettingsPage
from phone_assistant.ui.setup_wizard.wizard import SetupPage

_PAGE_INDEX = {
    "call": 0,
    "memory": 1,
    "review": 2,
    "settings": 3,
}
_COMPACT_SIZE = (560, 380)


class MainWindow(QMainWindow):
    def __init__(
        self,
        call_session: CallSession,
        bridge: EventBridge,
        call_page: CallPage,
        memory_page: MemoryPage,
        settings_page: SettingsPage,
        review_page: ReviewPage,
        setup_page: SetupPage,
        hotkeys: HotkeyManager,
        needs_setup: bool = False,
        on_setup_finished: Callable[[], None] | None = None,
        features_ready: bool = True,
    ) -> None:
        super().__init__()
        self._session = call_session
        self._bridge = bridge
        self._call_page = call_page
        self._memory_page = memory_page
        self._settings_page = settings_page
        self._review_page = review_page
        self._setup_page = setup_page
        self._hotkeys = hotkeys
        self._on_setup_finished = on_setup_finished
        self._hotkeys_bound = False
        self._setup_complete = not needs_setup
        self._features_ready = features_ready
        self._compact = False
        self._always_on_top = True
        self._always_on_top_preference = True
        self._normal_size = None
        self.setWindowTitle("AIPhoneAssistant")
        self.resize(960, 640)
        self._build_ui()
        self._wire_events()
        self._call_page.set_recording(False)
        self.set_always_on_top(True)
        self._apply_features_ready()
        if not self._features_ready:
            self.show_page("warmup")
        elif needs_setup:
            self.show_page("setup")
        else:
            self.show_page("call")

    def _build_ui(self) -> None:
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedWidget()
        self._tabs = QTabWidget()
        self._tabs.addTab(self._call_page, "Call")
        self._tabs.addTab(self._memory_page, "Memory")
        self._tabs.addTab(self._review_page, "Review")
        self._tabs.addTab(self._settings_page, "Settings")
        self._warmup_page = self._build_warmup_page()
        self._stack.addWidget(self._warmup_page)
        self._stack.addWidget(self._setup_page)
        self._stack.addWidget(self._tabs)
        layout.addWidget(self._stack)
        self.setCentralWidget(central)
        self._tabs.currentChanged.connect(self._on_tab_changed)

    def _wire_events(self) -> None:
        self._call_page.start_button.clicked.connect(self._start_call)
        self._call_page.stop_button.clicked.connect(self._stop_call)
        self._call_page.compact_toggle.toggled.connect(self.set_compact)
        self._call_page.always_on_top_toggle.toggled.connect(self._on_always_on_top_toggled)
        self._setup_page.setup_finished.connect(self._finish_setup)
        self._bridge.event_emitted.connect(self._on_event)

    def _wire_hotkeys(self) -> None:
        self._hotkeys.bind("regenerate", self._session.request_regenerate)
        self._hotkeys.bind("repeat_request", lambda: self._call_page.repeat_requested.emit())
        self._hotkeys.bind("shorter", lambda: self._call_page.shorter_requested.emit())
        self._hotkeys.bind("i_am_speaking", lambda: self._session.set_speaker_override(SpeakerRole.ME))

    def _build_warmup_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.addStretch()
        self.warmup_label = QLabel("Loading ASR model…")
        self.warmup_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.warmup_label.setWordWrap(True)
        layout.addWidget(self.warmup_label)
        layout.addStretch()
        return page

    def set_warmup_status(self, message: str) -> None:
        self.warmup_label.setText(message or "Loading ASR model…")

    def set_asr_ready(self, ready: bool, message: str = "") -> None:
        if not ready:
            detail = message or "ASR model warmup failed."
            self.warmup_label.setText(detail)
            QMessageBox.critical(self, "ASR warmup failed", detail)
            app = QApplication.instance()
            if app is not None:
                app.quit()
            else:
                self.close()
            return
        self._features_ready = True
        self.warmup_label.setText("ASR model ready.")
        self._apply_features_ready()
        if self._setup_complete:
            self.show_page("call")
        else:
            self.show_page("setup")
        if self.isVisible() and not self._hotkeys_bound:
            self._wire_hotkeys()
            self._hotkeys_bound = True

    def _apply_features_ready(self) -> None:
        self._call_page.set_ready(self._features_ready)
        self._tabs.setEnabled(self._features_ready)
        self._setup_page.setEnabled(self._features_ready)

    def show_page(self, name: str) -> None:
        if not self._features_ready:
            self._stack.setCurrentWidget(self._warmup_page)
            return
        if name == "warmup":
            self._stack.setCurrentWidget(self._warmup_page)
            return
        if name == "setup":
            self._stack.setCurrentWidget(self._setup_page)
            return
        if not self._setup_complete:
            self._stack.setCurrentWidget(self._setup_page)
            return
        index = _PAGE_INDEX.get(name)
        if index is None:
            return
        self._stack.setCurrentWidget(self._tabs)
        self._tabs.setCurrentIndex(index)

    def current_page(self) -> str:
        if self._stack.currentWidget() is self._warmup_page:
            return "warmup"
        if self._stack.currentWidget() is self._setup_page:
            return "setup"
        for name, index in _PAGE_INDEX.items():
            if self._tabs.currentIndex() == index:
                return name
        return "call"

    def set_compact(self, enabled: bool) -> None:
        if not self._setup_complete or not self._features_ready:
            return
        self._compact = enabled
        self._call_page.set_compact(enabled)
        self._tabs.tabBar().setVisible(not enabled)
        if enabled:
            self.show_page("call")
            if self._normal_size is None:
                self._normal_size = self.size()
            self.resize(*_COMPACT_SIZE)
            self.set_always_on_top(True)
        elif self._normal_size is not None:
            self.resize(self._normal_size)
            self._normal_size = None
            if not self._session.is_running:
                self.set_always_on_top(self._always_on_top_preference)

    def set_always_on_top(self, enabled: bool) -> None:
        self._always_on_top = enabled
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, enabled)
        if self._call_page.always_on_top_toggle.isChecked() != enabled:
            self._call_page.always_on_top_toggle.blockSignals(True)
            self._call_page.always_on_top_toggle.setChecked(enabled)
            self._call_page.always_on_top_toggle.blockSignals(False)
        if was_visible:
            self.show()

    def _on_always_on_top_toggled(self, enabled: bool) -> None:
        if self._session.is_running or self._compact:
            self.set_always_on_top(True)
            return
        self._always_on_top_preference = enabled
        self.set_always_on_top(enabled)

    def _on_tab_changed(self, index: int) -> None:
        if index == _PAGE_INDEX["memory"]:
            self._memory_page.refresh()

    def _finish_setup(self) -> None:
        if not self._features_ready:
            return
        if self._on_setup_finished is not None:
            self._on_setup_finished()
        self._setup_complete = True
        self.show_page("call")

    def _start_call(self) -> None:
        if not self._features_ready:
            return
        try:
            session_id = self._session.start()
        except Exception:
            self._call_page.set_recording(False)
            raise
        self._review_page.set_session(session_id)
        self._call_page.set_recording(True)
        self.set_always_on_top(True)

    def _stop_call(self) -> None:
        self._call_page.set_recording(False)
        threading.Thread(target=self._session.stop, name="call-stop", daemon=True).start()
        if not self._compact:
            self.set_always_on_top(self._always_on_top_preference)

    def _on_event(self, event: CallEvent) -> None:
        if event.kind == "transcript":
            self._call_page.handle_transcript(event.payload)
        elif event.kind == "translation":
            self._call_page.handle_translation(event.payload)
        elif event.kind == "suggestion":
            self._call_page.handle_suggestion(event.payload)
        elif event.kind == "clarification":
            self._call_page.handle_clarification(event.payload)
        elif event.kind == "status":
            self._call_page.handle_status(event.payload)

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        if self._features_ready and not self._hotkeys_bound:
            self._wire_hotkeys()
            self._hotkeys_bound = True

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._session.is_running:
            answer = QMessageBox.question(self, "Exit", "A call is still active. Exit anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._hotkeys.clear()
        self._session.stop()
        self._call_page.set_recording(False)
        event.accept()
