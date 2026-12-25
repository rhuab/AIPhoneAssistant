from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox

from phone_assistant.call.events import CallEvent, SpeakerRole, TranscriptLine
from phone_assistant.memory.approval import MemoryApprovalService
from phone_assistant.memory.importer import MemoryImporter
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.ui.bridge import EventBridge
from phone_assistant.ui.call_window.window import CallPage
from phone_assistant.ui.hotkeys import HotkeyManager
from phone_assistant.ui.main_window import MainWindow
from phone_assistant.ui.memory_window.window import MemoryPage
from phone_assistant.ui.review_window.window import ReviewPage
from phone_assistant.ui.settings_window.window import SettingsPage
from phone_assistant.ui.setup_wizard.wizard import SetupPage


class _FakeSession:
    def __init__(self) -> None:
        self.session_id: str | None = None
        self.is_running = False

    def start(self) -> str:
        self.is_running = True
        self.session_id = "session-1"
        return self.session_id

    def stop(self) -> None:
        self.is_running = False

    def request_regenerate(self) -> None:
        return None


class _FakeReview:
    def review_session(self, session_id: str, rerecord_samples=None):  # noqa: ANN001
        raise AssertionError("review should not run in this test")

    def persist_suggestions(self, suggestions):  # noqa: ANN001
        return []


def _config() -> dict:
    return {
        "app": {"local_only": True},
        "audio": {"device": None},
        "llm": {"ollama_base_url": "http://127.0.0.1:11434/v1", "cloud_api_key_credential": "k"},
        "translate": {"provider": "local"},
        "suggest": {"provider": "local"},
    }


def _make_window(qtbot, tmp_path: Path, needs_setup: bool = False) -> MainWindow:
    repo = MemoryRepository(tmp_path / "data.db")
    window = MainWindow(
        call_session=_FakeSession(),  # type: ignore[arg-type]
        bridge=EventBridge(),
        call_page=CallPage(),
        memory_page=MemoryPage(MemoryImporter(repo), MemoryApprovalService(repo)),
        settings_page=SettingsPage(_config(), tmp_path),
        review_page=ReviewPage(_FakeReview()),  # type: ignore[arg-type]
        setup_page=SetupPage(_config(), tmp_path),
        hotkeys=HotkeyManager({}),
        needs_setup=needs_setup,
    )
    qtbot.addWidget(window)
    window.show()
    return window


def test_main_window_is_the_only_application_window(qtbot, tmp_path):
    # Pages are embedded children; only MainWindow is a top-level application window.
    window = _make_window(qtbot, tmp_path)
    assert window.isWindow()
    assert not window._call_page.isWindow()
    assert not window._memory_page.isWindow()
    assert not window._review_page.isWindow()
    assert not window._settings_page.isWindow()
    assert not window._setup_page.isWindow()
    top_levels = [widget for widget in QApplication.topLevelWidgets() if widget.isVisible()]
    assert window in top_levels
    assert window._call_page not in top_levels


def test_navigation_switches_pages_inside_main_window(qtbot, tmp_path):
    # In-window navigation shows memory, review, and settings without opening new windows.
    window = _make_window(qtbot, tmp_path)
    assert window.current_page() == "call"
    window.show_page("memory")
    assert window.current_page() == "memory"
    window.show_page("review")
    assert window.current_page() == "review"
    window.show_page("settings")
    assert window.current_page() == "settings"
    window.show_page("call")
    assert window.current_page() == "call"


def test_call_events_update_while_another_page_is_visible(qtbot, tmp_path):
    # Captions keep updating on the call page even when the user is looking at Memory.
    window = _make_window(qtbot, tmp_path)
    window.show_page("memory")
    window._on_event(
        CallEvent(
            "transcript",
            TranscriptLine(
                line_id="1",
                speaker=SpeakerRole.REMOTE,
                text_en="Tell me about yourself",
                is_partial=False,
            ),
        )
    )
    window.show_page("call")
    assert "Tell me about yourself" in window._call_page.transcript_view.toPlainText()


def test_compact_mode_hides_navigation_and_keeps_call_usable(qtbot, tmp_path):
    # Compact mode hides the tab bar and suggestion list, and leaves captions visible.
    window = _make_window(qtbot, tmp_path)
    window.show_page("memory")
    window.set_compact(True)
    assert window.current_page() == "call"
    assert window._tabs.tabBar().isHidden()
    assert window._call_page.suggestion_list.isHidden()
    assert window._call_page.transcript_view.isVisible()
    window.set_compact(False)
    assert not window._tabs.tabBar().isHidden()


def test_warmup_blocks_features_until_asr_is_ready(qtbot, tmp_path):
    # Process startup keeps every feature page locked until ASR warmup finishes.
    repo = MemoryRepository(tmp_path / "data.db")
    window = MainWindow(
        call_session=_FakeSession(),  # type: ignore[arg-type]
        bridge=EventBridge(),
        call_page=CallPage(),
        memory_page=MemoryPage(MemoryImporter(repo), MemoryApprovalService(repo)),
        settings_page=SettingsPage(_config(), tmp_path),
        review_page=ReviewPage(_FakeReview()),  # type: ignore[arg-type]
        setup_page=SetupPage(_config(), tmp_path),
        hotkeys=HotkeyManager({}),
        features_ready=False,
    )
    qtbot.addWidget(window)
    window.show()
    assert window.current_page() == "warmup"
    window.show_page("call")
    assert window.current_page() == "warmup"
    assert not window._call_page.start_button.isEnabled()
    assert not window._tabs.isEnabled()
    window.set_asr_ready(True)
    assert window.current_page() == "call"
    assert window._call_page.start_button.isEnabled()
    assert window._tabs.isEnabled()


def test_warmup_failure_prompts_and_quits(qtbot, tmp_path, monkeypatch):
    # After the final warmup failure the app shows an error and exits.
    repo = MemoryRepository(tmp_path / "data.db")
    window = MainWindow(
        call_session=_FakeSession(),  # type: ignore[arg-type]
        bridge=EventBridge(),
        call_page=CallPage(),
        memory_page=MemoryPage(MemoryImporter(repo), MemoryApprovalService(repo)),
        settings_page=SettingsPage(_config(), tmp_path),
        review_page=ReviewPage(_FakeReview()),  # type: ignore[arg-type]
        setup_page=SetupPage(_config(), tmp_path),
        hotkeys=HotkeyManager({}),
        features_ready=False,
    )
    qtbot.addWidget(window)
    window.show()
    prompts: list[str] = []
    quit_called = {"value": False}

    def _critical(_parent, _title, message):  # noqa: ANN001
        prompts.append(message)
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "critical", _critical)
    app = QApplication.instance()
    assert app is not None
    monkeypatch.setattr(app, "quit", lambda: quit_called.__setitem__("value", True))
    window.set_asr_ready(False, "ASR warmup failed after 3 attempts: cuda missing")
    assert prompts == ["ASR warmup failed after 3 attempts: cuda missing"]
    assert quit_called["value"] is True
    assert window.current_page() == "warmup"
    assert not window._call_page.start_button.isEnabled()


def test_setup_blocks_other_pages_until_finished(qtbot, tmp_path, same_voice):
    # First-run setup stays inside the main window and unlocks the call page on Finish.
    finished = {"called": False}

    def _mark_done() -> None:
        finished["called"] = True

    identifier = SpeakerIdentifier(tmp_path / "speaker_profile.npz")
    repo = MemoryRepository(tmp_path / "data.db")
    setup_page = SetupPage(_config(), tmp_path, speaker_identifier=identifier)
    window = MainWindow(
        call_session=_FakeSession(),  # type: ignore[arg-type]
        bridge=EventBridge(),
        call_page=CallPage(),
        memory_page=MemoryPage(MemoryImporter(repo), MemoryApprovalService(repo)),
        settings_page=SettingsPage(_config(), tmp_path, identifier),
        review_page=ReviewPage(_FakeReview()),  # type: ignore[arg-type]
        setup_page=setup_page,
        hotkeys=HotkeyManager({}),
        needs_setup=True,
        on_setup_finished=_mark_done,
    )
    qtbot.addWidget(window)
    window.show()
    assert window.current_page() == "setup"
    window.show_page("call")
    assert window.current_page() == "setup"
    setup_page.next_button.click()
    setup_page.next_button.click()
    assert setup_page.finish_button.isVisible()
    assert not setup_page.finish_button.isEnabled()
    setup_page.finish_button.click()
    assert not finished["called"]
    assert window.current_page() == "setup"

    identifier.enroll_samples(same_voice[: 16000 * 14], 16000)
    setup_page._sync_step()
    assert setup_page.finish_button.isEnabled()
    setup_page.finish_button.click()
    assert finished["called"]
    assert window.current_page() == "call"


def test_close_exits_without_prompt_when_idle(qtbot, tmp_path):
    # Closing the main window is the application exit path when no call is recording.
    window = _make_window(qtbot, tmp_path)
    window.close()
    assert not window.isVisible()


def test_close_asks_when_call_is_recording(qtbot, tmp_path, monkeypatch):
    # An active recording asks for confirmation before the main window closes.
    window = _make_window(qtbot, tmp_path)
    window._session.start()
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.No,
    )
    window.close()
    assert window.isVisible()
    monkeypatch.setattr(
        QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    window.close()
    assert not window.isVisible()
    assert not window._session.is_running
