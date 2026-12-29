from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QSplashScreen

from phone_assistant.call.session import CallSession
from phone_assistant.call.store import CallStore
from phone_assistant.clarification.service import ClarificationService
from phone_assistant.llm.providers.mock import MockLLMProvider
from phone_assistant.llm.providers.ollama import OllamaProvider
from phone_assistant.llm.providers.openai_compatible import OpenAICompatibleProvider
from phone_assistant.llm.router import LLMRouter
from phone_assistant.memory.approval import MemoryApprovalService
from phone_assistant.memory.glossary import GlossaryService
from phone_assistant.memory.importer import MemoryImporter
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.memory.retrieval import MemoryRetriever
from phone_assistant.review.service import ReviewService
from phone_assistant.settings.config import load_config
from phone_assistant.settings.credentials import get_secret
from phone_assistant.settings.self_check import run_self_check
from phone_assistant.shared import database_path, logs_dir, recordings_dir, setup_logging
from phone_assistant.shared.qt_setup import configure_qt_app, prepare_qt_platform
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.suggestion.service import SuggestionService
from phone_assistant.transcription.providers.cloud import CloudAsrProvider
from phone_assistant.transcription.providers.mock import MockAsrProvider
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.transcription.worker import TranscriptionWorkerSupervisor
from phone_assistant.translation.service import TranslationService
from phone_assistant.ui.bridge import EventBridge, WarmupBridge
from phone_assistant.ui.call_window.window import CallPage
from phone_assistant.ui.hotkeys import HotkeyManager
from phone_assistant.ui.main_window import MainWindow
from phone_assistant.ui.memory_window.window import MemoryPage
from phone_assistant.ui.review_window.window import ReviewPage
from phone_assistant.ui.settings_window.window import SettingsPage
from phone_assistant.ui.setup_wizard.wizard import SetupPage


@dataclass
class AppBundle:
    app: QApplication
    main_window: MainWindow
    warmup_bridge: WarmupBridge | None = None


def _setup_marker(data_dir: Path) -> Path:
    return data_dir / ".setup_complete"


def _speaker_profile_path(data_dir: Path) -> Path:
    return data_dir / "speaker_profile.npz"


def _remove_legacy_speaker_profile(data_dir: Path) -> None:
    legacy = data_dir / "speaker_profile.npy"
    if legacy.exists():
        legacy.unlink()


def _needs_setup_wizard(data_dir: Path) -> bool:
    if os.environ.get("PHONE_ASSISTANT_SKIP_WIZARD") == "1":
        return False
    if not _setup_marker(data_dir).exists():
        return True
    return not SpeakerIdentifier(_speaker_profile_path(data_dir)).is_enrolled


def _mark_setup_complete(data_dir: Path) -> None:
    _setup_marker(data_dir).write_text("ok", encoding="utf-8")


def _complete_setup(data_dir: Path) -> None:
    _mark_setup_complete(data_dir)


_WARMUP_RETRIES = 2


def _warmup_transcription(
    transcription: TranscriptionService,
    on_finished: Callable[[bool, str], None],
    on_progress: Callable[[str], None] | None = None,
) -> None:
    last_error = "ASR warmup failed"
    attempts = 1 + _WARMUP_RETRIES
    for attempt in range(1, attempts + 1):
        if on_progress is not None:
            on_progress(f"Loading ASR model… ({attempt}/{attempts})")
        try:
            transcription.warmup()
        except Exception as exc:
            last_error = str(exc) or exc.__class__.__name__
            logging.getLogger(__name__).exception(
                "ASR boot warmup failed on attempt %s/%s", attempt, attempts
            )
            stop = getattr(transcription, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    logging.getLogger(__name__).exception("Failed to reset ASR after warmup error")
            continue
        on_finished(True, "")
        return
    on_finished(False, f"ASR warmup failed after {attempts} attempts: {last_error}")


def _build_llm_router(config: dict, provider_name: str, timeout_ms: int) -> LLMRouter:
    local_only = config.get("app", {}).get("local_only", False)
    if os.environ.get("PHONE_ASSISTANT_MOCK") == "1":
        mock = MockLLMProvider("mock")
        return LLMRouter(primary=mock, fallback=None, local_only=True, timeout_ms=timeout_ms)
    ollama = OllamaProvider(config["llm"]["ollama_base_url"], local_only=bool(local_only))
    if local_only:
        return LLMRouter(primary=ollama, fallback=None, local_only=True, timeout_ms=timeout_ms)
    cloud_key = get_secret(config["llm"]["cloud_api_key_credential"])
    if not cloud_key or not str(cloud_key).strip():
        # A missing key cannot succeed; keep the router local-only so live calls never hit the cloud.
        return LLMRouter(primary=ollama, fallback=None, local_only=True, timeout_ms=timeout_ms)
    cloud = OpenAICompatibleProvider(config["llm"]["cloud_base_url"], cloud_key, "cloud")
    if provider_name == "local":
        primary, fallback = ollama, cloud
    else:
        primary, fallback = cloud, ollama
    return LLMRouter(primary=primary, fallback=fallback, local_only=local_only, timeout_ms=timeout_ms)


def build_app() -> AppBundle:
    prepare_qt_platform()
    config = load_config()
    data_dir = Path(config["app"]["resolved_data_dir"])
    setup_logging(logs_dir(data_dir))
    self_check = run_self_check(config, data_dir)
    _remove_legacy_speaker_profile(data_dir)

    db_path = database_path(data_dir)
    rec_dir = recordings_dir(data_dir)
    memory_repo = MemoryRepository(db_path)
    memory_retriever = MemoryRetriever(memory_repo)
    glossary = GlossaryService(memory_repo)
    importer = MemoryImporter(memory_repo)
    approval = MemoryApprovalService(memory_repo)

    translate_router = _build_llm_router(config, config["translate"]["provider"], config["translate"]["timeout_ms"])
    suggest_router = _build_llm_router(config, config["suggest"]["provider"], config["suggest"]["timeout_ms"])

    mock_mode = os.environ.get("PHONE_ASSISTANT_MOCK") == "1"
    asr_local = MockAsrProvider() if mock_mode else None
    worker = None if mock_mode else TranscriptionWorkerSupervisor(config)
    cloud_asr = None
    local_only = bool(config.get("app", {}).get("local_only", False))
    if not mock_mode and not local_only:
        cloud_asr = CloudAsrProvider(
            base_url=config["llm"]["cloud_base_url"],
            api_key=get_secret(config["llm"]["cloud_api_key_credential"]),
            model="whisper-1",
        )
    transcription = TranscriptionService(
        config,
        local_provider=asr_local,
        cloud_provider=cloud_asr,
        hotwords=glossary.hotwords(),
        worker=worker,
    )
    translate_enabled = mock_mode or self_check.translate_available
    suggest_enabled = mock_mode or self_check.suggest_available
    if not translate_enabled:
        logging.getLogger(__name__).warning(
            "Translation LLM unavailable at startup; live translation disabled"
        )
    if not suggest_enabled:
        logging.getLogger(__name__).warning(
            "Suggestion LLM unavailable at startup; reply suggestions disabled"
        )
    translation = TranslationService(translate_router, config, enabled=translate_enabled)
    suggestion = SuggestionService(
        suggest_router, config, memory_retriever, enabled=suggest_enabled
    )
    clarification = ClarificationService()
    speaker = SpeakerIdentifier(_speaker_profile_path(data_dir))

    store = CallStore(db_path, rec_dir)
    bridge = EventBridge()
    session = CallSession(
        config=config,
        store=store,
        recordings_dir=rec_dir,
        transcription=transcription,
        translation=translation,
        suggestion=suggestion,
        clarification=clarification,
        speaker_identifier=speaker,
        on_event=bridge.emit_event,
    )
    review = ReviewService(store, memory_repo, transcription)
    hotkeys = HotkeyManager(config.get("hotkeys", {}))

    qt_app = QApplication([])
    configure_qt_app(qt_app)
    splash = QSplashScreen()
    splash.showMessage(
        "Starting AIPhoneAssistant…",
        Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
    )
    splash.show()
    qt_app.processEvents()

    needs_setup = _needs_setup_wizard(data_dir)
    main = MainWindow(
        call_session=session,
        bridge=bridge,
        call_page=CallPage(confidence_threshold=config["asr"]["confidence_threshold"]),
        memory_page=MemoryPage(importer, approval),
        settings_page=SettingsPage(config, data_dir, speaker),
        review_page=ReviewPage(review),
        setup_page=SetupPage(config, data_dir, speaker_identifier=speaker),
        hotkeys=hotkeys,
        needs_setup=needs_setup,
        on_setup_finished=lambda: _complete_setup(data_dir),
        features_ready=False,
    )
    warmup_bridge = WarmupBridge()
    warmup_bridge.progress.connect(
        main.set_warmup_status,
        Qt.ConnectionType.QueuedConnection,
    )
    warmup_bridge.finished.connect(
        main.set_asr_ready,
        Qt.ConnectionType.QueuedConnection,
    )
    splash.finish(main)
    main.show()
    main.raise_()
    main.activateWindow()
    main.set_always_on_top(True)
    qt_app.processEvents()
    logging.getLogger(__name__).info("Main window shown")
    threading.Thread(
        target=_warmup_transcription,
        args=(transcription, warmup_bridge.finished.emit, warmup_bridge.progress.emit),
        name="asr-boot-warmup",
        daemon=True,
    ).start()
    return AppBundle(app=qt_app, main_window=main, warmup_bridge=warmup_bridge)