from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget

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
from phone_assistant.shared.qt_setup import configure_qt_app
from phone_assistant.speaker.identifier import SpeakerIdentifier
from phone_assistant.suggestion.service import SuggestionService
from phone_assistant.transcription.providers.cloud import CloudAsrProvider
from phone_assistant.transcription.providers.mock import MockAsrProvider
from phone_assistant.transcription.service import TranscriptionService
from phone_assistant.transcription.worker import TranscriptionWorkerSupervisor
from phone_assistant.translation.service import TranslationService
from phone_assistant.ui.bridge import EventBridge
from phone_assistant.ui.call_window.window import CallWindow
from phone_assistant.ui.hotkeys import HotkeyManager
from phone_assistant.ui.main_window import MainWindow
from phone_assistant.ui.memory_window.window import MemoryWindow
from phone_assistant.ui.review_window.window import ReviewWindow
from phone_assistant.ui.settings_window.window import SettingsWindow
from phone_assistant.ui.setup_wizard.wizard import SetupWizard


@dataclass
class AppBundle:
    app: QApplication
    main_window: MainWindow


def _setup_marker(data_dir: Path) -> Path:
    return data_dir / ".setup_complete"


def _needs_setup_wizard(data_dir: Path) -> bool:
    if os.environ.get("PHONE_ASSISTANT_SKIP_WIZARD") == "1":
        return False
    return not _setup_marker(data_dir).exists()


def _ensure_speaker_profile(data_dir: Path) -> None:
    path = data_dir / "speaker_profile.npy"
    if not path.exists():
        np.save(path, np.ones(8, dtype=np.float32))


def _mark_setup_complete(data_dir: Path) -> None:
    _setup_marker(data_dir).write_text("ok", encoding="utf-8")


def _run_setup_wizard(parent: QWidget, config: dict, data_dir: Path) -> None:
    wizard = SetupWizard(config, data_dir, parent=parent)
    wizard.setWindowModality(Qt.WindowModality.ApplicationModal)
    wizard.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    wizard.resize(720, 520)
    wizard.show()
    wizard.raise_()
    wizard.activateWindow()
    QApplication.processEvents()
    wizard.exec()
    _ensure_speaker_profile(data_dir)
    _mark_setup_complete(data_dir)


def _warmup_transcription(transcription: TranscriptionService) -> None:
    try:
        transcription.warmup()
    except Exception:
        logging.getLogger(__name__).exception("ASR boot warmup failed")


def _build_llm_router(config: dict, provider_name: str, timeout_ms: int) -> LLMRouter:
    local_only = config.get("app", {}).get("local_only", False)
    if os.environ.get("PHONE_ASSISTANT_MOCK") == "1":
        mock = MockLLMProvider("mock")
        return LLMRouter(primary=mock, fallback=None, local_only=True, timeout_ms=timeout_ms)
    ollama = OllamaProvider(config["llm"]["ollama_base_url"])
    if local_only:
        return LLMRouter(primary=ollama, fallback=None, local_only=True, timeout_ms=timeout_ms)
    cloud_key = get_secret(config["llm"]["cloud_api_key_credential"])
    cloud = OpenAICompatibleProvider(config["llm"]["cloud_base_url"], cloud_key, "cloud")
    if provider_name == "local":
        primary, fallback = ollama, cloud
    else:
        primary, fallback = cloud, ollama
    return LLMRouter(primary=primary, fallback=fallback, local_only=local_only, timeout_ms=timeout_ms)


def build_app() -> AppBundle:
    config = load_config()
    data_dir = Path(config["app"]["resolved_data_dir"])
    setup_logging(logs_dir(data_dir))
    run_self_check(config, data_dir)
    _ensure_speaker_profile(data_dir)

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
    if worker is not None:
        threading.Thread(
            target=_warmup_transcription,
            args=(transcription,),
            name="asr-boot-warmup",
            daemon=True,
        ).start()
    translation = TranslationService(translate_router, config)
    suggestion = SuggestionService(suggest_router, config, memory_retriever)
    clarification = ClarificationService()
    speaker = SpeakerIdentifier(data_dir / "speaker_profile.npy")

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

    main = MainWindow(
        call_session=session,
        bridge=bridge,
        call_window=CallWindow(confidence_threshold=config["asr"]["confidence_threshold"]),
        memory_window=MemoryWindow(importer, approval),
        settings_window=SettingsWindow(config, data_dir),
        review_window=ReviewWindow(review),
        hotkeys=hotkeys,
    )
    main.show()
    QApplication.processEvents()

    if _needs_setup_wizard(data_dir):
        _run_setup_wizard(main, config, data_dir)
    else:
        _ensure_speaker_profile(data_dir)

    main.raise_()
    main.activateWindow()
    main._call_window.raise_()  # noqa: SLF001
    return AppBundle(app=qt_app, main_window=main)