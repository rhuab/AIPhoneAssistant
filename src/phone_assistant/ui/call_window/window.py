from __future__ import annotations

import html

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from phone_assistant.call.events import (
    ClarificationPayload,
    SpeakerRole,
    StatusPayload,
    SuggestionPayload,
    TranscriptLine,
    TranslationLine,
)


class CallPage(QWidget):
    regenerate_requested = Signal()
    repeat_requested = Signal()
    shorter_requested = Signal()

    def __init__(self, confidence_threshold: float = 0.55) -> None:
        super().__init__()
        self._compact = False
        self._ready = True
        self._recording = False
        self._confidence_threshold = confidence_threshold
        self._blocks: list[str] = []
        self._pending_partial_index: int | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        self.status_label = QLabel("Ready")
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.status_label)

        body = QHBoxLayout()
        left = QVBoxLayout()
        self.transcript_view = QTextEdit()
        self.transcript_view.setReadOnly(True)
        left.addWidget(QLabel("English + Chinese"))
        left.addWidget(self.transcript_view)

        right = QVBoxLayout()
        self.question_label = QLabel("Question")
        self.question_label.setTextFormat(Qt.TextFormat.PlainText)
        self.suggestion_list = QListWidget()
        self.keywords_label = QLabel("Keywords: -")
        self.keywords_label.setTextFormat(Qt.TextFormat.PlainText)
        self.basis_label = QLabel("Basis: -")
        self.basis_label.setTextFormat(Qt.TextFormat.PlainText)
        self.clarification_label = QLabel("")
        self.clarification_label.setTextFormat(Qt.TextFormat.PlainText)
        right.addWidget(self.question_label)
        right.addWidget(self.suggestion_list)
        right.addWidget(self.keywords_label)
        right.addWidget(self.basis_label)
        right.addWidget(self.clarification_label)

        body.addLayout(left, 3)
        body.addLayout(right, 2)
        root.addLayout(body)

        controls = QHBoxLayout()
        self.start_button = QPushButton("Start Call")
        self.stop_button = QPushButton("Stop Call")
        self.compact_toggle = QCheckBox("Compact mode")
        self.always_on_top_toggle = QCheckBox("Always on top")
        self.always_on_top_toggle.setChecked(True)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(self.compact_toggle)
        controls.addWidget(self.always_on_top_toggle)
        root.addLayout(controls)

        self.compact_toggle.toggled.connect(self.set_compact)
        self.set_recording(False)

    def set_ready(self, ready: bool) -> None:
        self._ready = ready
        self._sync_controls()
        if not ready:
            self.status_label.setText("Loading ASR model…")
        elif not self._recording:
            self.status_label.setText("Ready")

    def set_recording(self, recording: bool) -> None:
        self._recording = recording
        self._sync_controls()
        if recording:
            self.status_label.setText("Listening…")
        elif not self._ready:
            self.status_label.setText("Loading ASR model…")
        elif self.status_label.text() in {"Ready", "Listening…", "Loading ASR model…"}:
            self.status_label.setText("Ready")

    def _sync_controls(self) -> None:
        self.start_button.setEnabled(self._ready and not self._recording)
        self.stop_button.setEnabled(self._recording)
        self.compact_toggle.setEnabled(self._ready)

    def handle_transcript(self, line: TranscriptLine) -> None:
        block = self._transcript_html(line)
        if line.is_partial:
            if self._pending_partial_index is not None:
                self._blocks[self._pending_partial_index] = block
            else:
                self._blocks.append(block)
                self._pending_partial_index = len(self._blocks) - 1
        else:
            if self._pending_partial_index is not None:
                self._blocks[self._pending_partial_index] = block
                self._pending_partial_index = None
            else:
                self._blocks.append(block)
        self._refresh_transcript_view()

    def handle_translation(self, line: TranslationLine) -> None:
        text = html.escape(line.text_zh)
        self._blocks.append(f"<p><i>{text}</i></p>")
        self._refresh_transcript_view()

    def handle_suggestion(self, payload: SuggestionPayload) -> None:
        self.question_label.setText(payload.question_en)
        self.suggestion_list.clear()
        self.suggestion_list.addItems(payload.replies_en)
        self.keywords_label.setText("Keywords: " + ", ".join(payload.keywords))
        self.basis_label.setText("Basis: " + "; ".join(payload.basis_summaries))

    def handle_clarification(self, payload: ClarificationPayload) -> None:
        ask = payload.ask_repeat_en or ""
        candidates = ", ".join(payload.candidates)
        self.clarification_label.setText(
            f"Uncertain: {payload.uncertain_text} | Candidates: {candidates} | {ask}"
        )

    def handle_status(self, payload: StatusPayload) -> None:
        parts = [
            f"mic={payload.mic_level:.2f}",
            f"asr={payload.asr_provider}",
            f"translate={payload.translate_provider}",
            f"suggest={payload.suggest_provider}",
        ]
        if payload.asr_latency_ms is not None:
            parts.append(f"asr_latency={payload.asr_latency_ms:.0f}ms")
        if payload.translate_latency_ms is not None:
            parts.append(f"translate_latency={payload.translate_latency_ms:.0f}ms")
        if payload.suggest_latency_ms is not None:
            parts.append(f"suggest_latency={payload.suggest_latency_ms:.0f}ms")
        self.status_label.setText(" | ".join(parts))

    def set_compact(self, enabled: bool) -> None:
        self._compact = enabled
        self.suggestion_list.setVisible(not enabled)
        self.basis_label.setVisible(not enabled)
        if self.compact_toggle.isChecked() != enabled:
            self.compact_toggle.blockSignals(True)
            self.compact_toggle.setChecked(enabled)
            self.compact_toggle.blockSignals(False)

    def _transcript_html(self, line: TranscriptLine) -> str:
        style = "color: gray;" if line.is_partial else ""
        uncertain = {word.text for word in line.words if word.confidence < self._confidence_threshold}
        text = html.escape(line.text_en)
        for word in uncertain:
            escaped_word = html.escape(word)
            text = text.replace(escaped_word, f"<u>{escaped_word}</u>")
        if line.speaker == SpeakerRole.ME:
            speaker_label = "Me"
        elif line.speaker == SpeakerRole.REMOTE:
            speaker_label = "Remote"
        else:
            speaker_label = line.speaker.value
        speaker = html.escape(speaker_label)
        return f"<p style='{style}'><b>{speaker}:</b> {text}</p>"

    def _refresh_transcript_view(self) -> None:
        self.transcript_view.setHtml("".join(self._blocks))
