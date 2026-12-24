from __future__ import annotations

from PySide6.QtWidgets import QLabel, QListWidget, QPushButton, QVBoxLayout, QWidget

from phone_assistant.review.service import ReviewService


class ReviewWindow(QWidget):
    def __init__(self, review_service: ReviewService) -> None:
        super().__init__()
        self._review = review_service
        self.setWindowTitle("Call Review")
        layout = QVBoxLayout(self)
        self.session_label = QLabel("Session: -")
        self.facts_list = QListWidget()
        self.diffs_list = QListWidget()
        self.run_button = QPushButton("Run review on last session")
        layout.addWidget(self.session_label)
        layout.addWidget(self.facts_list)
        layout.addWidget(self.diffs_list)
        layout.addWidget(self.run_button)
        self._last_session: str | None = None
        self.run_button.clicked.connect(self._run_review)

    def set_session(self, session_id: str | None) -> None:
        self._last_session = session_id
        self.session_label.setText(f"Session: {session_id or '-'}")

    def _run_review(self) -> None:
        if not self._last_session:
            return
        result = self._review.review_session(self._last_session)
        self.facts_list.clear()
        self.facts_list.addItems(result.key_facts)
        self.diffs_list.clear()
        self.diffs_list.addItems(result.transcript_diffs)
        self._review.persist_suggestions(result.memory_suggestions)