from __future__ import annotations

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from phone_assistant.memory.approval import MemoryApprovalService
from phone_assistant.memory.importer import MemoryImporter


class MemoryWindow(QWidget):
    def __init__(self, importer: MemoryImporter, approval: MemoryApprovalService) -> None:
        super().__init__()
        self._importer = importer
        self._approval = approval
        self.setWindowTitle("Memory Manager")
        layout = QVBoxLayout(self)
        buttons = QHBoxLayout()
        self.import_button = QPushButton("Import Resume/JD")
        self.refresh_button = QPushButton("Refresh")
        self.confirm_button = QPushButton("Confirm Selected")
        self.reject_button = QPushButton("Reject Selected")
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.refresh_button)
        buttons.addWidget(self.confirm_button)
        buttons.addWidget(self.reject_button)
        layout.addLayout(buttons)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["ID", "Layer", "Title", "Status", "Source"])
        layout.addWidget(self.table)
        self.import_button.clicked.connect(self._import_file)
        self.refresh_button.clicked.connect(self.refresh)
        self.confirm_button.clicked.connect(lambda: self._set_status(confirm=True))
        self.reject_button.clicked.connect(lambda: self._set_status(confirm=False))
        self.refresh()

    def _import_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import text file", "", "Text Files (*.txt *.md)")
        if path:
            self._importer.import_file(path)
            self.refresh()

    def refresh(self) -> None:
        rows = self._approval.list_all()
        self.table.setRowCount(len(rows))
        for index, item in enumerate(rows):
            self.table.setItem(index, 0, QTableWidgetItem(str(item.id)))
            self.table.setItem(index, 1, QTableWidgetItem(item.layer.value))
            self.table.setItem(index, 2, QTableWidgetItem(item.title))
            self.table.setItem(index, 3, QTableWidgetItem(item.status.value))
            self.table.setItem(index, 4, QTableWidgetItem(item.source))

    def _set_status(self, confirm: bool) -> None:
        row = self.table.currentRow()
        if row < 0:
            return
        item_id = int(self.table.item(row, 0).text())
        if confirm:
            self._approval.confirm(item_id)
        else:
            self._approval.reject(item_id)
        self.refresh()