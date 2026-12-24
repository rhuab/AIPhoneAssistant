from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QFormLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget

from phone_assistant.settings.config import save_user_config
from phone_assistant.settings.credentials import set_secret


class SettingsWindow(QWidget):
    def __init__(self, config: dict, data_dir) -> None:  # noqa: ANN001
        super().__init__()
        self._config = config
        self._data_dir = data_dir
        self.setWindowTitle("Settings")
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

    def _save(self) -> None:
        self._config.setdefault("app", {})["local_only"] = self.local_only.isChecked()
        self._config.setdefault("translate", {})["provider"] = self.translate_provider.text().strip()
        self._config.setdefault("suggest", {})["provider"] = self.suggest_provider.text().strip()
        key = self.cloud_key.text().strip()
        if key:
            set_secret(self._config["llm"]["cloud_api_key_credential"], key)
        save_user_config(self._config, self._data_dir)