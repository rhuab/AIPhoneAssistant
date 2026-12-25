from __future__ import annotations

import logging
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

logger = logging.getLogger(__name__)


def prepare_qt_platform() -> None:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )


def configure_qt_app(app: QApplication) -> None:
    # PySide6 6.12+ may not ship Qt fonts on Windows; use the system UI font.
    app.setFont(QFont("Segoe UI", 10))
    app.setApplicationName("AIPhoneAssistant")
    app.setOrganizationName("AIPhoneAssistant")
    logger.info("Qt application configured (font=Segoe UI)")