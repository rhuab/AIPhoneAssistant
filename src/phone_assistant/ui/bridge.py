from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from phone_assistant.call.events import CallEvent


class EventBridge(QObject):
    event_emitted = Signal(object)

    def emit_event(self, event: CallEvent) -> None:
        self.event_emitted.emit(event)


class WarmupBridge(QObject):
    progress = Signal(str)
    finished = Signal(bool, str)