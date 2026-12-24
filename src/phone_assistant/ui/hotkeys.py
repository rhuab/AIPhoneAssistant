from __future__ import annotations

import logging
from collections.abc import Callable

import keyboard

logger = logging.getLogger(__name__)


class HotkeyManager:
    def __init__(self, bindings: dict[str, str]) -> None:
        self._bindings = bindings
        self._handlers: dict[str, Callable[[], None]] = {}
        self._registered: list[str] = []

    def bind(self, action: str, handler: Callable[[], None]) -> None:
        self._handlers[action] = handler
        combo = self._bindings.get(action)
        if not combo:
            return
        try:
            keyboard.add_hotkey(combo, handler)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Global hotkey %s not registered: %s", combo, exc)
            return
        self._registered.append(combo)

    def clear(self) -> None:
        for combo in self._registered:
            keyboard.remove_hotkey(combo)
        self._registered.clear()