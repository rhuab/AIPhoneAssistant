from __future__ import annotations

import time
from collections.abc import Callable, Iterator

from phone_assistant.llm.client import LLMMessage, LLMProvider


class LLMRouter:
    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider | None,
        local_only: bool,
        timeout_ms: int,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._local_only = local_only
        self._timeout_ms = timeout_ms
        self.active_provider = primary.name

    def stream_chat(
        self,
        messages: list[LLMMessage],
        model: str,
        fallback_model: str | None = None,
    ) -> Iterator[str]:
        try:
            yield from self._with_timeout(
                lambda: self._primary.stream_chat(messages, model),
                self._primary.name,
            )
            return
        except Exception:
            if self._local_only or self._fallback is None:
                raise
            self.active_provider = self._fallback.name
            model_name = fallback_model or model
            yield from self._with_timeout(
                lambda: self._fallback.stream_chat(messages, model_name),
                self._fallback.name,
            )

    def chat(self, messages: list[LLMMessage], model: str, fallback_model: str | None = None) -> str:
        try:
            return "".join(
                self._with_timeout(
                    lambda: self._primary.stream_chat(messages, model),
                    self._primary.name,
                )
            )
        except Exception:
            if self._local_only or self._fallback is None:
                raise
            self.active_provider = self._fallback.name
            model_name = fallback_model or model
            return "".join(
                self._with_timeout(
                    lambda: self._fallback.stream_chat(messages, model_name),
                    self._fallback.name,
                )
            )

    def _with_timeout(self, factory: Callable[[], Iterator[str]], provider_name: str) -> Iterator[str]:
        self.active_provider = provider_name
        started = time.perf_counter()
        iterator = factory()
        while True:
            elapsed_ms = (time.perf_counter() - started) * 1000
            if elapsed_ms > self._timeout_ms:
                raise TimeoutError(f"LLM provider timeout after {self._timeout_ms}ms")
            try:
                chunk = next(iterator)
            except StopIteration:
                break
            yield chunk