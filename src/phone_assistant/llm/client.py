from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

AUTO_MODEL = "auto"


def is_auto_model(model: str | None) -> bool:
    name = str(model or "").strip()
    return not name or name.lower() == AUTO_MODEL


@dataclass(slots=True)
class LLMMessage:
    role: str
    content: str


class LLMProvider:
    name: str

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2) -> Iterator[str]:
        raise NotImplementedError

    def chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2) -> str:
        return "".join(self.stream_chat(messages, model, temperature))