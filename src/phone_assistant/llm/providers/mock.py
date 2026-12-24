from __future__ import annotations

from collections.abc import Iterator

from phone_assistant.llm.client import LLMMessage, LLMProvider


class MockLLMProvider(LLMProvider):
    def __init__(self, name: str = "mock") -> None:
        self.name = name

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2) -> Iterator[str]:
        _ = (model, temperature)
        text = messages[-1].content
        if "Translate" in text:
            yield "你期望的薪资范围是多少？"
            return
        yield (
            '{"replies":["Based on my prior role, I led a migration that reduced latency by 35%.",'
            '"In my last project, I owned delivery end-to-end and coordinated cross-team dependencies."],'
            '"keywords":["latency","delivery","ownership"],'
            '"basis_summaries":["Relevant confirmed experience"]}'
        )