from __future__ import annotations

import json
from collections.abc import Iterator

import httpx

from phone_assistant.llm.client import LLMMessage, LLMProvider


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, base_url: str, api_key: str | None, name: str) -> None:
        self.name = name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._extra_payload: dict[str, object] = {}

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2) -> Iterator[str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": model,
            "temperature": temperature,
            "stream": True,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            **self._extra_payload,
        }
        with httpx.Client(timeout=httpx.Timeout(60.0, connect=2.0)) as client:
            with client.stream("POST", f"{self._base_url}/chat/completions", headers=headers, json=payload) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        yield delta