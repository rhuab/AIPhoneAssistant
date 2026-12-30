from __future__ import annotations

import ipaddress
import threading
from collections.abc import Iterator
from urllib.parse import urlsplit

import httpx

from phone_assistant.llm.client import LLMMessage, is_auto_model
from phone_assistant.llm.providers.openai_compatible import OpenAICompatibleProvider

_EMBEDDING_FAMILIES = {"bert", "nomic-bert", "xlm-roberta"}


def _is_loopback(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _chat_model_name(item: dict) -> str | None:
    name = str(item.get("name") or item.get("model") or "").strip()
    if not name:
        return None
    if item.get("remote_host") or item.get("remote_model"):
        return None
    lowered = name.lower()
    tag = lowered.rsplit(":", 1)[1] if ":" in lowered else ""
    if tag == "cloud" or tag.endswith("-cloud"):
        return None
    if "embed" in lowered:
        return None
    details = item.get("details") or {}
    families = {str(details.get("family") or "").lower()}
    families.update(str(family).lower() for family in details.get("families") or [])
    if families & _EMBEDDING_FAMILIES:
        return None
    capabilities = item.get("capabilities")
    if isinstance(capabilities, list) and capabilities and "completion" not in capabilities:
        return None
    return name


class OllamaProvider(OpenAICompatibleProvider):
    def __init__(self, base_url: str, local_only: bool = False) -> None:
        super().__init__(base_url=base_url, api_key=None, name="ollama")
        self._local_only = local_only
        # Thinking models otherwise spend the latency budget and context on hidden reasoning.
        self._extra_payload = {"reasoning_effort": "none"}
        root = self._base_url
        self._api_root = root[: -len("/v1")] if root.endswith("/v1") else root
        self._auto_model: str | None = None
        self._auto_lock = threading.Lock()

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2) -> Iterator[str]:
        if not is_auto_model(model):
            yield from super().stream_chat(messages, model, temperature)
            return
        resolved = self._resolve_auto_model()
        try:
            yield from super().stream_chat(messages, resolved, temperature)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                with self._auto_lock:
                    if self._auto_model == resolved:
                        self._auto_model = None
            raise

    def _resolve_auto_model(self) -> str:
        with self._auto_lock:
            if self._auto_model is None:
                self._auto_model = self._discover_model()
            return self._auto_model

    def _discover_model(self) -> str:
        if self._local_only and not _is_loopback(self._api_root):
            raise RuntimeError("Ollama model discovery is limited to loopback in local-only mode")
        with httpx.Client(timeout=1.5) as client:
            try:
                loaded = self._list_chat_models(client, "/api/ps")
            except (httpx.HTTPError, ValueError):
                loaded = []
            if loaded:
                return loaded[0]
            installed = self._list_chat_models(client, "/api/tags")
        if not installed:
            raise RuntimeError("No local Ollama chat model is available")
        return installed[0]

    def _list_chat_models(self, client: httpx.Client, path: str) -> list[str]:
        response = client.get(f"{self._api_root}{path}")
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected Ollama model list")
        names = []
        for item in payload.get("models") or []:
            if isinstance(item, dict):
                name = _chat_model_name(item)
                if name:
                    names.append(name)
        return names
