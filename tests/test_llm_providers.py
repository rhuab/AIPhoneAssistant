import httpx
import pytest

from phone_assistant.llm.client import LLMMessage
from phone_assistant.llm.providers.ollama import OllamaProvider
from phone_assistant.llm.providers.openai_compatible import OpenAICompatibleProvider


class _FakeResponse:
    def __init__(self, lines: list[str], error: Exception | None = None) -> None:
        self._lines = lines
        self._error = error

    def raise_for_status(self) -> None:
        if self._error is not None:
            raise self._error

    def iter_lines(self):
        return iter(self._lines)


class _StreamContext:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    def __enter__(self) -> _FakeResponse:
        return self._response

    def __exit__(self, *_args) -> bool:
        return False


class _FakeClient:
    last: dict = {}

    def __init__(self, timeout=None, response: _FakeResponse | None = None) -> None:
        type(self).last["timeout"] = timeout
        self._response = response or type(self).response

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> bool:
        return False

    def stream(self, method, url, headers=None, json=None):
        type(self).last["method"] = method
        type(self).last["url"] = url
        type(self).last["headers"] = headers
        type(self).last["json"] = json
        return _StreamContext(self._response)


def _patch_client(monkeypatch, lines: list[str], error: Exception | None = None) -> None:
    _FakeClient.response = _FakeResponse(lines, error)
    _FakeClient.last = {}
    monkeypatch.setattr(
        "phone_assistant.llm.providers.openai_compatible.httpx.Client",
        _FakeClient,
    )


def test_openai_compatible_parses_sse_and_stops_at_done(monkeypatch):
    _patch_client(
        monkeypatch,
        [
            "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}",
            "",
            "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}",
            "data: [DONE]",
            "data: {\"choices\":[{\"delta\":{\"content\":\"ignored\"}}]}",
        ],
    )
    provider = OpenAICompatibleProvider("https://api.example.com/v1", "secret-key", "cloud")
    chunks = list(
        provider.stream_chat([LLMMessage(role="user", content="hi")], model="gpt", temperature=0.1)
    )
    assert chunks == ["Hel", "lo"]
    assert _FakeClient.last["headers"]["Authorization"] == "Bearer secret-key"
    assert _FakeClient.last["url"] == "https://api.example.com/v1/chat/completions"
    assert _FakeClient.last["json"]["stream"] is True
    timeout = _FakeClient.last["timeout"]
    assert timeout.connect == 2.0
    assert timeout.read == 60.0


def test_ollama_provider_omits_authorization_header(monkeypatch):
    _patch_client(
        monkeypatch,
        ["data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}", "data: [DONE]"],
    )
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    chunks = list(provider.stream_chat([LLMMessage(role="user", content="hi")], model="qwen"))
    assert chunks == ["ok"]
    assert "Authorization" not in _FakeClient.last["headers"]
    assert provider.name == "ollama"


def test_http_errors_raise(monkeypatch):
    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(500, request=request)
    error = httpx.HTTPStatusError("server error", request=request, response=response)
    _patch_client(monkeypatch, [], error=error)
    provider = OpenAICompatibleProvider("https://api.example.com/v1", "secret-key", "cloud")
    with pytest.raises(httpx.HTTPStatusError):
        list(provider.stream_chat([LLMMessage(role="user", content="hi")], model="gpt"))
