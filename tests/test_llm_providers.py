import json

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


@pytest.mark.parametrize("model", ["qwen3.5:9b", "auto"])
def test_ollama_provider_disables_thinking(monkeypatch, model):
    _patch_client(
        monkeypatch,
        ["data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}", "data: [DONE]"],
    )
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    monkeypatch.setattr(provider, "_discover_model", lambda: "qwen3.5:9b")
    assert provider.chat([LLMMessage(role="user", content="hi")], model=model) == "ok"
    assert _FakeClient.last["json"]["model"] == "qwen3.5:9b"
    assert _FakeClient.last["json"]["reasoning_effort"] == "none"


def test_cloud_provider_omits_reasoning_effort(monkeypatch):
    _patch_client(
        monkeypatch,
        ["data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}", "data: [DONE]"],
    )
    provider = OpenAICompatibleProvider("https://api.example.com/v1", "secret-key", "cloud")
    provider.chat([LLMMessage(role="user", content="hi")], model="gpt-4o-mini")
    assert "reasoning_effort" not in _FakeClient.last["json"]


def test_http_errors_raise(monkeypatch):
    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    response = httpx.Response(500, request=request)
    error = httpx.HTTPStatusError("server error", request=request, response=response)
    _patch_client(monkeypatch, [], error=error)
    provider = OpenAICompatibleProvider("https://api.example.com/v1", "secret-key", "cloud")
    with pytest.raises(httpx.HTTPStatusError):
        list(provider.stream_chat([LLMMessage(role="user", content="hi")], model="gpt"))


def _patch_ollama(monkeypatch, *, loaded=(), installed=(), chat_status=200, ps_status=200):
    calls: list[tuple[str, str | None]] = []
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/ps":
            calls.append((path, None))
            return httpx.Response(ps_status, json={"models": list(loaded)})
        if path == "/api/tags":
            calls.append((path, None))
            return httpx.Response(200, json={"models": list(installed)})
        calls.append((path, json.loads(request.content)["model"]))
        if chat_status != 200:
            return httpx.Response(chat_status)
        body = 'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body)

    def client(**kwargs):
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr("phone_assistant.llm.providers.ollama.httpx.Client", client)
    return calls


_MESSAGES = [LLMMessage(role="user", content="hi")]


def test_ollama_auto_prefers_loaded_model_and_caches_it(monkeypatch):
    calls = _patch_ollama(
        monkeypatch,
        loaded=[{"name": "qwen3.5:9b"}],
        installed=[{"name": "llama3:8b"}, {"name": "qwen3.5:9b"}],
    )
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    assert provider.chat(_MESSAGES, model="auto") == "ok"
    assert provider.chat(_MESSAGES, model="auto") == "ok"
    assert calls == [
        ("/api/ps", None),
        ("/v1/chat/completions", "qwen3.5:9b"),
        ("/v1/chat/completions", "qwen3.5:9b"),
    ]


def test_ollama_auto_uses_installed_chat_model(monkeypatch):
    calls = _patch_ollama(
        monkeypatch,
        ps_status=404,
        installed=[
            {"name": "nomic-embed-text:latest"},
            {"name": "bge-m3:latest", "details": {"family": "bert"}},
            {"name": "gpt-oss:120b-cloud"},
            {"name": "remote:latest", "remote_host": "https://ollama.com"},
            {"name": "qwen3.5:9b"},
        ],
    )
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    provider.chat(_MESSAGES, model="auto")
    assert calls[-1] == ("/v1/chat/completions", "qwen3.5:9b")


def test_ollama_fixed_model_skips_discovery(monkeypatch):
    calls = _patch_ollama(monkeypatch, loaded=[{"name": "other:1b"}])
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    provider.chat(_MESSAGES, model="qwen2.5:7b")
    assert calls == [("/v1/chat/completions", "qwen2.5:7b")]


def test_ollama_auto_raises_without_chat_model(monkeypatch):
    calls = _patch_ollama(monkeypatch, installed=[{"name": "nomic-embed-text:latest"}])
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    with pytest.raises(RuntimeError):
        provider.chat(_MESSAGES, model="auto")
    assert [path for path, _ in calls] == ["/api/ps", "/api/tags"]


def test_ollama_auto_rediscovers_after_missing_model(monkeypatch):
    calls = _patch_ollama(monkeypatch, loaded=[{"name": "qwen3.5:9b"}], chat_status=404)
    provider = OllamaProvider("http://127.0.0.1:11434/v1")
    for _ in range(2):
        with pytest.raises(httpx.HTTPStatusError):
            provider.chat(_MESSAGES, model="auto")
    assert [path for path, _ in calls].count("/api/ps") == 2


def test_ollama_auto_local_only_refuses_non_loopback_discovery(monkeypatch):
    calls = _patch_ollama(monkeypatch, loaded=[{"name": "qwen3.5:9b"}])
    provider = OllamaProvider("http://192.0.2.10:11434/v1", local_only=True)
    with pytest.raises(RuntimeError):
        provider.chat(_MESSAGES, model="auto")
    assert calls == []

    loopback = OllamaProvider("http://127.0.0.1:11434/v1", local_only=True)
    loopback.chat(_MESSAGES, model="auto")
    assert calls[-1] == ("/v1/chat/completions", "qwen3.5:9b")
