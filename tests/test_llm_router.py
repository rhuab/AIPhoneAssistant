import pytest

from phone_assistant.llm.client import LLMMessage, LLMProvider
from phone_assistant.llm.router import LLMRouter


class _OkProvider(LLMProvider):
    def __init__(self, name: str, text: str) -> None:
        self.name = name
        self.text = text
        self.calls = 0

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
        _ = (messages, model, temperature)
        self.calls += 1
        yield self.text


class _FailingProvider(LLMProvider):
    def __init__(self, name: str = "primary") -> None:
        self.name = name
        self.calls = 0

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
        _ = (messages, model, temperature)
        self.calls += 1
        raise RuntimeError("primary failed")
        yield ""  # pragma: no cover


class _MidStreamFailProvider(LLMProvider):
    name = "primary"

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
        _ = (messages, model, temperature)
        yield "PRIMARY-"
        raise RuntimeError("mid-stream failure")


def test_router_falls_back_when_primary_fails():
    fallback = _OkProvider("fallback", "from-fallback")
    router = LLMRouter(_FailingProvider(), fallback, False, 1000)
    result = router.chat([LLMMessage(role="user", content="hi")], model="m")
    assert result == "from-fallback"
    assert router.active_provider == "fallback"
    assert fallback.calls == 1


def test_local_only_forbids_fallback():
    fallback = _OkProvider("cloud", "cloud-text")
    router = LLMRouter(_FailingProvider(), fallback, True, 1000)
    with pytest.raises(RuntimeError, match="primary failed"):
        router.chat([LLMMessage(role="user", content="hi")], model="m")
    assert fallback.calls == 0


def test_mid_stream_primary_failure_does_not_concatenate():
    fallback = _OkProvider("fallback", "FALLBACK")
    router = LLMRouter(_MidStreamFailProvider(), fallback, False, 1000)
    result = router.chat([LLMMessage(role="user", content="hi")], model="m")
    assert result == "FALLBACK"
    assert "PRIMARY-" not in result
    streamed = list(router.stream_chat([LLMMessage(role="user", content="hi")], model="m"))
    assert streamed[0] == "PRIMARY-"
    assert streamed[-1] == "FALLBACK"


def test_stream_chat_yields_primary_chunks_incrementally():
    seen_after_first = {"second_requested": False}

    class _TwoChunkPrimary(LLMProvider):
        name = "primary"

        def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
            _ = (messages, model, temperature)
            yield "FIRST"
            seen_after_first["second_requested"] = True
            yield "SECOND"

    router = LLMRouter(_TwoChunkPrimary(), None, True, 1000)
    iterator = router.stream_chat([LLMMessage(role="user", content="hi")], model="m")
    assert next(iterator) == "FIRST"
    assert seen_after_first["second_requested"] is False
    assert next(iterator) == "SECOND"


def test_router_timeout_triggers_fallback(monkeypatch):
    class _Clock:
        def __init__(self) -> None:
            self.now = 0.0

        def perf_counter(self) -> float:
            return self.now

    clock = _Clock()
    monkeypatch.setattr("phone_assistant.llm.router.time.perf_counter", clock.perf_counter)

    class _SlowPrimary(LLMProvider):
        name = "primary"

        def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
            _ = (messages, model, temperature)
            clock.now = 2.0
            yield "late"

    fallback = _OkProvider("fallback", "timed-fallback")
    router = LLMRouter(_SlowPrimary(), fallback, False, timeout_ms=500)
    result = router.chat([LLMMessage(role="user", content="hi")], model="m")
    assert result == "timed-fallback"
    assert fallback.calls == 1
