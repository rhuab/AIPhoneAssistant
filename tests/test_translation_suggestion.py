from phone_assistant.llm.client import LLMMessage, LLMProvider
from phone_assistant.llm.providers.mock import MockLLMProvider
from phone_assistant.llm.router import LLMRouter
from phone_assistant.memory.models import MemoryItem, MemoryLayer, MemoryStatus
from phone_assistant.memory.repository import MemoryRepository
from phone_assistant.memory.retrieval import MemoryRetriever
from phone_assistant.suggestion.service import SuggestionService
from phone_assistant.translation.service import TranslationService


class _CapturingLLM(MockLLMProvider):
    def __init__(self, name: str = "mock") -> None:
        super().__init__(name)
        self.models: list[str] = []

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
        self.models.append(model)
        yield from super().stream_chat(messages, model, temperature)


class _InvalidJsonLLM(LLMProvider):
    name = "mock"

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
        _ = (messages, model, temperature)
        yield "not-json"


class _CapturingMessages(MockLLMProvider):
    def __init__(self) -> None:
        super().__init__("mock")
        self.prompts: list[str] = []

    def stream_chat(self, messages: list[LLMMessage], model: str, temperature: float = 0.2):
        self.prompts.append(messages[-1].content)
        yield from super().stream_chat(messages, model, temperature)


def test_translation_prompt_includes_uncertain_markers():
    llm = _CapturingMessages()
    translation = TranslationService(
        LLMRouter(llm, None, True, 1500),
        {
            "app": {"local_only": True},
            "translate": {"local_model": "mock", "cloud_model": "mock"},
        },
    )
    translation.translate("What is your salary range?", ["salary"])
    assert llm.prompts
    assert "[salary?]" in llm.prompts[0]
    assert "Translate" in llm.prompts[0]


def test_suggestion_prompt_includes_confirmed_memories_and_ids(tmp_path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    confirmed_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Latency project",
            content="Reduced latency by 35%",
            source="test",
            status=MemoryStatus.CONFIRMED,
            tags=[],
        )
    )
    pending_id = repo.upsert(
        MemoryItem(
            id=None,
            layer=MemoryLayer.EXPERIENCE,
            title="Pending latency",
            content="Pending latency should not be cited",
            source="test",
            status=MemoryStatus.PENDING,
            tags=[],
        )
    )
    llm = _CapturingMessages()
    suggestion = SuggestionService(
        LLMRouter(llm, None, True, 4000),
        {
            "app": {"local_only": True},
            "suggest": {"local_model": "mock", "cloud_model": "mock"},
        },
        MemoryRetriever(repo),
    )
    payload = suggestion.suggest("Tell me about latency improvements")
    assert llm.prompts
    assert "Latency project" in llm.prompts[0]
    assert "Pending latency" not in llm.prompts[0]
    assert confirmed_id in payload.memory_ids
    assert pending_id not in payload.memory_ids


def test_translation_and_suggestion_use_mock_llm(tmp_path):
    config = {
        "translate": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 1500},
        "suggest": {"local_model": "mock", "cloud_model": "mock", "timeout_ms": 4000},
        "app": {"local_only": True},
    }
    router_translate = LLMRouter(MockLLMProvider(), None, True, 1500)
    router_suggest = LLMRouter(MockLLMProvider(), None, True, 4000)
    translation = TranslationService(router_translate, config)
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    item = MemoryItem(
        id=None,
        layer=MemoryLayer.EXPERIENCE,
        title="Latency project",
        content="Reduced latency by 35%",
        source="test",
        status=MemoryStatus.CONFIRMED,
        tags=[],
    )
    repo.upsert(item)
    suggestion = SuggestionService(router_suggest, config, MemoryRetriever(repo))
    zh = translation.translate("What is your expected salary range?", ["salary"])
    assert "薪资" in zh
    payload = suggestion.suggest("Can you share a latency improvement example?")
    assert payload.replies_en
    assert payload.memory_ids


def test_translation_models_follow_provider():
    local_llm = _CapturingLLM("ollama")
    translation = TranslationService(
        LLMRouter(local_llm, None, False, 1500),
        {
            "app": {"local_only": False},
            "translate": {
                "provider": "local",
                "local_model": "qwen-local",
                "cloud_model": "gpt-cloud",
            },
        },
    )
    translation.translate("Hello")
    assert local_llm.models == ["qwen-local"]

    cloud_llm = _CapturingLLM("cloud")
    translation = TranslationService(
        LLMRouter(cloud_llm, None, False, 1500),
        {
            "app": {"local_only": False},
            "translate": {
                "provider": "cloud",
                "local_model": "qwen-local",
                "cloud_model": "gpt-cloud",
            },
        },
    )
    translation.translate("Hello")
    assert cloud_llm.models == ["gpt-cloud"]


def test_suggestion_models_follow_provider(tmp_path):
    repo = MemoryRepository(tmp_path / "db.sqlite3")
    retriever = MemoryRetriever(repo)

    local_llm = _CapturingLLM("ollama")
    suggestion = SuggestionService(
        LLMRouter(local_llm, None, False, 4000),
        {
            "app": {"local_only": False},
            "suggest": {
                "provider": "local",
                "local_model": "qwen-local",
                "cloud_model": "gpt-cloud",
            },
        },
        retriever,
    )
    suggestion.suggest("Can you share an example?")
    assert local_llm.models == ["qwen-local"]

    cloud_llm = _CapturingLLM("cloud")
    suggestion = SuggestionService(
        LLMRouter(cloud_llm, None, False, 4000),
        {
            "app": {"local_only": False},
            "suggest": {
                "provider": "cloud",
                "local_model": "qwen-local",
                "cloud_model": "gpt-cloud",
            },
        },
        retriever,
    )
    suggestion.suggest("Can you share an example?")
    assert cloud_llm.models == ["gpt-cloud"]


def test_local_only_sends_only_local_models(tmp_path):
    translate_llm = _CapturingLLM("ollama")
    translation = TranslationService(
        LLMRouter(translate_llm, None, True, 1500),
        {
            "app": {"local_only": True},
            "translate": {
                "provider": "cloud",
                "local_model": "qwen-local",
                "cloud_model": "gpt-cloud",
            },
        },
    )
    translation.translate("Hello")
    assert translate_llm.models == ["qwen-local"]

    suggest_llm = _CapturingLLM("ollama")
    suggestion = SuggestionService(
        LLMRouter(suggest_llm, None, True, 4000),
        {
            "app": {"local_only": True},
            "suggest": {
                "provider": "cloud",
                "local_model": "qwen-local",
                "cloud_model": "gpt-cloud",
            },
        },
        MemoryRetriever(MemoryRepository(tmp_path / "db.sqlite3")),
    )
    suggestion.suggest("Can you share an example?")
    assert suggest_llm.models == ["qwen-local"]


def test_disabled_translation_does_not_call_llm():
    llm = _CapturingLLM("ollama")
    translation = TranslationService(
        LLMRouter(llm, None, True, 1500),
        {
            "app": {"local_only": True},
            "translate": {"local_model": "mock", "cloud_model": "mock"},
        },
        enabled=False,
    )
    assert translation.translate("Hello") == ""
    assert llm.models == []
    assert translation.active_provider == "unavailable"


def test_disabled_suggestion_does_not_call_llm(tmp_path):
    llm = _CapturingLLM("ollama")
    suggestion = SuggestionService(
        LLMRouter(llm, None, True, 4000),
        {
            "app": {"local_only": True},
            "suggest": {"local_model": "mock", "cloud_model": "mock"},
        },
        MemoryRetriever(MemoryRepository(tmp_path / "db.sqlite3")),
        enabled=False,
    )
    payload = suggestion.suggest("Can you share an example?")
    assert llm.models == []
    assert payload.replies_en == []
    assert suggestion.active_provider == "unavailable"


def test_suggestion_json_parse_failure_uses_defaults(tmp_path):
    suggestion = SuggestionService(
        LLMRouter(_InvalidJsonLLM(), None, True, 4000),
        {
            "app": {"local_only": True},
            "suggest": {"local_model": "mock", "cloud_model": "mock"},
        },
        MemoryRetriever(MemoryRepository(tmp_path / "db.sqlite3")),
    )
    payload = suggestion.suggest("Can you share an example?")
    assert payload.replies_en == ["Let me share a relevant example from my background."]
    assert payload.keywords == []


def test_blank_local_model_is_sent_as_auto_on_fallback(tmp_path):
    class _FailingLLM(_CapturingLLM):
        def stream_chat(self, messages, model, temperature=0.2):
            raise RuntimeError("cloud down")

    for blank in (None, ""):
        translate_llm = _CapturingLLM("ollama")
        TranslationService(
            LLMRouter(_FailingLLM("cloud"), translate_llm, False, 1500),
            {"translate": {"provider": "cloud", "local_model": blank, "cloud_model": "gpt-cloud"}},
        ).translate("Hello")
        assert translate_llm.models == ["auto"]

        suggest_llm = _CapturingLLM("ollama")
        SuggestionService(
            LLMRouter(_FailingLLM("cloud"), suggest_llm, False, 4000),
            {"suggest": {"provider": "cloud", "local_model": blank, "cloud_model": "gpt-cloud"}},
            MemoryRetriever(MemoryRepository(tmp_path / "db.sqlite3")),
        ).suggest("Can you share an example?")
        assert suggest_llm.models == ["auto"]
