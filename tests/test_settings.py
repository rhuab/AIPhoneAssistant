from pathlib import Path
from unittest.mock import Mock

from phone_assistant.settings.credentials import SERVICE_NAME, delete_secret, get_secret, set_secret
from phone_assistant.settings.self_check import run_self_check


def _patch_self_check_io(monkeypatch, *, ollama_models=None, cloud_ok=False, api_key=None):
    monkeypatch.setattr("phone_assistant.settings.self_check.sd.query_devices", lambda: [])
    monkeypatch.setattr("phone_assistant.settings.self_check.shutil.which", lambda _name: "ffmpeg")
    ollama = Mock(return_value=ollama_models)
    cloud = Mock(return_value=cloud_ok)
    monkeypatch.setattr("phone_assistant.settings.self_check._ollama_models", ollama)
    monkeypatch.setattr("phone_assistant.settings.self_check._cloud_llm_usable", cloud)
    monkeypatch.setattr("phone_assistant.settings.self_check.get_secret", lambda _name: api_key)
    return ollama, cloud


def test_credentials_use_mocked_keyring(monkeypatch):
    store: dict[tuple[str, str], str] = {}

    def fake_get(service: str, name: str) -> str | None:
        return store.get((service, name))

    def fake_set(service: str, name: str, value: str) -> None:
        store[(service, name)] = value

    def fake_delete(service: str, name: str) -> None:
        if (service, name) not in store:
            import keyring

            raise keyring.errors.PasswordDeleteError("missing")
        del store[(service, name)]

    monkeypatch.setattr("phone_assistant.settings.credentials.keyring.get_password", fake_get)
    monkeypatch.setattr("phone_assistant.settings.credentials.keyring.set_password", fake_set)
    monkeypatch.setattr("phone_assistant.settings.credentials.keyring.delete_password", fake_delete)

    assert get_secret("cloud") is None
    set_secret("cloud", "sk-test")
    assert get_secret("cloud") == "sk-test"
    assert store[(SERVICE_NAME, "cloud")] == "sk-test"
    delete_secret("cloud")
    assert get_secret("cloud") is None
    delete_secret("missing")


def test_self_check_reports_mocked_devices_ffmpeg_and_network(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("phone_assistant.settings.self_check.sd.query_devices", lambda: [])
    monkeypatch.setattr("phone_assistant.settings.self_check.shutil.which", lambda _name: None)
    ollama, cloud = _patch_self_check_io(monkeypatch, ollama_models=None)
    monkeypatch.setattr("phone_assistant.settings.self_check.shutil.which", lambda _name: None)

    local_only = run_self_check({"app": {"local_only": True}, "llm": {}}, tmp_path)
    assert local_only.ok
    assert any("Microphone" in message for message in local_only.messages)
    assert any("ffmpeg" in warning for warning in local_only.warnings)
    assert local_only.translate_available is False
    cloud.assert_not_called()

    cloud_mode = run_self_check(
        {
            "app": {"local_only": False},
            "llm": {"ollama_base_url": "http://127.0.0.1:11434/v1"},
            "translate": {"provider": "local", "fallback": "cloud", "local_model": "qwen"},
            "suggest": {"provider": "cloud", "fallback": "local", "local_model": "qwen"},
        },
        tmp_path,
    )
    assert cloud_mode.ok
    assert any("Ollama" in warning for warning in cloud_mode.warnings)
    assert cloud_mode.translate_available is False
    assert any("Translation LLM unavailable" in warning for warning in cloud_mode.warnings)
    ollama.assert_called()
    cloud.assert_called()


def test_self_check_warns_when_bundled_asr_model_is_missing(tmp_path: Path, monkeypatch):
    _patch_self_check_io(monkeypatch, ollama_models={"qwen"})
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(tmp_path / "missing-models"))
    result = run_self_check(
        {"app": {"local_only": True}, "asr": {"local_model": "large-v3-turbo"}},
        tmp_path,
    )
    assert result.ok
    assert any("Bundled ASR model missing" in warning for warning in result.warnings)


def test_self_check_microphone_failure_is_blocking(tmp_path: Path, monkeypatch):
    _patch_self_check_io(monkeypatch, ollama_models={"qwen"})
    monkeypatch.setattr(
        "phone_assistant.settings.self_check.sd.query_devices",
        Mock(side_effect=RuntimeError("no mic")),
    )
    result = run_self_check({"app": {"local_only": True}}, tmp_path)
    assert not result.ok
    assert any("Microphone check failed" in message for message in result.messages)


def test_self_check_translation_available_when_local_model_is_present(tmp_path: Path, monkeypatch):
    _ollama, cloud = _patch_self_check_io(
        monkeypatch, ollama_models={"qwen2.5:7b-instruct-q4_K_M"}, cloud_ok=False
    )
    result = run_self_check(
        {
            "app": {"local_only": False},
            "llm": {"ollama_base_url": "http://127.0.0.1:11434/v1"},
            "translate": {
                "provider": "local",
                "fallback": "cloud",
                "local_model": "qwen2.5:7b-instruct-q4_K_M",
            },
            "suggest": {
                "provider": "cloud",
                "fallback": "local",
                "local_model": "qwen2.5:7b-instruct-q4_K_M",
            },
        },
        tmp_path,
    )
    assert result.translate_available is True
    assert result.suggest_available is True
    cloud.assert_called()


def test_self_check_local_only_does_not_probe_cloud_llm(tmp_path: Path, monkeypatch):
    _ollama, cloud = _patch_self_check_io(monkeypatch, ollama_models=None, api_key="sk-test")
    result = run_self_check(
        {
            "app": {"local_only": True},
            "llm": {
                "ollama_base_url": "http://127.0.0.1:11434/v1",
                "cloud_base_url": "https://api.openai.com/v1",
                "cloud_api_key_credential": "phone_assistant_cloud_api_key",
            },
            "translate": {"provider": "local", "fallback": "cloud", "local_model": "qwen"},
        },
        tmp_path,
    )
    assert result.translate_available is False
    cloud.assert_not_called()


def test_cloud_llm_probe_skips_network_when_api_key_missing(monkeypatch):
    from phone_assistant.settings.self_check import SelfCheckResult, _cloud_llm_usable

    monkeypatch.setattr("phone_assistant.settings.self_check.get_secret", lambda _name: None)
    client = Mock()
    monkeypatch.setattr("phone_assistant.settings.self_check.httpx.Client", client)
    result = SelfCheckResult(ok=True)
    usable = _cloud_llm_usable(
        {
            "llm": {
                "cloud_api_key_credential": "phone_assistant_cloud_api_key",
                "cloud_base_url": "https://api.openai.com/v1",
            }
        },
        result,
    )
    assert usable is False
    client.assert_not_called()
    assert any("Cloud API key is missing" in warning for warning in result.warnings)


def test_cloud_llm_probe_treats_unauthorized_as_unavailable(monkeypatch):
    from phone_assistant.settings.self_check import SelfCheckResult, _cloud_llm_usable

    monkeypatch.setattr("phone_assistant.settings.self_check.get_secret", lambda _name: "sk-test")

    class _Response:
        status_code = 401

    class _Client:
        def __init__(self, timeout=None) -> None:
            _ = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get(self, url, headers=None):
            _ = (url, headers)
            return _Response()

    monkeypatch.setattr("phone_assistant.settings.self_check.httpx.Client", _Client)
    result = SelfCheckResult(ok=True)
    usable = _cloud_llm_usable(
        {
            "llm": {
                "cloud_api_key_credential": "phone_assistant_cloud_api_key",
                "cloud_base_url": "https://api.openai.com/v1",
            }
        },
        result,
    )
    assert usable is False
    assert any("rejected" in warning for warning in result.warnings)
    assert all("sk-test" not in warning for warning in result.warnings)


def test_self_check_auto_local_model_needs_a_chat_model(tmp_path: Path, monkeypatch):
    config = {
        "app": {"local_only": True},
        "llm": {"ollama_base_url": "http://127.0.0.1:11434/v1"},
        "translate": {"provider": "local", "local_model": "auto"},
        "suggest": {"provider": "local", "local_model": None},
    }
    _patch_self_check_io(monkeypatch, ollama_models={"qwen3.5:9b"})
    result = run_self_check(config, tmp_path)
    assert result.translate_available is True
    assert result.suggest_available is True

    _patch_self_check_io(monkeypatch, ollama_models={"nomic-embed-text:latest", "gpt-oss:120b-cloud"})
    result = run_self_check(config, tmp_path)
    assert result.translate_available is False
    assert result.suggest_available is False

    _patch_self_check_io(monkeypatch, ollama_models=set())
    assert run_self_check(config, tmp_path).translate_available is False


def test_ollama_models_tracks_chat_models(monkeypatch):
    import httpx

    from phone_assistant.settings.self_check import _local_model_available, _ollama_models

    real_client = httpx.Client

    def handler(_request):
        return httpx.Response(
            200,
            json={"models": [{"name": "bge-m3:latest", "details": {"family": "bert"}}]},
        )

    monkeypatch.setattr(
        "phone_assistant.settings.self_check.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    models = _ollama_models("http://127.0.0.1:11434/v1")
    assert models == {"bge-m3:latest"}
    assert _local_model_available(models, "auto") is False
    assert _local_model_available(models, "bge-m3:latest") is True
