from pathlib import Path
from unittest.mock import Mock

from phone_assistant.settings.credentials import SERVICE_NAME, delete_secret, get_secret, set_secret
from phone_assistant.settings.self_check import run_self_check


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
    reachable = Mock(return_value=False)
    monkeypatch.setattr("phone_assistant.settings.self_check._reachable", reachable)

    local_only = run_self_check({"app": {"local_only": True}, "llm": {}}, tmp_path)
    assert local_only.ok
    assert any("Microphone" in message for message in local_only.messages)
    assert any("ffmpeg" in warning for warning in local_only.warnings)
    reachable.assert_not_called()

    cloud = run_self_check(
        {
            "app": {"local_only": False},
            "llm": {"ollama_base_url": "http://127.0.0.1:11434/v1"},
        },
        tmp_path,
    )
    assert cloud.ok
    assert any("Ollama" in warning for warning in cloud.warnings)
    reachable.assert_called_once()


def test_self_check_warns_when_bundled_asr_model_is_missing(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("phone_assistant.settings.self_check.sd.query_devices", lambda: [])
    monkeypatch.setattr("phone_assistant.settings.self_check.shutil.which", lambda _name: "ffmpeg")
    monkeypatch.setenv("PHONE_ASSISTANT_MODELS_DIR", str(tmp_path / "missing-models"))
    result = run_self_check(
        {"app": {"local_only": True}, "asr": {"local_model": "large-v3-turbo"}},
        tmp_path,
    )
    assert result.ok
    assert any("Bundled ASR model missing" in warning for warning in result.warnings)


def test_self_check_microphone_failure_is_blocking(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "phone_assistant.settings.self_check.sd.query_devices",
        Mock(side_effect=RuntimeError("no mic")),
    )
    monkeypatch.setattr("phone_assistant.settings.self_check.shutil.which", lambda _name: "ffmpeg")
    result = run_self_check({"app": {"local_only": True}}, tmp_path)
    assert not result.ok
    assert any("Microphone check failed" in message for message in result.messages)
