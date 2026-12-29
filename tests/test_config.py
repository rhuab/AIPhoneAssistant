from pathlib import Path

import yaml

from phone_assistant.settings.config import load_config, save_user_config


def test_data_dir_env_overrides_default_location(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(tmp_path / "dev-data"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    config = load_config()

    assert Path(config["app"]["resolved_data_dir"]) == tmp_path / "dev-data"
    assert (tmp_path / "dev-data").is_dir()
    assert not (tmp_path / "local" / "AIPhoneAssistant").exists()


def test_data_dir_defaults_to_local_app_data(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("PHONE_ASSISTANT_DATA_DIR", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    config = load_config()

    assert Path(config["app"]["resolved_data_dir"]) == tmp_path / "local" / "AIPhoneAssistant"


def test_save_user_config_omits_runtime_keys_and_unknown_sections(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(tmp_path / "dev-data"))
    config = load_config()
    config["app"]["local_only"] = True
    config["secret_runtime"] = {"token": "nope"}
    save_user_config(config, tmp_path / "dev-data")
    saved = yaml.safe_load((tmp_path / "dev-data" / "config.yaml").read_text(encoding="utf-8"))
    assert "resolved_data_dir" not in saved.get("app", {})
    assert "secret_runtime" not in saved
    assert set(saved) <= {
        "app",
        "audio",
        "asr",
        "translate",
        "suggest",
        "llm",
        "recording",
        "privacy",
        "hotkeys",
    }
    assert saved["app"]["local_only"] is True


def test_user_override_deep_merges_nested_sections(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "dev-data"
    data_dir.mkdir()
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(data_dir))
    (data_dir / "config.yaml").write_text(
        "app:\n  local_only: true\naudio:\n  sample_rate: 8000\n",
        encoding="utf-8",
    )

    config = load_config()

    assert config["app"]["local_only"] is True
    assert config["audio"]["sample_rate"] == 8000
    assert config["audio"]["channels"] == 1
    assert Path(config["app"]["resolved_data_dir"]) == data_dir


def test_local_llm_model_defaults_to_auto_and_accepts_override(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "dev-data"
    data_dir.mkdir()
    monkeypatch.setenv("PHONE_ASSISTANT_DATA_DIR", str(data_dir))
    (data_dir / "config.yaml").write_text("suggest:\n  local_model: qwen3.5:9b\n", encoding="utf-8")

    config = load_config()

    assert config["translate"]["local_model"] == "auto"
    assert config["suggest"]["local_model"] == "qwen3.5:9b"
