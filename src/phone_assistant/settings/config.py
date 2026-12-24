from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from phone_assistant.shared.paths import default_config_path, user_config_path, user_data_dir


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(user_override_dir: str | None = None) -> dict[str, Any]:
    with default_config_path().open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    data_dir = user_data_dir(config.get("app", {}).get("host_data_dir") or user_override_dir)
    user_path = user_config_path(data_dir)
    if user_path.exists():
        with user_path.open(encoding="utf-8") as handle:
            user_cfg = yaml.safe_load(handle) or {}
        config = _deep_merge(config, user_cfg)
    config.setdefault("app", {})["resolved_data_dir"] = str(data_dir)
    return config


def save_user_config(config: dict[str, Any], data_dir: Path) -> None:
    path = user_config_path(data_dir)
    app_section = dict(config.get("app", {}))
    app_section.pop("resolved_data_dir", None)
    payload = {
        "app": app_section,
        "audio": config.get("audio", {}),
        "asr": config.get("asr", {}),
        "translate": config.get("translate", {}),
        "suggest": config.get("suggest", {}),
        "llm": config.get("llm", {}),
        "recording": config.get("recording", {}),
        "privacy": config.get("privacy", {}),
        "hotkeys": config.get("hotkeys", {}),
    }
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)