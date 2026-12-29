from __future__ import annotations

import shutil
import socket
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import sounddevice as sd

from phone_assistant.settings.credentials import get_secret
from phone_assistant.shared.paths import asr_model_path


@dataclass
class SelfCheckResult:
    ok: bool
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    translate_available: bool = True
    suggest_available: bool = True


def run_self_check(config: dict, data_dir: Path) -> SelfCheckResult:
    result = SelfCheckResult(ok=True)
    try:
        sd.query_devices()
        result.messages.append("Microphone subsystem is available.")
    except Exception as exc:  # noqa: BLE001
        result.ok = False
        result.messages.append(f"Microphone check failed: {exc}")

    if shutil.which("ffmpeg") is None:
        result.warnings.append("ffmpeg not found in PATH; some audio features may be limited.")

    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        test_file = data_dir / ".write_test"
        test_file.write_text("ok", encoding="utf-8")
        test_file.unlink()
        result.messages.append(f"Data directory writable: {data_dir}")
    except OSError as exc:
        result.ok = False
        result.messages.append(f"Cannot write to data directory: {exc}")

    asr_cfg = config.get("asr") or {}
    model_name = str(asr_cfg.get("local_model") or "large-v3-turbo")
    model_path = asr_model_path(model_name)
    if (model_path / "model.bin").is_file():
        result.messages.append(f"Bundled ASR model found: {model_path}")
    else:
        result.warnings.append(
            f"Bundled ASR model missing at {model_path}; "
            "run scripts/fetch_asr_model.py before local start. Local Whisper cannot start without it."
        )

    _check_llm_availability(config, result)
    return result


def _check_llm_availability(config: dict, result: SelfCheckResult) -> None:
    local_only = bool((config.get("app") or {}).get("local_only"))
    ollama_models = _ollama_models((config.get("llm") or {}).get("ollama_base_url", ""))
    ollama_reachable = ollama_models is not None
    if ollama_reachable:
        result.messages.append("Ollama endpoint reachable.")
    else:
        result.warnings.append("Ollama endpoint not reachable.")

    cloud_ok = False
    if not local_only:
        cloud_ok = _cloud_llm_usable(config, result)

    result.translate_available = _section_llm_available(
        config, "translate", ollama_models, cloud_ok, default_provider="local"
    )
    result.suggest_available = _section_llm_available(
        config, "suggest", ollama_models, cloud_ok, default_provider="cloud"
    )
    if not result.translate_available:
        result.warnings.append("Translation LLM unavailable; live translation is disabled.")
    if not result.suggest_available:
        result.warnings.append("Suggestion LLM unavailable; reply suggestions are disabled.")
    elif not ollama_reachable and not local_only:
        result.warnings.append("Local LLM will use fallback.")


def _section_llm_available(
    config: dict,
    section: str,
    ollama_models: set[str] | None,
    cloud_ok: bool,
    default_provider: str,
) -> bool:
    cfg = config.get(section) or {}
    local_only = bool((config.get("app") or {}).get("local_only"))
    provider = str(cfg.get("provider") or default_provider)
    fallback = str(cfg.get("fallback") or ("local" if provider == "cloud" else "cloud"))
    local_ok = _local_model_available(ollama_models, str(cfg.get("local_model") or ""))
    if local_only:
        return local_ok
    primary_ok = local_ok if provider == "local" else cloud_ok
    fallback_ok = local_ok if fallback == "local" else cloud_ok if fallback == "cloud" else False
    return primary_ok or fallback_ok


_UNKNOWN_MODELS = object()
_EMBEDDING_FAMILIES = {"bert", "nomic-bert", "xlm-roberta"}


class _OllamaModels(set):
    def __init__(self) -> None:
        super().__init__()
        self.chat_models: set[str] = set()


def _is_chat_model(name: str, item: dict | None = None) -> bool:
    item = item or {}
    if item.get("remote_host") or item.get("remote_model"):
        return False
    lowered = name.lower()
    tag = lowered.rsplit(":", 1)[1] if ":" in lowered else ""
    if tag == "cloud" or tag.endswith("-cloud") or "embed" in lowered:
        return False
    details = item.get("details") or {}
    families = {str(details.get("family") or "").lower()}
    families.update(str(family).lower() for family in details.get("families") or [])
    if families & _EMBEDDING_FAMILIES:
        return False
    capabilities = item.get("capabilities")
    if isinstance(capabilities, list) and capabilities and "completion" not in capabilities:
        return False
    return True


def _local_model_available(ollama_models: set[str] | None | object, model_name: str) -> bool:
    if ollama_models is None:
        return False
    if ollama_models is _UNKNOWN_MODELS:
        return True
    names = ollama_models if isinstance(ollama_models, set) else set()
    if not model_name.strip() or model_name.strip().lower() == "auto":
        if isinstance(names, _OllamaModels):
            return bool(names.chat_models)
        return any(_is_chat_model(name) for name in names)
    if model_name in names:
        return True
    bare = model_name.split(":")[0]
    return any(name == model_name or name.split(":")[0] == bare for name in names)


def _cloud_llm_usable(config: dict, result: SelfCheckResult) -> bool:
    llm_cfg = config.get("llm") or {}
    credential = str(llm_cfg.get("cloud_api_key_credential") or "")
    api_key = get_secret(credential) if credential else None
    if not api_key or not str(api_key).strip():
        result.warnings.append("Cloud API key is missing; cloud LLM is unavailable.")
        return False
    base_url = str(llm_cfg.get("cloud_base_url") or "").rstrip("/")
    if not base_url.startswith("https://"):
        result.warnings.append("Cloud LLM endpoint is not https; cloud LLM is unavailable.")
        return False
    try:
        with httpx.Client(timeout=1.5) as client:
            response = client.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
    except (httpx.HTTPError, socket.gaierror, OSError):
        result.warnings.append("Cloud LLM endpoint not reachable; cloud LLM is unavailable.")
        return False
    if response.status_code in {401, 403}:
        result.warnings.append("Cloud API key was rejected; cloud LLM is unavailable.")
        return False
    if response.status_code >= 500:
        result.warnings.append("Cloud LLM endpoint returned an error; cloud LLM is unavailable.")
        return False
    result.messages.append("Cloud LLM credentials accepted.")
    return True


def _ollama_models(url: str) -> set[str] | None:
    if not url:
        return None
    try:
        with httpx.Client(timeout=1.5) as client:
            response = client.get(url.replace("/v1", "/api/tags"))
        if response.status_code >= 500:
            return None
        try:
            payload = response.json()
        except ValueError:
            return _UNKNOWN_MODELS  # type: ignore[return-value]
        names = _OllamaModels()
        for item in payload.get("models") or []:
            name = str(item.get("name") or item.get("model") or "")
            if name:
                names.add(name)
                if _is_chat_model(name, item):
                    names.chat_models.add(name)
        return names
    except (httpx.HTTPError, socket.gaierror, OSError, ValueError):
        return None


def _reachable(url: str) -> bool:
    return _ollama_models(url) is not None
