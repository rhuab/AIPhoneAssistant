from __future__ import annotations

from phone_assistant.llm.client import AUTO_MODEL, LLMMessage, is_auto_model
from phone_assistant.llm.router import LLMRouter
from phone_assistant.transcription.confidence import markup_text


class TranslationService:
    def __init__(self, router: LLMRouter, config: dict, enabled: bool = True) -> None:
        self._router = router
        self._config = config
        self.enabled = enabled
        self.active_provider = router.active_provider if enabled else "unavailable"

    def translate(self, text_en: str, uncertain_words: list[str] | None = None) -> str:
        if not self.enabled:
            self.active_provider = "unavailable"
            return ""
        uncertain = uncertain_words or []
        marked = markup_text(text_en, uncertain)
        prompt = (
            "Translate the following HR interview English into concise Chinese. "
            "Keep [word?] markers as []. Do not add facts.\n\n"
            f"{marked}"
        )
        model, fallback = _select_models(self._config, "translate")
        result = self._router.chat(
            [LLMMessage(role="user", content=prompt)],
            model=model,
            fallback_model=fallback,
        )
        self.active_provider = self._router.active_provider
        return result.strip()


def _select_models(config: dict, section: str) -> tuple[str, str]:
    cfg = config[section]
    local_model = cfg.get("local_model")
    if is_auto_model(local_model):
        local_model = AUTO_MODEL
    cloud_model = cfg["cloud_model"]
    local_only = bool((config.get("app") or {}).get("local_only", False))
    provider = cfg.get("provider", "local")
    if local_only or provider == "local":
        fallback = local_model if local_only else cloud_model
        return local_model, fallback
    return cloud_model, local_model