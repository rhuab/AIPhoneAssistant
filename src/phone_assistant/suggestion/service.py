from __future__ import annotations

import json
import re

from phone_assistant.call.events import SuggestionPayload
from phone_assistant.llm.client import AUTO_MODEL, LLMMessage, is_auto_model
from phone_assistant.llm.router import LLMRouter
from phone_assistant.memory.retrieval import MemoryRetriever


class SuggestionService:
    def __init__(
        self,
        router: LLMRouter,
        config: dict,
        retriever: MemoryRetriever,
        enabled: bool = True,
    ) -> None:
        self._router = router
        self._config = config
        self._retriever = retriever
        self.enabled = enabled
        self.active_provider = router.active_provider if enabled else "unavailable"

    def suggest(self, question_en: str) -> SuggestionPayload:
        if not self.enabled:
            self.active_provider = "unavailable"
            return SuggestionPayload(
                question_en=question_en,
                replies_en=[],
                keywords=[],
                memory_ids=[],
                basis_summaries=[],
            )
        memories = self._retriever.retrieve_for_question(question_en, limit=3)
        memory_block = "\n\n".join(
            f"[{item.id}] {item.title}\n{item.content}" for item in memories if item.id is not None
        )
        prompt = (
            "You help a candidate answer HR interview questions in English.\n"
            "Use ONLY the confirmed memories below. If nothing fits, provide a cautious generic answer "
            "and explicitly say no direct experience was found.\n"
            "Return JSON with keys: replies (array of 2-3 short spoken English sentences), "
            "keywords (array of 3 phrases), basis_summaries (array of short citations).\n\n"
            f"Question: {question_en}\n\nMemories:\n{memory_block or 'None'}"
        )
        model, fallback = _select_models(self._config, "suggest")
        raw = self._router.chat(
            [LLMMessage(role="user", content=prompt)],
            model=model,
            fallback_model=fallback,
        )
        self.active_provider = self._router.active_provider
        payload = _parse_json(raw)
        memory_ids = [item.id for item in memories if item.id is not None]
        return SuggestionPayload(
            question_en=question_en,
            replies_en=payload.get("replies", ["Let me share a relevant example from my background."]),
            keywords=payload.get("keywords", []),
            memory_ids=memory_ids,
            basis_summaries=payload.get("basis_summaries", [item.title for item in memories]),
        )


def _select_models(config: dict, section: str) -> tuple[str, str]:
    cfg = config[section]
    local_model = cfg.get("local_model")
    if is_auto_model(local_model):
        local_model = AUTO_MODEL
    cloud_model = cfg["cloud_model"]
    local_only = bool((config.get("app") or {}).get("local_only", False))
    provider = cfg.get("provider", "cloud")
    if local_only or provider == "local":
        fallback = local_model if local_only else cloud_model
        return local_model, fallback
    return cloud_model, local_model


def _parse_json(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}