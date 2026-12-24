from phone_assistant.llm.providers.openai_compatible import OpenAICompatibleProvider


class OllamaProvider(OpenAICompatibleProvider):
    def __init__(self, base_url: str) -> None:
        super().__init__(base_url=base_url, api_key=None, name="ollama")