"""Anthropic LLM. Implemented in M3 (retrieval + generation)."""


class AnthropicLLM:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def generate(self, system: str, prompt: str) -> str:
        raise NotImplementedError("M3")
