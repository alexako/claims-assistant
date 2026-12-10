"""The two seams that make Bedrock a config change instead of a rewrite.

Deliberately tiny. If these grow a third method before M5, something is wrong.
"""

from typing import Protocol


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks at ingest time."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question. Separate from embed_documents because some models
        (bge, e5, Titan) want a different prefix/instruction for queries vs passages."""
        ...


class LLM(Protocol):
    model_name: str

    def generate(self, system: str, prompt: str) -> str:
        """Single-turn completion. No streaming, no tools: we don't need them yet."""
        ...
