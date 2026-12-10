"""sentence-transformers Embedder. Implemented in M2 (ingestion)."""


class LocalEmbedder:
    def __init__(self, model_name: str, dim: int) -> None:
        self.model_name = model_name
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("M2")

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("M2")
