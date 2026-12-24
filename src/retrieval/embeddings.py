from __future__ import annotations

from langchain_huggingface import HuggingFaceEmbeddings

from src.config import DEFAULT_EMBEDDING_MODEL

class EmbeddingService:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, device: str = "cpu") -> None:
        self.model_name = model_name
        self._model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encoding_kwargs = {"normalize_embeddings": True},
        )
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._dimension = len(self._model.embed_query("dimension_probe"))
        return self._dimension

    def embed_document(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._model.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._model.embed_query(query)