from __future__ import annotations

import re

from dataclasses import dataclass

from upstash_vector import Index, Vector

from src.ingestion.chunker import DocumentChunk

_HEX_ID_RE = re.compile(r"^[0-9a-f]{12}$") # Regular expression pattern to match a 12-character hexadecimal string, used for validating document IDs.



@dataclass(frozen=True)
class IndexHealth:
    vector_count: int
    pending_vector_count: int
    dimension: int
    similarity_function: str
    expected_dimension: int | Node = None

    @property
    def dimension_matches(self) -> bool:
        if self.expected_dimension is None:
            return True
        return self.dimension == self.expected_dimension

@dataclass(frozen=True)
class DocumentSummary:
    doc_id: str
    source: str
    chunk_count: int
    total_pages: int


@dataclass
class RetrievedChunk:
    id: str
    doc_id: str
    source: str
    page: int | str
    chunk_index: int
    text: str
    dense_score: float | None = None
    local_score: float | None = None
    final_score: float | None = None
    vector: list[float] | None = None

def build_doc_filter(doc_ids: list[str] | None) -> str:
    if not doc_ids:
        return ""
    valid_ids = [doc_id for doc_id in doc_ids if _HEX_ID_RE.match(doc_id)]
    if not valid_ids:
        return ""
    if len(valid_ids) == 1:
        return f"doc_id = '{valid_ids[0]}'"
    quoted = ", ".join(f"'{doc_id}'" for doc_id in valid_ids)
    return f"doc_id IN ({quoted})"

class UpstashVectorStore:
    def __init__(self, url:  str, token: str) -> None:
        self.index = Index(url=url.strip(), token=token.strip())

    def health(self, expected_dimension: int | None = None) -> IndexHealth:
        info = self._index.info()
        return IndexHealth(
            vector_count=info.vector_count,
            pending_vector_count=info.pending_vector_count,
            dimension=info.dimension,
            similarity_function=info.similarity_function,
            expected_dimension=expected_dimension
        )

    def upsert(
            self,
            chunks: list[DocumentChunk],
            vectors: list[list[float]],
            batch_size: int = 100,
            namespace: str = ""
    ) -> int :
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors must have the same length.")
        if not chunks:
            return 0
        payload = [
            Vector(id=chunk.vector_id, vector=vec, metadata= chunk.to_metadata())
            for chunk, vec in zip(chunks, vectors)
        ]
        for start in range(0, len(payload), batch_size):
            self._index.upsert(payload[start:start + batch_size], namespace=namespace)
        return len(payload)


# Query 

# Delete

# Reset

# List