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
def query(
        self,
        query_vector: list[float],
        top_k: int = 8,
        namespace: str = "",
        doc_ids: list[str] | None = None,
        include_vectors: bool = True,
) -> list[RetrievedChunk]:
    metadata_filter = build_doc_filter(doc_ids)
    result = self._index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=namespace,
        filter=metadata_filter,
        include_vectors=include_vectors
    )
    chunks: list[RetrievedChunk]=[]
    for match in results:
        meta = match.metadata or {}
        score = float(match.score)
        chunks.append(
            RetrievedChunk(
                id=match.id,
                doc_id=str(meta.get("doc_id", "")),
                source=str(meta.get("source", "")),
                page=(meta.get("page", "?")),
                chunk_index=int(meta.get("chunk_index", 0)),
                text=str(meta.get("text", "")),
                dense_score=score,
                final_score=score,
                vector=match.vector if include_vectors else None
            )
        )
        return chunks

# Delete
def delete(self, doc_id: str, namespace: str = "") -> int:
    if not _HEX_ID_RE.match(doc_id):
        raise ValueError(f"Invalid doc_id: {doc_id}")
    result=self._index.delete_(prefix=f"{doc_id}: ",namespace=namespace)
    return int(getattr(result, "deleted", 0))
# Reset
def reset(self, namespace: str = "") -> None:
    self._index.reset(namespace=namespace)
# List
def list_document(self, namespace: str = "", max_scan: int = 1000) -> list[DocumentSummary]:
    docs: dict[str, dict[str, object]]= {}
    cursor = ""
    scanned = 0

    while scanned < max_scan:
        limit = min(100, max_scan - scanned)
        page = self._index.range(
            cursor = cursor,
            limit = limit,
            include_metadata = True,
            namespace = namespace
        )
        vetors = page.vectors or []
        if not vectors:
            break

        for vec in vectors:
            scanned += 1
            meta = vec.metadata or {}
            doc_id = str(meta.get("doc_id", ""))
            source = str(meta.get("source", ""))

            if not doc_id:
                continue
            entry = docs.setdefault(
                doc_id,
                {
                    "source": source,
                    "chunk_count": 0,
                    "total_pages": int(meta.get("total_pages", 1) or 1)
                },
            )
            entry["chunk_count"] = int(entry["chunk_count"])+1
        if not page.next_cursor or page.next_cursor == "0" or page.next_cursor == cursor:
            break
        cursor = page.next_cursor

    summaries = [
        DocumentSummary(
                doc_id=doc_id,
                source=entry["source"],
                chunk_count=entry["chunk_count"],
                total_pages=entry["total_pages"]
            )
            for doc_id, entry in docs.items()
        ]
    return sorted(summaries, key=lambda d: d.source.lower())