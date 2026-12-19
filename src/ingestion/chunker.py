from __future__ import annotations

import hashlib
from dataclasses import dataclass
from langchain_text_splitter import RecursiveCharacterTextSplitter

from src.ingestion.loader import LoadedPage


@dataclass(frozen=True)
class DocumentChunk:
    # Dataclass of Document Chunk
    vector_id: str
    doc_id: str
    source: str
    page: int
    chunk_index: int
    total_pages: int
    text: str

    # Construct a unique vector ID for the chunk using SHA256 hash of the text
    def to_metadat(self) -> dict[str, str | int]:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "total_pages": self.total_pages,
            "text": self.text,
        }

# Compute a unique document ID based on the source filename using SHA256 hash
def compute_doc_id(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]

# Construct a unique vector ID for the chunk using SHA256 hash of the text
def make_vector_id(doc_id: str, chunk_index: int, text: str)-> str:
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{doc_id}:{chunk_index:04d}:{content_hash}"


# Chunk the loaded pages into smaller chunks based on the specified chunk size and overlap
def chunk_pages(
    pages: list[LoadedPage],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
)-> list[DocumentChunk]:
    if chunk_overlap >= chunk_size:
    # If the chunk overlap is greater than or equal to the chunk size, raise a ValueError indicating that the overlap must be smaller than the chunk size.
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

# Create a RecursiveCharacterTextSplitter instance with the specified chunk size, overlap, and separators for splitting the text into chunks.
    splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators= ["\n\n", "\n", ", ",". ","! ", "; ","? ", " ", ""]
    )

    # Create an empty list to store the resulting DocumentChunk objects, a set to keep track of seen texts for deduplication, and a dictionary to keep track of the global index of chunks by document ID.
    chunks: list[DocumentChunk] = []
    seen_texts: set[tuple[str, str]] = set()
    global_idx_by_doc: dict[str, int] = {}

    for page in pages:
        # Compute a unique document ID for the page using the compute_doc_id function.
        doc_id = compute_doc_id(page.source)
        # Split the text of the page into smaller chunks using the RecursiveCharacterTextSplitter instance. For each chunk, clean it up by stripping whitespace, check for duplicates, and create a DocumentChunk object with the appropriate metadata.
        for piece in splitter.split_text(page.text):
            cleaned = piece.strip()
            if not cleaned:
                continue
            dedupe_key = (doc_id, cleaned)
            if dedupe_key in seen_texts:
                continue
            seen_texts.add(dedupe_key)

            chunk_idx = global_idx_by_doc.get(doc_id, 0)
            global_idx_by_doc[doc_id] = chunk_idx + 1

            chunks.append(
                DocumentChunk(
                    vector_id=make_vector_id(doc_id, chunk_idx, cleaned),
                    doc_id=doc_id,
                    source=page.source,
                    page=page.page,
                    chunk_index=chunk_idx,
                    total_pages=page.total_pages,
                    text=cleaned
                )
            )
    return chunks
