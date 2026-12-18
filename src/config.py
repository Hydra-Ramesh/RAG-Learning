from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# AI Models
# This model will help to generate embeddings for the documents and queries.
DEFAULT_EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
# This model will help to generate responses for the queries.
DEFAULT_LLM_MODEL="llama-3.3-70b-versatile"

SUGGESTED_GROQ_MODEL: tuple[str, ...]=(
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-versatile",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b"
)

# Which Type of Document We will allow to upload and process.
SUPPORTED_EXTENSIONS: tuple[str, ...]=(
    ".pdf",
    ".txt",
    ".docx",
    ".pptx",
    ".csv"
)

# RAG Configurations
class Settings:
    """Runtime Settings for the RAG Application."""

    # Load environment variables from .env file
    upstash_url: str = ""
    upstash_token: str = ""
    groq_api_key: str = ""
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    groq_model: str = DEFAULT_LLM_MODEL
    namespace: str = ""

    # Ingestion parameters
    chunk_size: int = 800
    chunk_overlap: int = 150
    upsert_batch_size: int = 100

    # Retrieval and Reranking parameters
    top_k: int =4
    fetch_k: int = 12
    min_score: float = 0.0
    use_hybrid_rerank: bool = True
    hybrid_alpha: float = 0.75
    use_mmr: bool = True
    mmr_lambda: float = 0.7

    #Generation parameters
    temperature: float = 0.2
    use_query_rewriting: bool = True
    max_history_turns: int = 4

    @property
    def has_upstash_credentials(self) -> bool:
        return bool(self.upstash_url.strip() and self.upstash_token.strip())
    
    @property
    def has_groq_key(self) -> bool:
        return bool(self.groq_api_key.strip())



# Load environment variables from .env file
def load_settings_from_env() -> Settings:
    load_dotenv()
    return Settings(
        upstash_url=os.getenv("UPSTASH_URL", ""),
        upstash_token=os.getenv("UPSTASH_TOKEN", ""),
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        embedding_model=os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL),
        namespace=os.getenv("UPSTASH_NAMESPACE", "").strip()
    )