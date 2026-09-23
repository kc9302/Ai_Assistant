"""Embedding backends that do not depend on a chat-model provider.

Anthropic does not offer an embeddings endpoint, so the Claude provider needs a
separate embedding backend. The same backends can be used with any provider by
setting ``EMBEDDING_PROVIDER`` in the environment.
"""
from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings

from app.core.settings import settings

logger = logging.getLogger(__name__)

DEFAULT_HF_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def get_huggingface_embeddings(model: str | None = None) -> Embeddings:
    """Local sentence-transformers embeddings (CPU friendly, no API key)."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "langchain-huggingface is required for EMBEDDING_PROVIDER=huggingface. "
            "Install with: uv add langchain-huggingface sentence-transformers"
        ) from exc

    model_name = model or DEFAULT_HF_EMBEDDING_MODEL
    logger.info("Loading HuggingFace embeddings [%s]", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_ollama_embeddings(model: str) -> Embeddings:
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(base_url=settings.LLM_BASE_URL, model=model)


def get_embeddings_backend(model: str) -> Embeddings:
    """Resolve embeddings from ``EMBEDDING_PROVIDER`` (huggingface | ollama)."""
    backend = (settings.EMBEDDING_PROVIDER or "huggingface").lower()
    if backend == "huggingface":
        return get_huggingface_embeddings(model)
    if backend == "ollama":
        return get_ollama_embeddings(model)
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {settings.EMBEDDING_PROVIDER}")
