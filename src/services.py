"""Shared service instances to avoid reloading models on every query."""

from __future__ import annotations

from src.config import Settings, get_settings
from src.embeddings import EmbeddingService
from src.rag import RAGPipeline
from src.vector_store import VectorStore

_embeddings: EmbeddingService | None = None
_store: VectorStore | None = None
_pipeline: RAGPipeline | None = None
_cached_model_name: str | None = None


def get_embedding_service(settings: Settings | None = None) -> EmbeddingService:
    global _embeddings, _cached_model_name

    settings = settings or get_settings()
    if _embeddings is None or _cached_model_name != settings.embedding_model:
        _embeddings = EmbeddingService(settings.embedding_model)
        _cached_model_name = settings.embedding_model

    return _embeddings


def get_vector_store(settings: Settings | None = None) -> VectorStore:
    global _store

    settings = settings or get_settings()
    if _store is None:
        _store = VectorStore(settings, get_embedding_service(settings))

    return _store


def get_rag_pipeline(settings: Settings | None = None) -> RAGPipeline:
    global _pipeline

    settings = settings or get_settings()
    if _pipeline is None:
        _pipeline = RAGPipeline(settings, get_vector_store(settings))

    return _pipeline


def shutdown_services() -> None:
    global _embeddings, _store, _pipeline, _cached_model_name

    if _store is not None:
        _store.close()
        _store = None

    _embeddings = None
    _pipeline = None
    _cached_model_name = None
