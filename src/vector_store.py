"""Qdrant vector store for document chunks."""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.config import Settings
from src.embeddings import EmbeddingService
from src.pdf_parser import DocumentChunk


class VectorStore:
    def __init__(
        self,
        settings: Settings,
        embedding_service: EmbeddingService,
    ) -> None:
        self._settings = settings
        self._embeddings = embedding_service
        self._client = self._create_client(settings)

    @staticmethod
    def _create_client(settings: Settings) -> QdrantClient:
        if settings.qdrant_mode == "local":
            settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            return QdrantClient(path=str(settings.qdrant_path))

        return QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )

    def recreate_collection(self) -> None:
        self._client.recreate_collection(
            collection_name=self._settings.qdrant_collection,
            vectors_config=qmodels.VectorParams(
                size=self._embeddings.vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        )

    def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        texts = [chunk.text for chunk in chunks]
        vectors = self._embeddings.embed_texts(texts)

        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={
                    "document_name": chunk.document_name,
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        self._client.upsert(
            collection_name=self._settings.qdrant_collection,
            points=points,
        )

    def search(self, query: str, top_k: int) -> list[dict]:
        query_vector = self._embeddings.embed_query(query)
        response = self._client.query_points(
            collection_name=self._settings.qdrant_collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        hits: list[dict] = []
        for result in response.points:
            payload = result.payload or {}
            hits.append(
                {
                    "score": result.score,
                    "document_name": payload.get("document_name", "unknown"),
                    "page_number": payload.get("page_number"),
                    "text": payload.get("text", ""),
                }
            )
        return hits

    def close(self) -> None:
        self._client.close()
