"""RAG pipeline: retrieve context and generate answers via OpenRouter."""

from __future__ import annotations

import re
from dataclasses import dataclass

from openai import OpenAI

from src.config import Settings
from src.vector_store import VectorStore

RELEVANCE_THRESHOLD = 0.50
MIN_TOP_SCORE = 0.42
CITATION_PATTERN = re.compile(r"^CITATION:\s*(\d+)\s*$", re.IGNORECASE | re.MULTILINE)
NOT_AVAILABLE = "The information is not available in the supplied documents."


@dataclass(frozen=True)
class Citation:
    document_name: str
    page_number: int
    retrieved_text: str
    score: float


@dataclass(frozen=True)
class RAGResponse:
    question: str
    answer: str
    citation: Citation | None
    found_in_documents: bool


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided document excerpts.

Rules:
1. Answer strictly from the context. Do not use outside knowledge.
2. The context must directly answer the question — do not infer from loosely related words.
3. If the context does not contain enough information to answer the question, reply exactly with:
   "The information is not available in the supplied documents."
   Do not add a CITATION line in that case.
4. Be concise and factual.
5. Do not invent or guess facts.
6. When you can answer, base your answer on exactly ONE source — the single excerpt that best supports it.
"""


def _format_context(citations: list[Citation]) -> str:
    blocks: list[str] = []
    for index, citation in enumerate(citations, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[Source {index}]",
                    f"Document: {citation.document_name}",
                    f"Page: {citation.page_number}",
                    f"Text: {citation.retrieved_text}",
                ]
            )
        )
    return "\n\n".join(blocks)


def _dedupe_by_page(citations: list[Citation]) -> list[Citation]:
    """Keep the best-scoring chunk for each document page."""
    best_by_page: dict[tuple[str, int], Citation] = {}
    for citation in citations:
        key = (citation.document_name, citation.page_number)
        existing = best_by_page.get(key)
        if existing is None or citation.score > existing.score:
            best_by_page[key] = citation

    return sorted(best_by_page.values(), key=lambda item: item.score, reverse=True)


def _parse_citation_index(raw_answer: str) -> tuple[str, int | None]:
    match = CITATION_PATTERN.search(raw_answer)
    if not match:
        return raw_answer.strip(), None

    answer = CITATION_PATTERN.sub("", raw_answer).strip()
    return answer, int(match.group(1))


class RAGPipeline:
    def __init__(self, settings: Settings, vector_store: VectorStore) -> None:
        self._settings = settings
        self._vector_store = vector_store
        self._client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=settings.openrouter_api_key,
        )

    def ask(self, question: str) -> RAGResponse:
        hits = self._vector_store.search(
            question, top_k=self._settings.retrieval_k
        )
        citations = [
            Citation(
                document_name=hit["document_name"],
                page_number=int(hit["page_number"]),
                retrieved_text=hit["text"],
                score=float(hit["score"]),
            )
            for hit in hits
            if hit.get("text") and hit.get("page_number") is not None
        ]

        unique_pages = _dedupe_by_page(citations)
        relevant = [c for c in unique_pages if c.score >= RELEVANCE_THRESHOLD]
        top_score = unique_pages[0].score if unique_pages else 0.0

        if not relevant or top_score < MIN_TOP_SCORE:
            return RAGResponse(
                question=question,
                answer=NOT_AVAILABLE,
                citation=None,
                found_in_documents=False,
            )

        context_sources = relevant[: self._settings.context_sources]
        user_prompt = (
            f"Question: {question}\n\n"
            f"Context:\n{_format_context(context_sources)}\n\n"
            "Answer the question using only the context above.\n"
            "Then add a blank line and write exactly one line in this format:\n"
            "CITATION: <source number>\n\n"
            "Pick the ONE source number whose text directly supports your answer."
        )

        completion = self._client.chat.completions.create(
            model=self._settings.openrouter_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        raw_answer = (completion.choices[0].message.content or "").strip()
        answer, citation_index = _parse_citation_index(raw_answer)

        if "not available in the supplied documents" in answer.lower():
            return RAGResponse(
                question=question,
                answer=NOT_AVAILABLE,
                citation=None,
                found_in_documents=False,
            )

        chosen = self._resolve_citation(
            citation_index, context_sources, relevant[0]
        )
        return RAGResponse(
            question=question,
            answer=answer,
            citation=chosen,
            found_in_documents=True,
        )

    @staticmethod
    def _resolve_citation(
        citation_index: int | None,
        context_sources: list[Citation],
        fallback: Citation,
    ) -> Citation:
        if (
            citation_index is not None
            and 1 <= citation_index <= len(context_sources)
        ):
            return context_sources[citation_index - 1]
        return fallback
