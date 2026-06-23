"""خدمة Hybrid Retrieval تسلسلية: BM25 candidates ثم Embedding reranking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, TypedDict

import numpy as np

from src.indexing import EmbeddingService, SearchResult
from src.retrieval.hybrid_parallel_service import BM25RetrievalService

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 10
DEFAULT_CANDIDATE_POOL_SIZE = 100


class HybridSerialSearchResult(TypedDict):
    """نتيجة نهائية جاهزة لاحقاً للـ Evaluation."""

    doc_id: str
    score: float
    bm25_score: float
    embedding_score: float
    bm25_rank: int


class HybridSerialResults(TypedDict):
    """مخرجات Hybrid Serial Retrieval."""

    query: str
    top_k: int
    candidate_pool_size: int
    candidate_count: int
    results: list[HybridSerialSearchResult]
    candidates: list[SearchResult]


class CandidateGenerator(Protocol):
    """واجهة مرحلة Candidate Generation."""

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """إرجاع مرشحين مرتبين."""


class EmbeddingReranker(Protocol):
    """واجهة مرحلة Embedding Reranking."""

    def encode_query(self, query: str) -> np.ndarray:
        """معالجة query ثم تحويله إلى embedding."""

    def load_embeddings(self) -> dict[str, np.ndarray]:
        """تحميل document embeddings."""


@dataclass(frozen=True)
class HybridSerialConfig:
    """إعدادات Hybrid Serial Retrieval."""

    candidate_pool_size: int = DEFAULT_CANDIDATE_POOL_SIZE

    def __post_init__(self) -> None:
        if self.candidate_pool_size <= 0:
            raise ValueError(
                "candidate_pool_size must be positive, "
                f"got {self.candidate_pool_size}"
            )


class HybridSerialRetrievalService:
    """استرجاع تسلسلي قابل لإعادة الاستخدام: BM25 ثم Embedding Similarity."""

    def __init__(
        self,
        config: HybridSerialConfig | None = None,
        bm25_service: CandidateGenerator | None = None,
        embedding_service: EmbeddingReranker | None = None,
    ) -> None:
        self._config = config or HybridSerialConfig()
        self._bm25_service = bm25_service or BM25RetrievalService()
        self._embedding_service = embedding_service or EmbeddingService()
        self._document_embeddings: dict[str, np.ndarray] | None = None

    @property
    def config(self) -> HybridSerialConfig:
        """إعدادات الخدمة."""
        return self._config

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        k1: float | None = None,
        b: float | None = None,
    ) -> HybridSerialResults:
        """جلب N مرشحاً عبر BM25 ثم إعادة ترتيبهم باستخدام Embedding Similarity."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        candidate_pool_size = max(top_k, self._config.candidate_pool_size)
        logger.info(
            "بدء Hybrid Serial Retrieval: candidate_pool=%d top_k=%d",
            candidate_pool_size,
            top_k,
        )

        candidates = self._bm25_service.search(
            query,
            candidate_pool_size,
            k1=k1,
            b=b,
        )
        reranked_results = self._rerank_candidates(query, candidates, top_k)

        logger.info("عدد المرشحين: %d", len(candidates))
        return {
            "query": query,
            "top_k": top_k,
            "candidate_pool_size": candidate_pool_size,
            "candidate_count": len(candidates),
            "results": reranked_results,
            "candidates": candidates,
        }

    def _rerank_candidates(
        self,
        query: str,
        candidates: list[SearchResult],
        top_k: int,
    ) -> list[HybridSerialSearchResult]:
        if not candidates:
            return []

        document_embeddings = self._ensure_document_embeddings()
        query_embedding = self._embedding_service.encode_query(query)
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            raise ValueError("Query embedding norm is zero")

        reranked: list[HybridSerialSearchResult] = []
        for bm25_rank, candidate in enumerate(candidates, start=1):
            doc_id = candidate["doc_id"]
            document_embedding = document_embeddings.get(doc_id)
            if document_embedding is None:
                logger.warning("لا يوجد embedding للوثيقة المرشحة: %s", doc_id)
                continue

            embedding_score = self._cosine_similarity(
                query_embedding=query_embedding,
                document_embedding=document_embedding,
                query_norm=query_norm,
            )
            reranked.append(
                {
                    "doc_id": doc_id,
                    "score": embedding_score,
                    "bm25_score": float(candidate["score"]),
                    "embedding_score": embedding_score,
                    "bm25_rank": bm25_rank,
                }
            )

        return sorted(reranked, key=lambda result: result["score"], reverse=True)[:top_k]

    def _ensure_document_embeddings(self) -> dict[str, np.ndarray]:
        if self._document_embeddings is None:
            self._document_embeddings = self._embedding_service.load_embeddings()

        if not self._document_embeddings:
            raise ValueError("Document embeddings are empty")

        return self._document_embeddings

    def _cosine_similarity(
        self,
        query_embedding: np.ndarray,
        document_embedding: np.ndarray,
        query_norm: float,
    ) -> float:
        document_vector = np.asarray(document_embedding, dtype=np.float32)
        document_norm = np.linalg.norm(document_vector)
        if document_norm == 0:
            return 0.0

        score = np.dot(document_vector, query_embedding) / (document_norm * query_norm)
        return float(score)


def main() -> None:
    """مثال بحث Hybrid Serial يعرض Top 10 بعد reranking."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service = HybridSerialRetrievalService()
    response = service.search(query="what is quora", top_k=10)

    print(f"Query              : {response['query']}")
    print(f"Candidate pool size: {response['candidate_pool_size']}")
    print(f"Candidate count    : {response['candidate_count']}")
    print("Top 10 Results:")
    for rank, result in enumerate(response["results"], start=1):
        print(
            f"{rank:02d}. doc_id={result['doc_id']} "
            f"score={result['score']:.6f} "
            f"bm25={result['bm25_score']:.6f} "
            f"bm25_rank={result['bm25_rank']}"
        )


if __name__ == "__main__":
    main()
