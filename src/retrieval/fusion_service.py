"""خدمة دمج نتائج Hybrid Retrieval دون تنفيذ Evaluation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Protocol, TypedDict

from src.indexing import SearchResult
from src.retrieval.hybrid_parallel_service import (
    HybridParallelResults,
    HybridParallelRetrievalService,
)

logger = logging.getLogger(__name__)

FusionMethod = Literal["weighted", "rrf"]


class FusedSearchResult(TypedDict):
    """نتيجة نهائية جاهزة لاحقاً للـ Evaluation و UI."""

    doc_id: str
    score: float
    bm25_score: float
    embedding_score: float
    bm25_rank: int | None
    embedding_rank: int | None


class HybridSearchResults(TypedDict):
    """مخرجات البحث الهجين بعد الدمج."""

    query: str
    top_k: int
    fusion_method: FusionMethod
    results: list[FusedSearchResult]
    source_results: HybridParallelResults


class HybridParallelModel(Protocol):
    """واجهة خدمة Hybrid Parallel التي تزوّد Fusion Service بالمصادر الخام."""

    def search(
        self,
        query: str,
        top_k: int,
        k1: float | None = None,
        b: float | None = None,
        use_faiss: bool = False,
    ) -> HybridParallelResults:
        """إرجاع نتائج BM25 وEmbedding قبل الدمج."""


@dataclass(frozen=True)
class FusionConfig:
    """إعدادات قابلة للتعديل لطرق الدمج."""

    bm25_weight: float = 0.5
    embedding_weight: float = 0.5
    fusion_method: FusionMethod = "weighted"
    rrf_k: int = 60
    normalize_weighted_scores: bool = True

    def __post_init__(self) -> None:
        if self.bm25_weight < 0:
            raise ValueError(f"bm25_weight must be non-negative, got {self.bm25_weight}")
        if self.embedding_weight < 0:
            raise ValueError(
                f"embedding_weight must be non-negative, got {self.embedding_weight}"
            )
        if self.bm25_weight == 0 and self.embedding_weight == 0:
            raise ValueError("At least one fusion weight must be positive")
        if self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be positive, got {self.rrf_k}")


class FusionService:
    """دمج نتائج BM25 وEmbedding Retrieval بطريقة قابلة للتوسعة."""

    def __init__(
        self,
        config: FusionConfig | None = None,
        hybrid_parallel_service: HybridParallelModel | None = None,
    ) -> None:
        self._config = config or FusionConfig()
        self._hybrid_parallel_service = (
            hybrid_parallel_service or HybridParallelRetrievalService()
        )

    def weighted_fusion(
        self,
        bm25_results: list[SearchResult],
        embedding_results: list[SearchResult],
        top_k: int,
    ) -> list[FusedSearchResult]:
        """دمج النتائج باستخدام Weighted Score Fusion."""
        self._validate_top_k(top_k)
        bm25_scores = self._scores_by_doc(bm25_results)
        embedding_scores = self._scores_by_doc(embedding_results)

        if self._config.normalize_weighted_scores:
            bm25_scores = self._normalize_scores(bm25_scores)
            embedding_scores = self._normalize_scores(embedding_scores)

        bm25_ranks = self._ranks_by_doc(bm25_results)
        embedding_ranks = self._ranks_by_doc(embedding_results)
        all_doc_ids = set(bm25_scores) | set(embedding_scores)

        fused_scores = {
            doc_id: (
                self._config.bm25_weight * bm25_scores.get(doc_id, 0.0)
                + self._config.embedding_weight * embedding_scores.get(doc_id, 0.0)
            )
            for doc_id in all_doc_ids
        }

        return self._format_fused_results(
            fused_scores=fused_scores,
            bm25_original_scores=self._scores_by_doc(bm25_results),
            embedding_original_scores=self._scores_by_doc(embedding_results),
            bm25_ranks=bm25_ranks,
            embedding_ranks=embedding_ranks,
            top_k=top_k,
        )

    def reciprocal_rank_fusion(
        self,
        bm25_results: list[SearchResult],
        embedding_results: list[SearchResult],
        top_k: int,
    ) -> list[FusedSearchResult]:
        """دمج النتائج باستخدام Reciprocal Rank Fusion (RRF)."""
        self._validate_top_k(top_k)
        bm25_scores = self._scores_by_doc(bm25_results)
        embedding_scores = self._scores_by_doc(embedding_results)
        bm25_ranks = self._ranks_by_doc(bm25_results)
        embedding_ranks = self._ranks_by_doc(embedding_results)
        all_doc_ids = set(bm25_ranks) | set(embedding_ranks)

        fused_scores: dict[str, float] = {}
        for doc_id in all_doc_ids:
            score = 0.0
            if doc_id in bm25_ranks:
                score += self._config.bm25_weight / (
                    self._config.rrf_k + bm25_ranks[doc_id]
                )
            if doc_id in embedding_ranks:
                score += self._config.embedding_weight / (
                    self._config.rrf_k + embedding_ranks[doc_id]
                )
            fused_scores[doc_id] = score

        return self._format_fused_results(
            fused_scores=fused_scores,
            bm25_original_scores=bm25_scores,
            embedding_original_scores=embedding_scores,
            bm25_ranks=bm25_ranks,
            embedding_ranks=embedding_ranks,
            top_k=top_k,
        )

    def hybrid_search(
        self,
        query: str,
        top_k: int = 10,
        k1: float | None = None,
        b: float | None = None,
        use_faiss: bool = False,
    ) -> HybridSearchResults:
        """تنفيذ Hybrid Parallel Retrieval ثم دمج النتائج النهائية."""
        self._validate_top_k(top_k)
        logger.info(
            "بدء Hybrid Search بالدمج: method=%s top_k=%d",
            self._config.fusion_method,
            top_k,
        )

        source_results = self._hybrid_parallel_service.search(
            query,
            top_k,
            k1=k1,
            b=b,
            use_faiss=use_faiss,
        )
        bm25_results = source_results["bm25"]["results"]
        embedding_results = source_results["embedding"]["results"]

        if self._config.fusion_method == "weighted":
            fused_results = self.weighted_fusion(bm25_results, embedding_results, top_k)
        elif self._config.fusion_method == "rrf":
            fused_results = self.reciprocal_rank_fusion(
                bm25_results,
                embedding_results,
                top_k,
            )
        else:
            raise ValueError(f"Unsupported fusion method: {self._config.fusion_method}")

        return {
            "query": query,
            "top_k": top_k,
            "fusion_method": self._config.fusion_method,
            "results": fused_results,
            "source_results": source_results,
        }

    def _format_fused_results(
        self,
        fused_scores: dict[str, float],
        bm25_original_scores: dict[str, float],
        embedding_original_scores: dict[str, float],
        bm25_ranks: dict[str, int],
        embedding_ranks: dict[str, int],
        top_k: int,
    ) -> list[FusedSearchResult]:
        ranked_items = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        return [
            {
                "doc_id": doc_id,
                "score": float(score),
                "bm25_score": float(bm25_original_scores.get(doc_id, 0.0)),
                "embedding_score": float(embedding_original_scores.get(doc_id, 0.0)),
                "bm25_rank": bm25_ranks.get(doc_id),
                "embedding_rank": embedding_ranks.get(doc_id),
            }
            for doc_id, score in ranked_items[:top_k]
        ]

    def _normalize_scores(self, scores: dict[str, float]) -> dict[str, float]:
        if not scores:
            return {}

        min_score = min(scores.values())
        max_score = max(scores.values())
        if max_score == 0:
            return {doc_id: 0.0 for doc_id in scores}
        if min_score >= 0:
            return {
                doc_id: score / max_score
                for doc_id, score in scores.items()
            }
        if max_score == min_score:
            return {doc_id: 1.0 for doc_id in scores}

        return {
            doc_id: (score - min_score) / (max_score - min_score)
            for doc_id, score in scores.items()
        }

    def _scores_by_doc(self, results: list[SearchResult]) -> dict[str, float]:
        return {
            result["doc_id"]: float(result["score"])
            for result in results
        }

    def _ranks_by_doc(self, results: list[SearchResult]) -> dict[str, int]:
        return {
            result["doc_id"]: rank
            for rank, result in enumerate(results, start=1)
        }

    def _validate_top_k(self, top_k: int) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")


def main() -> None:
    """مثال بحث Hybrid يعرض Top 10 بعد الدمج."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service = FusionService()
    response = service.hybrid_search(query="what is quora", top_k=10)

    print(f"Query         : {response['query']}")
    print(f"Fusion method : {response['fusion_method']}")
    print("Top 10 Results After Fusion:")
    for rank, result in enumerate(response["results"], start=1):
        print(
            f"{rank:02d}. doc_id={result['doc_id']} "
            f"score={result['score']:.6f} "
            f"bm25={result['bm25_score']:.6f} "
            f"embedding={result['embedding_score']:.6f}"
        )


if __name__ == "__main__":
    main()
