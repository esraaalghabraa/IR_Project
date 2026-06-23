"""خدمة Hybrid Retrieval متوازية تعيد نتائج BM25 وEmbedding قبل الدمج."""

from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, TypedDict

from src.indexing import EmbeddingService, InvertedIndexConfig, InvertedIndexService, SearchResult
from src.preprocessing import PreprocessingService
from src.utils.performance import current_rss_mb, log_resource_usage

logger = logging.getLogger(__name__)

DEFAULT_PROCESSED_DOCUMENTS_PATH = Path("data/processed/documents.jsonl")
DEFAULT_INVERTED_INDEX_PATH = Path("data/indexes/inverted_index")
DEFAULT_HYBRID_SCORES_PATH = Path("data/indexes/hybrid_parallel")
DEFAULT_TOP_K = 10


class ModelResults(TypedDict):
    """نتائج نموذج واحد مع Scores مستقلة وجاهزة للدمج لاحقاً."""

    results: list[SearchResult]
    scores: dict[str, float]


class HybridParallelResults(TypedDict):
    """مخرجات Hybrid Retrieval قبل Fusion أو Evaluation."""

    query: str
    top_k: int
    bm25: ModelResults
    embedding: ModelResults
    score_paths: dict[str, str]


class RetrievalModel(Protocol):
    """واجهة قابلة للتوسعة لأي نموذج Retrieval مستقل."""

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        use_faiss: bool = False,
    ) -> list[SearchResult]:
        """إرجاع Top-K Results مرتبة تنازلياً."""


def dynamic_bm25_params(num_query_terms: int) -> tuple[float, float]:
    """
    يحدد k1 و b تلقائياً بناءً على عدد كلمات الاستعلام.

    قصير (1-2): k1=1.2, b=0.50  — تطبيع طول أقل
    متوسط (3-5): k1=1.5, b=0.75 — القيم الافتراضية
    طويل  (6+):  k1=2.0, b=0.90  — تشبّع TF أقوى وتطبيع أشد
    """
    if num_query_terms <= 2:
        return 1.2, 0.50
    if num_query_terms <= 5:
        return 1.5, 0.75
    return 2.0, 0.90


@dataclass(frozen=True)
class BM25Config:
    """إعدادات BM25 Retrieval."""

    processed_documents_path: Path = field(
        default_factory=lambda: DEFAULT_PROCESSED_DOCUMENTS_PATH
    )
    index_path: Path = field(default_factory=lambda: DEFAULT_INVERTED_INDEX_PATH)
    use_stemmed_query: bool = False
    k1: float = 1.5
    b: float = 0.75
    use_dynamic_params: bool = True

    def __post_init__(self) -> None:
        if self.k1 <= 0:
            raise ValueError(f"k1 must be positive, got {self.k1}")
        if not 0 <= self.b <= 1:
            raise ValueError(f"b must be between 0 and 1, got {self.b}")


@dataclass(frozen=True)
class BM25SearchParameters:
    """معاملات BM25 القابلة للتعديل وقت تنفيذ الاستعلام."""

    k1: float
    b: float

    def __post_init__(self) -> None:
        if self.k1 <= 0:
            raise ValueError(f"k1 must be positive, got {self.k1}")
        if not 0 <= self.b <= 1:
            raise ValueError(f"b must be between 0 and 1, got {self.b}")


@dataclass(frozen=True)
class HybridParallelConfig:
    """إعدادات خدمة Hybrid Parallel Retrieval."""

    scores_path: Path = field(default_factory=lambda: DEFAULT_HYBRID_SCORES_PATH)


class BM25RetrievalService:
    """خدمة BM25 مستقلة تعيد نتائجها بنفس شكل Embedding Retrieval."""

    def __init__(self, config: BM25Config | None = None) -> None:
        self._config = config or BM25Config()
        self._preprocessing_service = PreprocessingService()
        self._inverted_index_service = InvertedIndexService(
            InvertedIndexConfig(
                processed_documents_path=self._config.processed_documents_path,
                index_path=self._config.index_path,
                use_stemmed_tokens=self._config.use_stemmed_query,
            )
        )
        self._document_lengths: dict[str, int] = {}
        self._inverted_index: dict[str, list[dict[str, object]]] = {}
        self._average_document_length = 0.0
        self._num_documents = 0
        self._is_loaded = False

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        k1: float | None = None,
        b: float | None = None,
        use_faiss: bool = False,
    ) -> list[SearchResult]:
        """تنفيذ BM25 Search وإرجاع Top-K Results."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        query_terms = self._preprocessing_service.get_query_terms(
            query,
            use_stemmed=self._config.use_stemmed_query,
        )
        if not query_terms:
            return []

        parameters = self._resolve_search_parameters(k1=k1, b=b, num_query_terms=len(query_terms))
        self._ensure_index_loaded()
        scores: dict[str, float] = defaultdict(float)

        for term in query_terms:
            postings = self._inverted_index.get(term)
            if not postings:
                continue

            document_frequency = len(postings)
            idf = self._calculate_idf(document_frequency)
            for posting in postings:
                doc_id = str(posting["doc_id"])
                term_frequency = int(posting["term_frequency"])
                scores[doc_id] += idf * self._calculate_term_score(
                    doc_id=doc_id,
                    term_frequency=term_frequency,
                    parameters=parameters,
                )

        ranked_results = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [
            {"doc_id": doc_id, "score": float(score)}
            for doc_id, score in ranked_results[:top_k]
        ]

    def _ensure_index_loaded(self) -> None:
        if self._is_loaded:
            return

        start_time = time.perf_counter()
        start_rss_mb = current_rss_mb()
        logger.info("تحميل BM25 index من الفهرس المعكوس: %s", self._config.index_path)
        self._inverted_index = self._inverted_index_service.load_index()
        metadata = self._inverted_index_service.get_metadata()
        self._document_lengths = {
            str(doc_id): int(length)
            for doc_id, length in dict(metadata["document_lengths"]).items()
        }
        self._num_documents = int(metadata["num_documents"])
        self._average_document_length = float(metadata["average_document_length"])
        if self._num_documents == 0:
            raise ValueError("BM25 index is empty")
        self._is_loaded = True
        logger.info("تم تحميل BM25 index بعدد وثائق: %d", self._num_documents)
        log_resource_usage(logger, "BM25 inverted index", start_time, start_rss_mb)

    def _calculate_idf(self, document_frequency: int) -> float:
        numerator = self._num_documents - document_frequency + 0.5
        denominator = document_frequency + 0.5
        return math.log(1.0 + numerator / denominator)

    def _calculate_term_score(
        self,
        doc_id: str,
        term_frequency: int,
        parameters: BM25SearchParameters,
    ) -> float:
        document_length = self._document_lengths[doc_id]
        length_normalization = 1.0 - parameters.b
        length_normalization += parameters.b * (
            document_length / self._average_document_length
        )
        denominator = term_frequency + parameters.k1 * length_normalization
        return (term_frequency * (parameters.k1 + 1.0)) / denominator

    def _resolve_search_parameters(
        self,
        k1: float | None,
        b: float | None,
        num_query_terms: int = 0,
    ) -> BM25SearchParameters:
        if k1 is not None and b is not None:
            return BM25SearchParameters(k1=k1, b=b)

        if self._config.use_dynamic_params and num_query_terms > 0:
            dynamic_k1, dynamic_b = dynamic_bm25_params(num_query_terms)
            resolved_k1 = k1 if k1 is not None else dynamic_k1
            resolved_b = b if b is not None else dynamic_b
            logger.debug(
                "BM25 dynamic params: terms=%d → k1=%.2f b=%.2f",
                num_query_terms,
                resolved_k1,
                resolved_b,
            )
            return BM25SearchParameters(k1=resolved_k1, b=resolved_b)

        return BM25SearchParameters(
            k1=self._config.k1 if k1 is None else k1,
            b=self._config.b if b is None else b,
        )

class HybridParallelRetrievalService:
    """تشغيل BM25 وEmbedding Retrieval بالتوازي وإرجاع نتائجهما قبل Fusion."""

    def __init__(
        self,
        bm25_service: RetrievalModel | None = None,
        embedding_service: RetrievalModel | None = None,
        config: HybridParallelConfig | None = None,
        max_workers: int = 2,
    ) -> None:
        self._bm25_service = bm25_service or BM25RetrievalService()
        self._embedding_service = embedding_service or EmbeddingService()
        self._config = config or HybridParallelConfig()
        self._max_workers = max_workers

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        k1: float | None = None,
        b: float | None = None,
        use_faiss: bool = False,
    ) -> HybridParallelResults:
        """تنفيذ BM25 وEmbedding Retrieval بالتوازي دون Fusion أو Evaluation."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        logger.info("بدء Hybrid Parallel Retrieval: top_k=%d", top_k)
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            bm25_future = executor.submit(
                self._bm25_service.search,
                query,
                top_k,
                k1=k1,
                b=b,
            )
            embedding_future = executor.submit(
                self._embedding_service.search,
                query,
                top_k,
                use_faiss=use_faiss,
            )

            bm25_results = bm25_future.result()
            embedding_results = embedding_future.result()

        bm25_model_results = self._format_model_results(bm25_results)
        embedding_model_results = self._format_model_results(embedding_results)
        score_paths = self._save_model_scores(
            bm25_scores=bm25_model_results["scores"],
            embedding_scores=embedding_model_results["scores"],
        )

        return {
            "query": query,
            "top_k": top_k,
            "bm25": bm25_model_results,
            "embedding": embedding_model_results,
            "score_paths": score_paths,
        }

    def _format_model_results(self, results: list[SearchResult]) -> ModelResults:
        return {
            "results": results,
            "scores": {
                result["doc_id"]: float(result["score"])
                for result in results
            },
        }

    def _save_model_scores(
        self,
        bm25_scores: dict[str, float],
        embedding_scores: dict[str, float],
    ) -> dict[str, str]:
        self._config.scores_path.mkdir(parents=True, exist_ok=True)
        bm25_path = self._config.scores_path / "bm25_scores.json"
        embedding_path = self._config.scores_path / "embedding_scores.json"

        bm25_path.write_text(
            json.dumps(bm25_scores, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        embedding_path.write_text(
            json.dumps(embedding_scores, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        logger.info("تم حفظ BM25 scores في: %s", bm25_path)
        logger.info("تم حفظ Embedding scores في: %s", embedding_path)

        return {
            "bm25": str(bm25_path),
            "embedding": str(embedding_path),
        }


def main() -> None:
    """مثال بحث Hybrid Parallel يعرض النتائج قبل الدمج."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service = HybridParallelRetrievalService()
    response = service.search(query="what is quora", top_k=10)

    print(f"Query : {response['query']}")
    print("\nBM25 Top 10:")
    for rank, result in enumerate(response["bm25"]["results"], start=1):
        print(f"{rank:02d}. doc_id={result['doc_id']} score={result['score']:.6f}")

    print("\nEmbedding Top 10:")
    for rank, result in enumerate(response["embedding"]["results"], start=1):
        print(f"{rank:02d}. doc_id={result['doc_id']} score={result['score']:.6f}")


if __name__ == "__main__":
    main()
