"""واجهة موحدة للبحث والترتيب عبر نماذج الاسترجاع المختلفة."""

from __future__ import annotations

import logging
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping, Protocol, TypedDict

from src.indexing import EmbeddingService, InvertedIndexConfig, InvertedIndexService, SearchResult
from src.preprocessing import PreprocessingService
from src.query_refinement import QueryRefinementService
from src.retrieval.fusion_service import FusionService
from src.retrieval.hybrid_parallel_service import BM25RetrievalService
from src.retrieval.hybrid_serial_service import HybridSerialRetrievalService
from src.utils.performance import current_rss_mb, log_resource_usage

logger = logging.getLogger(__name__)

ModelType = Literal[
    "tfidf",
    "bm25",
    "embedding",
    "hybrid_parallel",
    "hybrid_serial",
]

DEFAULT_TOP_K = 10
DEFAULT_PROCESSED_DOCUMENTS_PATH = Path("data/processed/documents.jsonl")
DEFAULT_INVERTED_INDEX_PATH = Path("data/indexes/inverted_index")


class RankedSearchResult(TypedDict):
    """نتيجة موحدة لأي نموذج Retrieval."""

    doc_id: str
    score: float
    rank: int


class RetrievalResponse(TypedDict):
    """مخرجات خدمة Retrieval الموحدة."""

    query: str
    refined_query: str
    model_type: ModelType
    top_k: int
    results: list[RankedSearchResult]


class SearchModel(Protocol):
    """واجهة أي نموذج يعيد نتائج doc_id و score."""

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """إرجاع نتائج مرتبة تنازلياً حسب score."""


@dataclass(frozen=True)
class TFIDFConfig:
    """إعدادات TF-IDF Retrieval."""

    processed_documents_path: Path = field(
        default_factory=lambda: DEFAULT_PROCESSED_DOCUMENTS_PATH
    )
    index_path: Path = field(default_factory=lambda: DEFAULT_INVERTED_INDEX_PATH)
    use_stemmed_query: bool = False


class TFIDFRetrievalService:
    """خدمة TF-IDF تعتمد على الفهرس المعكوس المحفوظ مسبقاً."""

    def __init__(self, config: TFIDFConfig | None = None) -> None:
        self._config = config or TFIDFConfig()
        self._preprocessing_service = PreprocessingService()
        self._inverted_index_service = InvertedIndexService(
            InvertedIndexConfig(
                processed_documents_path=self._config.processed_documents_path,
                index_path=self._config.index_path,
                use_stemmed_tokens=self._config.use_stemmed_query,
            )
        )
        self._inverted_index: dict[str, list[dict[str, object]]] = {}
        self._document_norms: dict[str, float] = {}
        self._document_frequencies: dict[str, int] = {}
        self._num_documents = 0
        self._is_loaded = False

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[SearchResult]:
        """تنفيذ TF-IDF cosine matching وإرجاع Top-K."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        query_terms = self._preprocessing_service.get_query_terms(
            query,
            use_stemmed=self._config.use_stemmed_query,
        )
        if not query_terms:
            return []

        self._ensure_index_loaded()
        query_counts = Counter(query_terms)
        query_weights = {
            term: frequency * self._idf(term)
            for term, frequency in query_counts.items()
        }
        query_norm = math.sqrt(sum(weight * weight for weight in query_weights.values()))
        if query_norm == 0:
            return []

        scores: dict[str, float] = defaultdict(float)
        for term, query_weight in query_weights.items():
            idf = self._idf(term)
            for posting in self._inverted_index.get(term, []):
                doc_id = str(posting["doc_id"])
                term_frequency = int(posting["term_frequency"])
                document_weight = term_frequency * idf
                scores[doc_id] += query_weight * document_weight

        normalized_scores = {
            doc_id: score / (query_norm * self._document_norms[doc_id])
            for doc_id, score in scores.items()
            if self._document_norms.get(doc_id, 0.0) > 0
        }

        ranked_results = sorted(
            normalized_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            {"doc_id": doc_id, "score": float(score)}
            for doc_id, score in ranked_results[:top_k]
        ]

    def _ensure_index_loaded(self) -> None:
        if self._is_loaded:
            return

        start_time = time.perf_counter()
        start_rss_mb = current_rss_mb()
        logger.info("تحميل TF-IDF index من الفهرس المعكوس: %s", self._config.index_path)
        self._inverted_index = self._inverted_index_service.load_index()
        metadata = self._inverted_index_service.get_metadata()
        self._num_documents = int(metadata["num_documents"])

        self._document_frequencies = {
            term: len(postings)
            for term, postings in self._inverted_index.items()
        }
        self._build_document_norms()
        self._is_loaded = True
        logger.info("تم تحميل TF-IDF index بعدد وثائق: %d", self._num_documents)
        log_resource_usage(logger, "TF-IDF inverted index + norms", start_time, start_rss_mb)

    def _build_document_norms(self) -> None:
        squared_norms: dict[str, float] = defaultdict(float)
        for term, postings in self._inverted_index.items():
            idf = self._idf(term)
            for posting in postings:
                doc_id = str(posting["doc_id"])
                term_frequency = int(posting["term_frequency"])
                weight = term_frequency * idf
                squared_norms[doc_id] += weight * weight

        self._document_norms = {
            doc_id: math.sqrt(squared_norm)
            for doc_id, squared_norm in squared_norms.items()
        }

    def _idf(self, term: str) -> float:
        document_frequency = self._document_frequencies.get(term, 0)
        return math.log((self._num_documents + 1) / (document_frequency + 1)) + 1.0

class RetrievalService:
    """خدمة SOA توحد واجهة Retrieval وRanking لكل النماذج."""

    def __init__(
        self,
        tfidf_service: SearchModel | None = None,
        bm25_service: SearchModel | None = None,
        embedding_service: SearchModel | None = None,
        hybrid_parallel_service: FusionService | None = None,
        hybrid_serial_service: HybridSerialRetrievalService | None = None,
        query_refinement_service: QueryRefinementService | None = None,
    ) -> None:
        self._tfidf_service = tfidf_service or TFIDFRetrievalService()
        self._bm25_service = bm25_service or BM25RetrievalService()
        self._embedding_service = embedding_service or EmbeddingService()
        self._hybrid_parallel_service = hybrid_parallel_service or FusionService()
        self._hybrid_serial_service = hybrid_serial_service or HybridSerialRetrievalService()
        self._query_refinement_service = (
            query_refinement_service or QueryRefinementService()
        )

    def search(
        self,
        query: str,
        model_type: ModelType,
        top_k: int = DEFAULT_TOP_K,
        model_params: Mapping[str, float] | None = None,
    ) -> RetrievalResponse:
        """تنفيذ البحث بالنموذج المختار وإرجاع نتائج موحدة مرتبة."""
        self._validate_search_input(query, top_k)
        refined_query = self._refine_query(query)
        logger.info(
            "بدء البحث: model=%s top_k=%d query=%r refined_query=%r",
            model_type,
            top_k,
            query,
            refined_query,
        )

        raw_results = self._search_model(
            query=refined_query,
            model_type=model_type,
            top_k=top_k,
            model_params=model_params or {},
        )
        ranked_results = self._rank_results(raw_results, top_k)

        return {
            "query": query,
            "refined_query": refined_query,
            "model_type": model_type,
            "top_k": top_k,
            "results": ranked_results,
        }

    def _refine_query(self, query: str) -> str:
        result = self._query_refinement_service.refine_query(query)
        refined_query = str(result["refined_query"]).strip()
        if not refined_query:
            raise ValueError("refined query must be a non-empty string")
        return refined_query

    def _search_model(
        self,
        query: str,
        model_type: ModelType,
        top_k: int,
        model_params: Mapping[str, float],
    ) -> list[SearchResult]:
        if model_type == "tfidf":
            return self._tfidf_service.search(query, top_k)
        if model_type == "bm25":
            if "k1" not in model_params and "b" not in model_params:
                return self._bm25_service.search(query, top_k)
            return self._bm25_service.search(
                query,
                top_k,
                k1=model_params.get("k1"),
                b=model_params.get("b"),
            )
        if model_type == "embedding":
            return self._embedding_service.search(
                query,
                top_k,
                use_faiss=bool(model_params.get("use_faiss", False)),
            )
        if model_type == "hybrid_parallel":
            return self._hybrid_parallel_service.hybrid_search(
                query,
                top_k,
                k1=model_params.get("k1"),
                b=model_params.get("b"),
                use_faiss=bool(model_params.get("use_faiss", False)),
            )["results"]
        if model_type == "hybrid_serial":
            return self._hybrid_serial_service.search(
                query,
                top_k,
                k1=model_params.get("k1"),
                b=model_params.get("b"),
            )["results"]

        raise ValueError(f"Unsupported model_type: {model_type}")

    def _rank_results(
        self,
        results: list[SearchResult],
        top_k: int,
    ) -> list[RankedSearchResult]:
        sorted_results = sorted(
            results,
            key=lambda result: float(result["score"]),
            reverse=True,
        )
        return [
            {
                "doc_id": result["doc_id"],
                "score": float(result["score"]),
                "rank": rank,
            }
            for rank, result in enumerate(sorted_results[:top_k], start=1)
        ]

    def _validate_search_input(self, query: str, top_k: int) -> None:
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")


def main() -> None:
    """مثال موحد لعرض Top-K Results من نموذج مختار."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service = RetrievalService()
    response = service.search(query="what is quora", model_type="bm25", top_k=10)

    print(f"Query : {response['query']}")
    print(f"Model : {response['model_type']}")
    print("Top-K Results:")
    for result in response["results"]:
        print(
            f"{result['rank']:02d}. "
            f"doc_id={result['doc_id']} "
            f"score={result['score']:.6f}"
        )


if __name__ == "__main__":
    main()
