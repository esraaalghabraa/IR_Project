"""خدمة تقييم نماذج استرجاع المعلومات على بيانات Quora/BEIR."""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Literal, Mapping, Sequence, TypedDict

from tqdm import tqdm

from src.retrieval import FusionConfig, FusionService, RetrievalService

logger = logging.getLogger(__name__)

DEFAULT_QUERIES_PATH = Path("data/processed/queries.jsonl")
DEFAULT_QRELS_PATH = Path("data/processed/qrels.jsonl")
DEFAULT_RESULTS_PATH = Path("data/evaluation/evaluation_results.json")
DEFAULT_BONUS_RESULTS_PATH = Path("data/evaluation/evaluation_results_with_bonus.json")
DEFAULT_TOP_K = 10
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

EvaluationModelName = Literal[
    "tfidf",
    "bm25",
    "embedding",
    "hybrid_parallel",
    "hybrid_serial",
]
FAISS_EVALUATION_MODELS: tuple[EvaluationModelName, ...] = (
    "embedding",
    "hybrid_parallel",
)


class EvaluationQuery(TypedDict):
    """استعلام تقييم موحد بعد قراءته من JSONL أو BEIR."""

    query_id: str
    text: str


class QueryMetrics(TypedDict):
    """مقاييس تقييم استعلام واحد عند Top-K."""

    precision_at_k: float
    recall_at_k: float
    average_precision_at_k: float
    ndcg_at_k: float


class QueryEvaluationDetail(TypedDict):
    """تفاصيل تقييم استعلام واحد للعرض والتحليل لاحقاً."""

    query_text: str
    retrieved_doc_ids: list[str]
    relevant_doc_ids: list[str]
    metrics: QueryMetrics


class ModelEvaluationResult(TypedDict):
    """نتائج نموذج واحد كاملة وقابلة للحفظ في JSON."""

    model_name: str
    metrics: QueryMetrics
    evaluated_queries: int
    elapsed_seconds: float
    per_query: dict[str, QueryEvaluationDetail]


@dataclass(frozen=True)
class EvaluationConfig:
    """إعدادات خدمة تقييم الاسترجاع."""

    queries_path: Path = field(default_factory=lambda: DEFAULT_QUERIES_PATH)
    qrels_path: Path = field(default_factory=lambda: DEFAULT_QRELS_PATH)
    output_path: Path = field(default_factory=lambda: DEFAULT_RESULTS_PATH)
    top_k: int = DEFAULT_TOP_K
    query_limit: int | None = None
    query_split_count: int = 1
    query_split_index: int = 0
    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B
    use_faiss: bool = False
    show_progress_bar: bool = True

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError(f"top_k must be positive, got {self.top_k}")
        if self.query_limit is not None and self.query_limit <= 0:
            raise ValueError(f"query_limit must be positive, got {self.query_limit}")
        if self.query_split_count <= 0:
            raise ValueError(
                f"query_split_count must be positive, got {self.query_split_count}"
            )
        if not 0 <= self.query_split_index < self.query_split_count:
            raise ValueError(
                "query_split_index must be between 0 and query_split_count - 1, "
                f"got {self.query_split_index}"
            )
        if self.bm25_k1 <= 0:
            raise ValueError(f"bm25_k1 must be positive, got {self.bm25_k1}")
        if not 0 <= self.bm25_b <= 1:
            raise ValueError(f"bm25_b must be between 0 and 1, got {self.bm25_b}")


class EvaluationDataLoader:
    """تحميل queries و qrels من صيغ المشروع أو BEIR القياسية."""

    def load_queries(
        self,
        queries_path: Path = DEFAULT_QUERIES_PATH,
        *,
        split_count: int = 1,
        split_index: int = 0,
        limit: int | None = None,
    ) -> list[EvaluationQuery]:
        """قراءة الاستعلامات مع دعم تقسيمها إلى أجزاء لتقييم دفعات مستقلة."""
        if split_count <= 0:
            raise ValueError(f"split_count must be positive, got {split_count}")
        if not 0 <= split_index < split_count:
            raise ValueError(
                f"split_index must be in [0, {split_count - 1}], got {split_index}"
            )
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")

        query_file = self._resolve_queries_file(queries_path)
        logger.info("تحميل Queries من: %s", query_file)

        queries: list[EvaluationQuery] = []
        for row_index, query in enumerate(self._iter_queries(query_file)):
            if row_index % split_count != split_index:
                continue

            queries.append(query)
            if limit is not None and len(queries) >= limit:
                break

        if not queries:
            raise ValueError(f"No evaluation queries found in: {query_file}")

        logger.info("عدد Queries المحملة للتقييم: %d", len(queries))
        return queries

    def load_qrels(
        self,
        qrels_path: Path = DEFAULT_QRELS_PATH,
    ) -> dict[str, dict[str, int]]:
        """قراءة أحكام الصلة qrels وربط query_id مع doc_id و relevance."""
        qrels_file = self._resolve_qrels_file(qrels_path)
        logger.info("تحميل Qrels من: %s", qrels_file)

        if qrels_file.suffix.lower() == ".jsonl":
            qrels = self._load_qrels_jsonl(qrels_file)
        else:
            qrels = self._load_qrels_tsv(qrels_file)

        if not qrels:
            raise ValueError(f"No qrels found in: {qrels_file}")

        logger.info("عدد Queries التي تملك qrels: %d", len(qrels))
        return qrels

    def _resolve_queries_file(self, queries_path: Path) -> Path:
        path = Path(queries_path)
        if path.is_file():
            return path

        candidates = [
            path / "queries.jsonl",
            path / "queries.tsv",
            path / "dev" / "queries.jsonl",
            path / "beir" / "quora" / "dev" / "queries.jsonl",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(f"Queries file not found: {queries_path}")

    def _resolve_qrels_file(self, qrels_path: Path) -> Path:
        path = Path(qrels_path)
        if path.is_file():
            return path

        candidates = [
            path / "qrels.jsonl",
            path / "qrels" / "dev.tsv",
            path / "dev.tsv",
            path / "beir" / "quora" / "dev" / "qrels" / "dev.tsv",
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        raise FileNotFoundError(f"Qrels file not found: {qrels_path}")

    def _iter_queries(self, queries_file: Path) -> Iterable[EvaluationQuery]:
        suffix = queries_file.suffix.lower()
        if suffix == ".jsonl":
            yield from self._iter_queries_jsonl(queries_file)
            return
        if suffix == ".tsv":
            yield from self._iter_queries_tsv(queries_file)
            return

        raise ValueError(f"Unsupported queries file extension: {queries_file.suffix}")

    def _iter_queries_jsonl(self, queries_file: Path) -> Iterable[EvaluationQuery]:
        with queries_file.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)
                query_id = self._first_present(record, ("id", "_id", "query_id", "qid"))
                text = self._first_present(
                    record,
                    (
                        "original_text",
                        "text",
                        "query",
                        "normalized_text",
                        "processed_text",
                    ),
                )
                if query_id is None or text is None:
                    raise ValueError(
                        f"Invalid query JSONL record at {queries_file}:{line_number}"
                    )

                normalized_text = str(text).strip()
                if not normalized_text:
                    logger.warning("تخطي Query فارغ: %s", query_id)
                    continue

                yield {"query_id": str(query_id), "text": normalized_text}

    def _iter_queries_tsv(self, queries_file: Path) -> Iterable[EvaluationQuery]:
        with queries_file.open("r", encoding="utf-8", newline="") as file:
            sample = file.readline()

        first_row = sample.strip().split("\t")
        has_header = any(
            cell.lower() in {"id", "_id", "query_id", "qid", "text", "query"}
            for cell in first_row
        )

        if has_header:
            with queries_file.open("r", encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file, delimiter="\t")
                yield from self._iter_queries_tsv_dict(reader, queries_file)
                return

        with queries_file.open("r", encoding="utf-8", newline="") as file:
            reader_plain = csv.reader(file, delimiter="\t")
            for line_number, row in enumerate(reader_plain, start=1):
                if len(row) < 2:
                    raise ValueError(
                        f"Invalid query TSV row at {queries_file}:{line_number}"
                    )
                yield {"query_id": str(row[0]), "text": str(row[1]).strip()}

    def _iter_queries_tsv_dict(
        self,
        reader: csv.DictReader,
        queries_file: Path,
    ) -> Iterable[EvaluationQuery]:
        for line_number, row in enumerate(reader, start=2):
            query_id = self._first_present(row, ("id", "_id", "query_id", "qid"))
            text = self._first_present(row, ("text", "query", "original_text"))
            if query_id is None or text is None:
                raise ValueError(f"Invalid query TSV row at {queries_file}:{line_number}")
            yield {"query_id": str(query_id), "text": str(text).strip()}

    def _load_qrels_jsonl(self, qrels_file: Path) -> dict[str, dict[str, int]]:
        qrels: dict[str, dict[str, int]] = {}
        with qrels_file.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                record = json.loads(line)
                query_id = self._first_present(record, ("query_id", "qid", "query-id"))
                doc_id = self._first_present(
                    record,
                    ("doc_id", "corpus_id", "corpus-id", "document_id"),
                )
                relevance = self._first_present(record, ("relevance", "score"))
                if query_id is None or doc_id is None or relevance is None:
                    raise ValueError(
                        f"Invalid qrels JSONL record at {qrels_file}:{line_number}"
                    )

                self._add_qrel(qrels, str(query_id), str(doc_id), int(relevance))

        return qrels

    def _load_qrels_tsv(self, qrels_file: Path) -> dict[str, dict[str, int]]:
        with qrels_file.open("r", encoding="utf-8", newline="") as file:
            sample = file.readline()

        first_row = sample.strip().split("\t")
        has_header = any(
            cell.lower() in {"query-id", "query_id", "qid", "corpus-id", "doc_id"}
            for cell in first_row
        )

        if has_header:
            return self._load_qrels_tsv_with_header(qrels_file)
        return self._load_qrels_tsv_without_header(qrels_file)

    def _load_qrels_tsv_with_header(self, qrels_file: Path) -> dict[str, dict[str, int]]:
        qrels: dict[str, dict[str, int]] = {}
        with qrels_file.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file, delimiter="\t")
            for line_number, row in enumerate(reader, start=2):
                query_id = self._first_present(row, ("query-id", "query_id", "qid"))
                doc_id = self._first_present(
                    row,
                    ("corpus-id", "corpus_id", "doc_id", "document_id"),
                )
                relevance = self._first_present(row, ("score", "relevance"))
                if query_id is None or doc_id is None or relevance is None:
                    raise ValueError(f"Invalid qrels TSV row at {qrels_file}:{line_number}")

                self._add_qrel(qrels, str(query_id), str(doc_id), int(relevance))

        return qrels

    def _load_qrels_tsv_without_header(self, qrels_file: Path) -> dict[str, dict[str, int]]:
        qrels: dict[str, dict[str, int]] = {}
        with qrels_file.open("r", encoding="utf-8", newline="") as file:
            reader = csv.reader(file, delimiter="\t")
            for line_number, row in enumerate(reader, start=1):
                if not row:
                    continue
                if len(row) == 3:
                    query_id, doc_id, relevance = row
                elif len(row) >= 4:
                    query_id, _iteration, doc_id, relevance = row[:4]
                else:
                    raise ValueError(f"Invalid qrels TSV row at {qrels_file}:{line_number}")

                self._add_qrel(qrels, str(query_id), str(doc_id), int(relevance))

        return qrels

    def _add_qrel(
        self,
        qrels: dict[str, dict[str, int]],
        query_id: str,
        doc_id: str,
        relevance: int,
    ) -> None:
        if relevance <= 0:
            return
        qrels.setdefault(query_id, {})[doc_id] = relevance

    def _first_present(
        self,
        record: Mapping[str, object],
        keys: Sequence[str],
    ) -> object | None:
        for key in keys:
            if key in record and record[key] is not None:
                return record[key]
        return None


class MetricsCalculator:
    """حساب Precision, Recall, MAP و nDCG بدقة عند Top-K."""

    def precision_at_k(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_docs: Mapping[str, int],
        k: int = DEFAULT_TOP_K,
    ) -> float:
        self._validate_k(k)
        if not retrieved_doc_ids:
            return 0.0

        top_k_docs = list(retrieved_doc_ids[:k])
        relevant_hits = sum(1 for doc_id in top_k_docs if doc_id in relevant_docs)
        return relevant_hits / k

    def recall_at_k(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_docs: Mapping[str, int],
        k: int = DEFAULT_TOP_K,
    ) -> float:
        self._validate_k(k)
        if not relevant_docs:
            return 0.0

        top_k_docs = list(retrieved_doc_ids[:k])
        relevant_hits = sum(1 for doc_id in top_k_docs if doc_id in relevant_docs)
        return relevant_hits / len(relevant_docs)

    def average_precision_at_k(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_docs: Mapping[str, int],
        k: int = DEFAULT_TOP_K,
    ) -> float:
        self._validate_k(k)
        if not relevant_docs:
            return 0.0

        hits = 0
        precision_sum = 0.0
        top_k_docs = list(retrieved_doc_ids[:k])
        for rank, doc_id in enumerate(top_k_docs, start=1):
            if doc_id not in relevant_docs:
                continue
            hits += 1
            precision_sum += hits / rank

        normalizer = min(len(relevant_docs), k)
        return precision_sum / normalizer if normalizer > 0 else 0.0

    def ndcg_at_k(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_docs: Mapping[str, int],
        k: int = DEFAULT_TOP_K,
    ) -> float:
        self._validate_k(k)
        if not relevant_docs:
            return 0.0

        dcg = self._discounted_cumulative_gain(retrieved_doc_ids[:k], relevant_docs)
        ideal_relevances = sorted(relevant_docs.values(), reverse=True)[:k]
        idcg = self._discounted_cumulative_gain_from_relevances(ideal_relevances)
        if idcg == 0:
            return 0.0
        return dcg / idcg

    def calculate_query_metrics(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_docs: Mapping[str, int],
        k: int = DEFAULT_TOP_K,
    ) -> QueryMetrics:
        """حساب كل المقاييس المطلوبة لاستعلام واحد."""
        return {
            "precision_at_k": self.precision_at_k(retrieved_doc_ids, relevant_docs, k),
            "recall_at_k": self.recall_at_k(retrieved_doc_ids, relevant_docs, k),
            "average_precision_at_k": self.average_precision_at_k(
                retrieved_doc_ids,
                relevant_docs,
                k,
            ),
            "ndcg_at_k": self.ndcg_at_k(retrieved_doc_ids, relevant_docs, k),
        }

    def mean_metrics(self, metrics: Sequence[QueryMetrics]) -> QueryMetrics:
        """حساب المتوسط الحسابي لمقاييس كل الاستعلامات."""
        if not metrics:
            return {
                "precision_at_k": 0.0,
                "recall_at_k": 0.0,
                "average_precision_at_k": 0.0,
                "ndcg_at_k": 0.0,
            }

        count = len(metrics)
        return {
            "precision_at_k": sum(item["precision_at_k"] for item in metrics) / count,
            "recall_at_k": sum(item["recall_at_k"] for item in metrics) / count,
            "average_precision_at_k": (
                sum(item["average_precision_at_k"] for item in metrics) / count
            ),
            "ndcg_at_k": sum(item["ndcg_at_k"] for item in metrics) / count,
        }

    def _discounted_cumulative_gain(
        self,
        retrieved_doc_ids: Sequence[str],
        relevant_docs: Mapping[str, int],
    ) -> float:
        relevances = [int(relevant_docs.get(doc_id, 0)) for doc_id in retrieved_doc_ids]
        return self._discounted_cumulative_gain_from_relevances(relevances)

    def _discounted_cumulative_gain_from_relevances(
        self,
        relevances: Sequence[int],
    ) -> float:
        return sum(
            (2**relevance - 1) / math.log2(rank + 1)
            for rank, relevance in enumerate(relevances, start=1)
        )

    def _validate_k(self, k: int) -> None:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")


class EvaluationService:
    """تشغيل benchmark كامل ومقارنة نماذج الاسترجاع الخمسة."""

    def __init__(
        self,
        config: EvaluationConfig | None = None,
        retrieval_service: RetrievalService | None = None,
        data_loader: EvaluationDataLoader | None = None,
        metrics_calculator: MetricsCalculator | None = None,
    ) -> None:
        self._config = config or EvaluationConfig()
        self._retrieval_service = retrieval_service or self._build_retrieval_service()
        self._data_loader = data_loader or EvaluationDataLoader()
        self._metrics_calculator = metrics_calculator or MetricsCalculator()

    def run_benchmark(
        self,
        model_names: Sequence[EvaluationModelName] | None = None,
    ) -> dict[str, object]:
        """تقييم النماذج المطلوبة وطباعة جدول Markdown وحفظ JSON تفصيلي."""
        selected_models = list(model_names or self._default_model_names())
        queries = self._data_loader.load_queries(
            self._config.queries_path,
            split_count=self._config.query_split_count,
            split_index=self._config.query_split_index,
            limit=self._config.query_limit,
        )
        qrels = self._data_loader.load_qrels(self._config.qrels_path)
        evaluable_queries = [query for query in queries if query["query_id"] in qrels]

        if not evaluable_queries:
            raise ValueError("No loaded queries have matching qrels")

        logger.info(
            "بدء Evaluation: models=%s queries=%d top_k=%d",
            ", ".join(selected_models),
            len(evaluable_queries),
            self._config.top_k,
        )

        model_results: dict[str, ModelEvaluationResult] = {}
        benchmark_started_at = time.perf_counter()
        for model_name in selected_models:
            model_results[model_name] = self.evaluate_model(
                model_name,
                evaluable_queries,
                qrels,
            )

        elapsed_seconds = time.perf_counter() - benchmark_started_at
        report: dict[str, object] = {
            "config": {
                "queries_path": str(self._config.queries_path),
                "qrels_path": str(self._config.qrels_path),
                "top_k": self._config.top_k,
                "query_limit": self._config.query_limit,
                "query_split_count": self._config.query_split_count,
                "query_split_index": self._config.query_split_index,
                "bm25_k1": self._config.bm25_k1,
                "bm25_b": self._config.bm25_b,
                "use_faiss": self._config.use_faiss,
                "vector_store": "faiss" if self._config.use_faiss else None,
            },
            "summary": model_results,
            "elapsed_seconds": elapsed_seconds,
        }

        table = self.format_markdown_table(model_results)
        print(table)
        self.save_results(report)
        logger.info("انتهى Evaluation خلال %.2f ثانية", elapsed_seconds)
        return report

    def run_faiss_bonus_benchmark(
        self,
        model_names: Sequence[EvaluationModelName] | None = None,
    ) -> dict[str, object]:
        """تقييم نماذج الـ Embedding بعد تفعيل FAISS وحفظ تقرير مستقل."""
        bonus_config = replace(
            self._config,
            output_path=DEFAULT_BONUS_RESULTS_PATH,
            use_faiss=True,
        )
        bonus_service = EvaluationService(
            config=bonus_config,
            retrieval_service=self._retrieval_service,
            data_loader=self._data_loader,
            metrics_calculator=self._metrics_calculator,
        )
        return bonus_service.run_benchmark(model_names or FAISS_EVALUATION_MODELS)

    def evaluate_model(
        self,
        model_name: EvaluationModelName,
        queries: Sequence[EvaluationQuery],
        qrels: Mapping[str, Mapping[str, int]],
    ) -> ModelEvaluationResult:
        """تقييم نموذج واحد عبر كل Queries وحساب المتوسطات النهائية."""
        model_started_at = time.perf_counter()
        per_query: dict[str, QueryEvaluationDetail] = {}
        query_metrics: list[QueryMetrics] = []

        progress_bar = tqdm(
            queries,
            desc=f"Evaluating {model_name}",
            unit="query",
            disable=not self._config.show_progress_bar,
        )
        for query in progress_bar:
            query_id = query["query_id"]
            relevant_docs = qrels.get(query_id, {})
            if not relevant_docs:
                continue

            response = self._retrieval_service.search(
                query=query["text"],
                model_type=model_name,
                top_k=self._config.top_k,
                model_params=self._model_params(model_name),
            )
            retrieved_doc_ids = [result["doc_id"] for result in response["results"]]
            metrics = self._metrics_calculator.calculate_query_metrics(
                retrieved_doc_ids,
                relevant_docs,
                self._config.top_k,
            )
            per_query[query_id] = {
                "query_text": query["text"],
                "retrieved_doc_ids": retrieved_doc_ids,
                "relevant_doc_ids": list(relevant_docs.keys()),
                "metrics": metrics,
            }
            query_metrics.append(metrics)

        mean_metrics = self._metrics_calculator.mean_metrics(query_metrics)
        elapsed_seconds = time.perf_counter() - model_started_at
        logger.info(
            "نتائج %s: MAP@%d=%.4f nDCG@%d=%.4f Recall@%d=%.4f Precision@%d=%.4f",
            model_name,
            self._config.top_k,
            mean_metrics["average_precision_at_k"],
            self._config.top_k,
            mean_metrics["ndcg_at_k"],
            self._config.top_k,
            mean_metrics["recall_at_k"],
            self._config.top_k,
            mean_metrics["precision_at_k"],
        )

        return {
            "model_name": model_name,
            "metrics": mean_metrics,
            "evaluated_queries": len(query_metrics),
            "elapsed_seconds": elapsed_seconds,
            "per_query": per_query,
        }

    def format_markdown_table(
        self,
        model_results: Mapping[str, ModelEvaluationResult],
    ) -> str:
        """تنسيق نتائج النماذج كجدول Markdown واضح للـ Terminal."""
        k = self._config.top_k
        lines = [
            f"| Model | MAP@{k} | nDCG@{k} | Recall@{k} | Precision@{k} | Queries |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for model_name, result in model_results.items():
            metrics = result["metrics"]
            lines.append(
                "| "
                f"{model_name} | "
                f"{metrics['average_precision_at_k']:.6f} | "
                f"{metrics['ndcg_at_k']:.6f} | "
                f"{metrics['recall_at_k']:.6f} | "
                f"{metrics['precision_at_k']:.6f} | "
                f"{result['evaluated_queries']} |"
            )
        return "\n".join(lines)

    def save_results(self, report: Mapping[str, object]) -> Path:
        """حفظ تقرير Evaluation التفصيلي لاستخدامه لاحقاً في Streamlit."""
        output_path = self._config.output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("تم حفظ نتائج Evaluation في: %s", output_path)
        return output_path

    def _build_retrieval_service(self) -> RetrievalService:
        rrf_fusion_service = FusionService(
            FusionConfig(
                bm25_weight=0.5,
                embedding_weight=0.5,
                fusion_method="rrf",
                rrf_k=60,
            )
        )
        return RetrievalService(hybrid_parallel_service=rrf_fusion_service)

    def _model_params(self, model_name: EvaluationModelName) -> Mapping[str, float]:
        params: dict[str, float] = {}
        if model_name in {"bm25", "hybrid_parallel", "hybrid_serial"}:
            params.update({"k1": self._config.bm25_k1, "b": self._config.bm25_b})
        if self._config.use_faiss and model_name in FAISS_EVALUATION_MODELS:
            params["use_faiss"] = 1.0
        return params

    def _default_model_names(self) -> tuple[EvaluationModelName, ...]:
        return (
            "tfidf",
            "bm25",
            "embedding",
            "hybrid_parallel",
            "hybrid_serial",
        )


def load_evaluation_queries(
    queries_path: Path = DEFAULT_QUERIES_PATH,
    *,
    split_count: int = 1,
    split_index: int = 0,
    limit: int | None = None,
) -> list[EvaluationQuery]:
    """دالة مباشرة لتحميل وتقسيم Queries من خارج الكلاس."""
    return EvaluationDataLoader().load_queries(
        queries_path,
        split_count=split_count,
        split_index=split_index,
        limit=limit,
    )


def load_qrels(qrels_path: Path = DEFAULT_QRELS_PATH) -> dict[str, dict[str, int]]:
    """دالة مباشرة لتحميل qrels من JSONL أو BEIR TSV."""
    return EvaluationDataLoader().load_qrels(qrels_path)


def precision_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int = DEFAULT_TOP_K,
) -> float:
    """حساب Precision@K."""
    return MetricsCalculator().precision_at_k(retrieved_doc_ids, relevant_docs, k)


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int = DEFAULT_TOP_K,
) -> float:
    """حساب Recall@K."""
    return MetricsCalculator().recall_at_k(retrieved_doc_ids, relevant_docs, k)


def average_precision_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int = DEFAULT_TOP_K,
) -> float:
    """حساب Average Precision@K المستخدم داخل MAP@K."""
    return MetricsCalculator().average_precision_at_k(retrieved_doc_ids, relevant_docs, k)


def ndcg_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_docs: Mapping[str, int],
    k: int = DEFAULT_TOP_K,
) -> float:
    """حساب nDCG@K."""
    return MetricsCalculator().ndcg_at_k(retrieved_doc_ids, relevant_docs, k)


def run_benchmark(
    config: EvaluationConfig | None = None,
    model_names: Sequence[EvaluationModelName] | None = None,
) -> dict[str, object]:
    """دالة تشغيل مباشرة للـ Benchmark الكامل."""
    return EvaluationService(config=config).run_benchmark(model_names)


def run_faiss_bonus_benchmark(
    config: EvaluationConfig | None = None,
    model_names: Sequence[EvaluationModelName] | None = None,
) -> dict[str, object]:
    """دالة تشغيل مباشرة لتقييم Vector Store FAISS وحفظ ملف bonus مستقل."""
    base_config = config or EvaluationConfig()
    bonus_config = replace(
        base_config,
        output_path=DEFAULT_BONUS_RESULTS_PATH,
        use_faiss=True,
    )
    return EvaluationService(config=bonus_config).run_benchmark(
        model_names or FAISS_EVALUATION_MODELS
    )


def main() -> None:
    """تشغيل تقييم النماذج الخمسة وحفظ التقرير النهائي."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for logger_name in (
        "src.retrieval.retrieval_service",
        "src.retrieval.hybrid_parallel_service",
        "src.retrieval.hybrid_serial_service",
        "src.retrieval.fusion_service",
    ):
        logging.getLogger(logger_name).setLevel(logging.WARNING)

    service = EvaluationService()
    service.run_benchmark()


if __name__ == "__main__":
    main()
