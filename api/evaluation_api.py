"""
Evaluation Service — FastAPI
==============================
يوفر REST API لعرض نتائج التقييم وتشغيل Benchmark مصغّر.

التشغيل:
    uvicorn api.evaluation_api:app --host 0.0.0.0 --port 8002 --reload

Endpoints:
    GET  /health          التحقق من حالة الخدمة
    GET  /results         استرجاع نتائج التقييم المحفوظة
    GET  /results/bonus   استرجاع نتائج التقييم مع FAISS
    POST /run             تشغيل Benchmark مصغّر (query_limit للتحكم في الحجم)
"""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.evaluation.evaluation_service import (
    EvaluationConfig,
    EvaluationService,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT_DIR / "data" / "evaluation" / "evaluation_results.json"
BONUS_RESULTS_PATH = ROOT_DIR / "data" / "evaluation" / "evaluation_results_with_bonus.json"

app = FastAPI(
    title="IR Evaluation Service",
    description="خدمة تقييم نماذج الاسترجاع — تعرض مقاييس MAP, nDCG, Precision, Recall",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    service: str
    port: int


class MetricSummary(BaseModel):
    precision_at_k: float
    recall_at_k: float
    average_precision_at_k: float
    ndcg_at_k: float


class ModelResult(BaseModel):
    model_name: str
    metrics: MetricSummary
    evaluated_queries: int
    elapsed_seconds: float


class EvaluationResultsResponse(BaseModel):
    config: dict
    results: dict[str, ModelResult]


class BenchmarkRequest(BaseModel):
    """إعدادات Benchmark المصغّر."""

    query_limit: int = Field(
        default=100,
        ge=10,
        le=500,
        description="عدد الاستعلامات للتقييم (10–500 للسرعة)",
    )
    top_k: int = Field(default=10, ge=1, le=20)
    use_faiss: bool = Field(default=False)
    models: list[str] | None = Field(
        default=None,
        description="قائمة النماذج — None لتشغيل الكل",
    )


class BenchmarkStatusResponse(BaseModel):
    status: str
    message: str
    query_limit: int


def _load_results_file(path: Path) -> dict:
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"نتائج التقييم غير موجودة في: {path}. شغّل /run أولاً.",
        )
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"تعذّر قراءة ملف النتائج: {exc}") from exc


def _parse_results(raw: dict) -> EvaluationResultsResponse:
    summary = raw.get("summary", {})
    parsed_results: dict[str, ModelResult] = {}
    for model_name, data in summary.items():
        metrics_raw = data.get("metrics", {})
        parsed_results[model_name] = ModelResult(
            model_name=data.get("model_name", model_name),
            metrics=MetricSummary(
                precision_at_k=metrics_raw.get("precision_at_k", 0.0),
                recall_at_k=metrics_raw.get("recall_at_k", 0.0),
                average_precision_at_k=metrics_raw.get("average_precision_at_k", 0.0),
                ndcg_at_k=metrics_raw.get("ndcg_at_k", 0.0),
            ),
            evaluated_queries=data.get("evaluated_queries", 0),
            elapsed_seconds=data.get("elapsed_seconds", 0.0),
        )
    return EvaluationResultsResponse(
        config=raw.get("config", {}),
        results=parsed_results,
    )


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check() -> HealthResponse:
    """التحقق من أن الخدمة تعمل."""
    return HealthResponse(status="ok", service="evaluation", port=8002)


@app.get("/results", response_model=EvaluationResultsResponse, tags=["Results"])
def get_results() -> EvaluationResultsResponse:
    """
    إرجاع نتائج التقييم الأساسية (بدون FAISS).
    يقرأ من `data/evaluation/evaluation_results.json`.
    """
    raw = _load_results_file(RESULTS_PATH)
    return _parse_results(raw)


@app.get("/results/bonus", response_model=EvaluationResultsResponse, tags=["Results"])
def get_bonus_results() -> EvaluationResultsResponse:
    """
    إرجاع نتائج التقييم مع FAISS (Bonus).
    يقرأ من `data/evaluation/evaluation_results_with_bonus.json`.
    """
    raw = _load_results_file(BONUS_RESULTS_PATH)
    return _parse_results(raw)


_benchmark_running = False


@app.post("/run", response_model=BenchmarkStatusResponse, tags=["Benchmark"])
def run_benchmark(request: BenchmarkRequest, background_tasks: BackgroundTasks) -> BenchmarkStatusResponse:
    """
    تشغيل Benchmark مصغّر في الخلفية.

    - **query_limit**: عدد الاستعلامات (10–500) للتحكم في وقت التشغيل
    - **top_k**: عدد النتائج لكل استعلام
    - **use_faiss**: تفعيل FAISS (يستغرق وقتاً أطول)
    - **models**: قائمة النماذج، أو null لتشغيل الكل

    النتائج تُحفظ تلقائياً في `data/evaluation/`.
    """
    global _benchmark_running
    if _benchmark_running:
        raise HTTPException(
            status_code=409,
            detail="Benchmark يعمل الآن. انتظر حتى ينتهي ثم أعد المحاولة.",
        )

    valid_models = {"tfidf", "bm25", "embedding", "hybrid_parallel", "hybrid_serial"}
    if request.models:
        invalid = set(request.models) - valid_models
        if invalid:
            raise HTTPException(
                status_code=422,
                detail=f"نماذج غير معروفة: {invalid}. الخيارات المتاحة: {valid_models}",
            )

    background_tasks.add_task(
        _run_benchmark_task,
        query_limit=request.query_limit,
        top_k=request.top_k,
        use_faiss=request.use_faiss,
        models=request.models,
    )

    return BenchmarkStatusResponse(
        status="started",
        message=(
            f"Benchmark بدأ في الخلفية على {request.query_limit} استعلام. "
            "استعلم من GET /results بعد الانتهاء."
        ),
        query_limit=request.query_limit,
    )


def _run_benchmark_task(
    query_limit: int,
    top_k: int,
    use_faiss: bool,
    models: list[str] | None,
) -> None:
    global _benchmark_running
    _benchmark_running = True
    try:
        config = EvaluationConfig(
            top_k=top_k,
            query_limit=query_limit,
            use_faiss=use_faiss,
            show_progress_bar=True,
        )
        service = EvaluationService(config=config)
        model_names = models or None  # type: ignore[assignment]
        service.run_benchmark(model_names=model_names)  # type: ignore[arg-type]
        logger.info("Benchmark انتهى بنجاح — query_limit=%d", query_limit)
    except Exception:
        logger.exception("خطأ أثناء تشغيل Benchmark")
    finally:
        _benchmark_running = False


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.evaluation_api:app", host="0.0.0.0", port=8002, reload=True)
