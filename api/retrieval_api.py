"""
Retrieval Service — FastAPI
============================
يوفر REST API لخدمة الاسترجاع (Retrieval Service).

التشغيل:
    uvicorn api.retrieval_api:app --host 0.0.0.0 --port 8001 --reload

Endpoints:
    GET  /health          التحقق من حالة الخدمة
    GET  /models          قائمة النماذج المتاحة
    POST /search          تنفيذ استعلام بحث وإرجاع Top-K نتائج
"""

from __future__ import annotations

import logging
import os
import time
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.retrieval import RetrievalService
from src.retrieval.retrieval_service import ModelType

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="IR Retrieval Service",
    description="خدمة الاسترجاع — تدعم TF-IDF, BM25, Embedding, Hybrid Parallel, Hybrid Serial",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_retrieval_service: RetrievalService | None = None


def get_retrieval_service() -> RetrievalService:
    global _retrieval_service
    if _retrieval_service is None:
        logger.info("تهيئة RetrievalService...")
        _retrieval_service = RetrievalService()
    return _retrieval_service


AVAILABLE_MODELS: dict[str, str] = {
    "tfidf": "TF-IDF (Inverted Index + Cosine Similarity)",
    "bm25": "BM25 (Okapi BM25 Ranking)",
    "embedding": "Semantic Search (Sentence Transformers)",
    "hybrid_parallel": "Hybrid Parallel (BM25 + Embedding + RRF Fusion)",
    "hybrid_serial": "Hybrid Serial (BM25 Candidates + Embedding Reranking)",
}


class SearchRequest(BaseModel):
    """طلب البحث من العميل."""

    query: str = Field(..., min_length=1, description="نص الاستعلام")
    model: ModelType = Field(default="bm25", description="نموذج الاسترجاع")
    top_k: int = Field(default=10, ge=1, le=100, description="عدد النتائج المطلوبة")
    bm25_k1: float | None = Field(default=None, ge=0.5, le=3.0, description="BM25 k1")
    bm25_b: float | None = Field(default=None, ge=0.0, le=1.0, description="BM25 b")
    use_faiss: bool = Field(default=False, description="استخدام FAISS للبحث الدلالي")

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v.strip()


class SearchResultItem(BaseModel):
    """نتيجة بحث واحدة."""

    rank: int
    doc_id: str
    score: float


class SearchResponse(BaseModel):
    """استجابة البحث الكاملة."""

    query: str
    refined_query: str
    model: str
    top_k: int
    elapsed_seconds: float
    results: list[SearchResultItem]


class HealthResponse(BaseModel):
    status: str
    service: str
    port: int


class ModelsResponse(BaseModel):
    models: dict[str, str]


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check() -> HealthResponse:
    """التحقق من أن الخدمة تعمل."""
    return HealthResponse(status="ok", service="retrieval", port=8001)


@app.get("/models", response_model=ModelsResponse, tags=["Info"])
def list_models() -> ModelsResponse:
    """إرجاع قائمة النماذج المتاحة مع وصف كل منها."""
    return ModelsResponse(models=AVAILABLE_MODELS)


@app.post("/search", response_model=SearchResponse, tags=["Search"])
def search(request: SearchRequest) -> SearchResponse:
    """
    تنفيذ استعلام بحث وإرجاع Top-K نتائج مرتبة.

    - **query**: نص الاستعلام
    - **model**: النموذج المستخدم (tfidf / bm25 / embedding / hybrid_parallel / hybrid_serial)
    - **top_k**: عدد النتائج (1–100)
    - **bm25_k1, bm25_b**: معاملات BM25 الاختيارية
    - **use_faiss**: تفعيل FAISS للنماذج الدلالية
    """
    service = get_retrieval_service()

    model_params: dict[str, Any] = {}
    if request.bm25_k1 is not None:
        model_params["k1"] = request.bm25_k1
    if request.bm25_b is not None:
        model_params["b"] = request.bm25_b
    if request.use_faiss:
        model_params["use_faiss"] = True

    try:
        t0 = time.perf_counter()
        response = service.search(
            query=request.query,
            model_type=request.model,
            top_k=request.top_k,
            model_params=model_params or None,
        )
        elapsed = time.perf_counter() - t0
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("خطأ أثناء البحث")
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}") from exc

    return SearchResponse(
        query=response["query"],
        refined_query=response["refined_query"],
        model=response["model_type"],
        top_k=response["top_k"],
        elapsed_seconds=round(elapsed, 4),
        results=[
            SearchResultItem(
                rank=r["rank"],
                doc_id=r["doc_id"],
                score=round(float(r["score"]), 6),
            )
            for r in response["results"]
        ],
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.retrieval_api:app", host="0.0.0.0", port=8001, reload=True)
