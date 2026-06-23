"""
API Gateway — FastAPI
======================
نقطة الدخول الموحّدة لجميع خدمات نظام الاسترجاع.
يوجّه الطلبات إلى الخدمات المناسبة عبر HTTP Proxy.

التشغيل:
    uvicorn api.gateway:app --host 0.0.0.0 --port 8000 --reload

الخدمات خلف الـ Gateway:
    Retrieval Service  → http://localhost:8001
    Evaluation Service → http://localhost:8002

Endpoints:
    GET  /health              تقرير حالة جميع الخدمات
    GET  /services            قائمة الخدمات المسجّلة
    POST /search              بحث (يُوجَّه إلى Retrieval)
    GET  /models              قائمة النماذج (يُوجَّه إلى Retrieval)
    GET  /results             نتائج تقييم (يُوجَّه إلى Evaluation)
    GET  /results/bonus       نتائج مع FAISS (يُوجَّه إلى Evaluation)
    POST /run                 تشغيل Benchmark (يُوجَّه إلى Evaluation)
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RETRIEVAL_URL = "http://localhost:8001"
EVALUATION_URL = "http://localhost:8002"

SERVICES: dict[str, dict[str, str]] = {
    "retrieval": {
        "url": RETRIEVAL_URL,
        "description": "خدمة الاسترجاع — TF-IDF, BM25, Embedding, Hybrid",
    },
    "evaluation": {
        "url": EVALUATION_URL,
        "description": "خدمة التقييم — MAP, nDCG, Precision, Recall",
    },
}

app = FastAPI(
    title="IR System — API Gateway",
    description=(
        "نقطة الدخول الموحّدة لنظام استرجاع المعلومات. "
        "يوجّه الطلبات إلى Retrieval Service و Evaluation Service."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _proxy(
    method: str,
    base_url: str,
    path: str,
    request: Request | None = None,
    params: dict | None = None,
) -> Any:
    """
    يُرسل الطلب إلى الخدمة المستهدفة ويُعيد الاستجابة.
    يرفع HTTPException عند فشل الاتصال أو خطأ الخدمة.
    """
    url = f"{base_url}{path}"
    body = await request.body() if request else b""
    headers = {"Content-Type": "application/json"} if body else {}

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.request(
                method=method,
                url=url,
                content=body,
                headers=headers,
                params=params,
            )
        if resp.status_code >= 500:
            raise HTTPException(
                status_code=502,
                detail=f"الخدمة المستهدفة أعادت خطأ {resp.status_code}: {resp.text[:200]}",
            )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"تعذّر الاتصال بـ {base_url} — تأكد أن الخدمة تعمل.",
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail=f"انتهت مهلة الاتصال بـ {base_url}.",
        )


class ServiceInfo(BaseModel):
    name: str
    url: str
    description: str
    status: str


class GatewayHealthResponse(BaseModel):
    gateway: str
    services: dict[str, str]


class ServicesResponse(BaseModel):
    services: list[ServiceInfo]


@app.get("/health", response_model=GatewayHealthResponse, tags=["Gateway"])
async def gateway_health() -> GatewayHealthResponse:
    """
    يفحص حالة الـ Gateway وجميع الخدمات المسجّلة.
    يُعيد OK أو UNAVAILABLE لكل خدمة.
    """
    service_statuses: dict[str, str] = {}

    async with httpx.AsyncClient(timeout=5.0) as client:
        for name, info in SERVICES.items():
            try:
                resp = await client.get(f"{info['url']}/health")
                service_statuses[name] = "ok" if resp.status_code == 200 else "degraded"
            except Exception:
                service_statuses[name] = "unavailable"

    return GatewayHealthResponse(
        gateway="ok",
        services=service_statuses,
    )


@app.get("/services", response_model=ServicesResponse, tags=["Gateway"])
async def list_services() -> ServicesResponse:
    """
    يعرض قائمة الخدمات المسجّلة بالـ Gateway مع حالة كل منها.
    """
    result: list[ServiceInfo] = []

    async with httpx.AsyncClient(timeout=5.0) as client:
        for name, info in SERVICES.items():
            try:
                resp = await client.get(f"{info['url']}/health")
                status = "ok" if resp.status_code == 200 else "degraded"
            except Exception:
                status = "unavailable"

            result.append(ServiceInfo(
                name=name,
                url=info["url"],
                description=info["description"],
                status=status,
            ))

    return ServicesResponse(services=result)


@app.post("/search", tags=["Retrieval"])
async def search(request: Request) -> Response:
    """
    تنفيذ استعلام بحث — يُوجَّه إلى Retrieval Service.

    Body: {"query": "...", "model": "bm25", "top_k": 10, ...}
    """
    logger.info("Gateway → Retrieval: POST /search")
    return await _proxy("POST", RETRIEVAL_URL, "/search", request=request)


@app.get("/models", tags=["Retrieval"])
async def get_models(request: Request) -> Response:
    """
    قائمة النماذج المتاحة — يُوجَّه إلى Retrieval Service.
    """
    logger.info("Gateway → Retrieval: GET /models")
    return await _proxy("GET", RETRIEVAL_URL, "/models")


@app.get("/results", tags=["Evaluation"])
async def get_results(request: Request) -> Response:
    """
    نتائج التقييم الأساسية — يُوجَّه إلى Evaluation Service.
    """
    logger.info("Gateway → Evaluation: GET /results")
    return await _proxy("GET", EVALUATION_URL, "/results")


@app.get("/results/bonus", tags=["Evaluation"])
async def get_bonus_results(request: Request) -> Response:
    """
    نتائج التقييم مع FAISS — يُوجَّه إلى Evaluation Service.
    """
    logger.info("Gateway → Evaluation: GET /results/bonus")
    return await _proxy("GET", EVALUATION_URL, "/results/bonus")


@app.post("/run", tags=["Evaluation"])
async def run_benchmark(request: Request) -> Response:
    """
    تشغيل Benchmark مصغّر — يُوجَّه إلى Evaluation Service.

    Body: {"query_limit": 100, "top_k": 10, "use_faiss": false}
    """
    logger.info("Gateway → Evaluation: POST /run")
    return await _proxy("POST", EVALUATION_URL, "/run", request=request)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.gateway:app", host="0.0.0.0", port=8000, reload=True)
