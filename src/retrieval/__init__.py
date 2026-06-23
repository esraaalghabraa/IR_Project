from typing import Any

__all__ = [
    "BM25Config",
    "BM25RetrievalService",
    "BM25SearchParameters",
    "FusedSearchResult",
    "FusionConfig",
    "FusionMethod",
    "FusionService",
    "HybridParallelConfig",
    "HybridParallelResults",
    "HybridParallelRetrievalService",
    "HybridSearchResults",
    "HybridSerialConfig",
    "HybridSerialResults",
    "HybridSerialRetrievalService",
    "HybridSerialSearchResult",
    "ModelResults",
    "ModelType",
    "RankedSearchResult",
    "RetrievalResponse",
    "RetrievalService",
    "TFIDFConfig",
    "TFIDFRetrievalService",
]

_EXPORT_MODULES = {
    "BM25Config": ".hybrid_parallel_service",
    "BM25RetrievalService": ".hybrid_parallel_service",
    "BM25SearchParameters": ".hybrid_parallel_service",
    "FusedSearchResult": ".fusion_service",
    "FusionConfig": ".fusion_service",
    "FusionMethod": ".fusion_service",
    "FusionService": ".fusion_service",
    "HybridParallelConfig": ".hybrid_parallel_service",
    "HybridParallelResults": ".hybrid_parallel_service",
    "HybridParallelRetrievalService": ".hybrid_parallel_service",
    "HybridSearchResults": ".fusion_service",
    "HybridSerialConfig": ".hybrid_serial_service",
    "HybridSerialResults": ".hybrid_serial_service",
    "HybridSerialRetrievalService": ".hybrid_serial_service",
    "HybridSerialSearchResult": ".hybrid_serial_service",
    "ModelResults": ".hybrid_parallel_service",
    "ModelType": ".retrieval_service",
    "RankedSearchResult": ".retrieval_service",
    "RetrievalResponse": ".retrieval_service",
    "RetrievalService": ".retrieval_service",
    "TFIDFConfig": ".retrieval_service",
    "TFIDFRetrievalService": ".retrieval_service",
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from importlib import import_module

    module = import_module(_EXPORT_MODULES[name], package=__name__)
    return getattr(module, name)
