from typing import Any

__all__ = [
    "EmbeddingConfig",
    "EmbeddingService",
    "FaissVectorStoreConfig",
    "FaissVectorStoreService",
    "InvertedIndex",
    "InvertedIndexConfig",
    "InvertedIndexService",
    "IndexingPipelineConfig",
    "IndexingPipelineResult",
    "IndexingPipelineService",
    "Posting",
    "SearchResult",
]


def __getattr__(name: str) -> Any:
    if name in {"EmbeddingConfig", "EmbeddingService", "SearchResult"}:
        from .embedding_service import EmbeddingConfig, EmbeddingService, SearchResult

        exports = {
            "EmbeddingConfig": EmbeddingConfig,
            "EmbeddingService": EmbeddingService,
            "SearchResult": SearchResult,
        }
        return exports[name]
    if name in {"FaissVectorStoreConfig", "FaissVectorStoreService"}:
        from .faiss_vector_store_service import (
            FaissVectorStoreConfig,
            FaissVectorStoreService,
        )

        exports = {
            "FaissVectorStoreConfig": FaissVectorStoreConfig,
            "FaissVectorStoreService": FaissVectorStoreService,
        }
        return exports[name]
    if name in {"InvertedIndex", "InvertedIndexConfig", "InvertedIndexService", "Posting"}:
        from .inverted_index_service import (
            InvertedIndex,
            InvertedIndexConfig,
            InvertedIndexService,
            Posting,
        )

        exports = {
            "InvertedIndex": InvertedIndex,
            "InvertedIndexConfig": InvertedIndexConfig,
            "InvertedIndexService": InvertedIndexService,
            "Posting": Posting,
        }
        return exports[name]
    if name in {
        "IndexingPipelineConfig",
        "IndexingPipelineResult",
        "IndexingPipelineService",
    }:
        from .indexing_pipeline_service import (
            IndexingPipelineConfig,
            IndexingPipelineResult,
            IndexingPipelineService,
        )

        exports = {
            "IndexingPipelineConfig": IndexingPipelineConfig,
            "IndexingPipelineResult": IndexingPipelineResult,
            "IndexingPipelineService": IndexingPipelineService,
        }
        return exports[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
