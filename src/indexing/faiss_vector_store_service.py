"""FAISS vector store built from the saved document embeddings."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np

from src.utils.performance import current_rss_mb, log_resource_usage

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDINGS_PATH = Path("data/indexes/embeddings")
DEFAULT_FAISS_INDEX_PATH = Path("data/indexes/faiss")
EMBEDDINGS_FILENAME = "document_embeddings.npz"
FAISS_INDEX_FILENAME = "document_embeddings.faiss"
FAISS_DOC_IDS_FILENAME = "document_ids.npy"


class SearchResult(TypedDict):
    """Search result compatible with the retrieval services."""

    doc_id: str
    score: float


@dataclass(frozen=True)
class FaissVectorStoreConfig:
    """Configuration for the FAISS vector store."""

    embeddings_path: Path = field(default_factory=lambda: DEFAULT_EMBEDDINGS_PATH)
    index_path: Path = field(default_factory=lambda: DEFAULT_FAISS_INDEX_PATH)

    @property
    def embeddings_file(self) -> Path:
        """Saved NPZ document embeddings produced by EmbeddingService."""
        return self.embeddings_path / EMBEDDINGS_FILENAME

    @property
    def faiss_index_file(self) -> Path:
        """Persisted FAISS index file."""
        return self.index_path / FAISS_INDEX_FILENAME

    @property
    def doc_ids_file(self) -> Path:
        """Persisted document IDs aligned with FAISS row positions."""
        return self.index_path / FAISS_DOC_IDS_FILENAME


class FaissVectorStoreService:
    """Build, persist, load, and search a FAISS cosine-similarity index."""

    def __init__(self, config: FaissVectorStoreConfig | None = None) -> None:
        self._config = config or FaissVectorStoreConfig()
        self._index: Any | None = None
        self._doc_ids: np.ndarray | None = None

    @property
    def config(self) -> FaissVectorStoreConfig:
        """Vector store configuration."""
        return self._config

    def build_index(self, force_rebuild: bool = False) -> Path:
        """Build a FAISS IndexFlatIP over L2-normalized document embeddings."""
        if self._index_files_exist() and not force_rebuild:
            logger.info("FAISS index already exists: %s", self._config.faiss_index_file)
            return self._config.faiss_index_file

        faiss = self._import_faiss()
        doc_ids, embeddings = self._load_embedding_matrix()
        normalized_embeddings = self._normalize_matrix(embeddings)

        index = faiss.IndexFlatIP(normalized_embeddings.shape[1])
        index.add(normalized_embeddings)

        self._config.index_path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self._config.faiss_index_file))
        np.save(self._config.doc_ids_file, doc_ids)

        self._index = index
        self._doc_ids = doc_ids
        logger.info(
            "Built FAISS index: vectors=%d dimension=%d path=%s",
            len(doc_ids),
            normalized_embeddings.shape[1],
            self._config.faiss_index_file,
        )
        return self._config.faiss_index_file

    def load_index(self) -> tuple[Any, np.ndarray]:
        """Load the persisted FAISS index, building it first if necessary."""
        if self._index is not None and self._doc_ids is not None:
            return self._index, self._doc_ids

        start_time = time.perf_counter()
        start_rss_mb = current_rss_mb()
        if not self._index_files_exist():
            self.build_index()

        faiss = self._import_faiss()
        self._index = faiss.read_index(str(self._config.faiss_index_file))
        self._doc_ids = np.load(self._config.doc_ids_file, allow_pickle=False).astype(str)

        logger.info(
            "Loaded FAISS index: vectors=%d path=%s",
            len(self._doc_ids),
            self._config.faiss_index_file,
        )
        log_resource_usage(logger, "FAISS vector store", start_time, start_rss_mb)
        return self._index, self._doc_ids

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> list[SearchResult]:
        """Search the FAISS index using cosine similarity."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        index, doc_ids = self.load_index()
        query_vector = self._normalize_query(query_embedding)
        results_count = min(top_k, len(doc_ids))
        scores, indices = index.search(query_vector, results_count)

        results: list[SearchResult] = []
        for score, index_position in zip(scores[0], indices[0]):
            if index_position < 0:
                continue
            results.append(
                {
                    "doc_id": str(doc_ids[int(index_position)]),
                    "score": float(score),
                }
            )
        return results

    def _index_files_exist(self) -> bool:
        return self._config.faiss_index_file.exists() and self._config.doc_ids_file.exists()

    def _load_embedding_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        embeddings_file = self._config.embeddings_file
        if not embeddings_file.exists():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")

        with np.load(embeddings_file, allow_pickle=False) as data:
            doc_ids = data["doc_ids"].astype(str)
            embeddings = data["embeddings"].astype(np.float32)

        if len(doc_ids) == 0:
            raise ValueError("Document embeddings are empty")
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings matrix, got shape={embeddings.shape}")

        return doc_ids, embeddings

    def _normalize_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        matrix = np.ascontiguousarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0, 1.0, norms)
        return np.ascontiguousarray(matrix / safe_norms, dtype=np.float32)

    def _normalize_query(self, query_embedding: np.ndarray) -> np.ndarray:
        query_vector = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            raise ValueError("Query embedding norm is zero")
        return np.ascontiguousarray(query_vector / query_norm, dtype=np.float32)

    def _import_faiss(self) -> Any:
        try:
            import faiss
        except ImportError as exc:
            raise ImportError(
                "faiss-cpu is required for the Vector Store bonus feature. "
                "Install it with: pip install faiss-cpu"
            ) from exc
        return faiss
