"""Pipeline للفهرسة offline وحفظ الفهارس النهائية على القرص."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from tqdm import tqdm

from src.indexing.embedding_service import EmbeddingService
from src.indexing.faiss_vector_store_service import FaissVectorStoreService
from src.indexing.inverted_index_service import InvertedIndexService

logger = logging.getLogger(__name__)


class IndexingPipelineResult(TypedDict):
    """مخرجات خطوة الفهرسة offline."""

    inverted_index_path: str | None
    document_embeddings_path: str | None
    query_embeddings_path: str | None
    faiss_index_path: str | None


@dataclass(frozen=True)
class IndexingPipelineConfig:
    """إعدادات تشغيل pipeline الفهرسة."""

    build_inverted_index: bool = True
    build_document_embeddings: bool = False
    build_query_embeddings: bool = False
    build_faiss_index: bool = False
    show_progress_bar: bool = True


class IndexingPipelineService:
    """تنسيق خطوات الفهرسة offline دون استخدامها داخل search."""

    def __init__(
        self,
        config: IndexingPipelineConfig | None = None,
        inverted_index_service: InvertedIndexService | None = None,
        embedding_service: EmbeddingService | None = None,
        faiss_vector_store_service: FaissVectorStoreService | None = None,
    ) -> None:
        self._config = config or IndexingPipelineConfig()
        self._inverted_index_service = inverted_index_service or InvertedIndexService()
        self._embedding_service = embedding_service or EmbeddingService()
        self._faiss_vector_store_service = (
            faiss_vector_store_service or FaissVectorStoreService()
        )

    def run(self) -> IndexingPipelineResult:
        """تنفيذ خطوات الفهرسة المحددة وحفظ النتائج على القرص."""
        inverted_index_path: Path | None = None
        document_embeddings_path: Path | None = None
        query_embeddings_path: Path | None = None
        faiss_index_path: Path | None = None

        steps = self._enabled_steps()
        progress_bar = tqdm(
            steps,
            desc="Indexing pipeline",
            unit="step",
            disable=not self._config.show_progress_bar,
        )

        for step in progress_bar:
            progress_bar.set_postfix_str(step)
            if step == "inverted_index":
                inverted_index_path = self.build_inverted_index()
            elif step == "document_embeddings":
                document_embeddings_path = self.build_document_embeddings()
            elif step == "query_embeddings":
                query_embeddings_path = self.build_query_embeddings()
            elif step == "faiss_index":
                faiss_index_path = self.build_faiss_index()

        return {
            "inverted_index_path": str(inverted_index_path) if inverted_index_path else None,
            "document_embeddings_path": (
                str(document_embeddings_path) if document_embeddings_path else None
            ),
            "query_embeddings_path": str(query_embeddings_path) if query_embeddings_path else None,
            "faiss_index_path": str(faiss_index_path) if faiss_index_path else None,
        }

    def build_inverted_index(self) -> Path:
        """بناء وحفظ الفهرس المعكوس اليدوي."""
        index = self._inverted_index_service.build_index()
        return self._inverted_index_service.save_index(index)

    def build_document_embeddings(self) -> Path:
        """بناء وحفظ Document Embeddings."""
        return self._embedding_service.build_document_embeddings()

    def build_query_embeddings(self) -> Path:
        """بناء وحفظ Query Embeddings لاستخدامها لاحقاً في Evaluation."""
        embeddings = self._embedding_service.build_query_embeddings()
        return self._embedding_service.save_query_embeddings(embeddings)

    def build_faiss_index(self) -> Path:
        """بناء وحفظ FAISS Vector Store من Document Embeddings الجاهزة."""
        return self._faiss_vector_store_service.build_index()

    def _enabled_steps(self) -> list[str]:
        steps: list[str] = []
        if self._config.build_inverted_index:
            steps.append("inverted_index")
        if self._config.build_document_embeddings:
            steps.append("document_embeddings")
        if self._config.build_query_embeddings:
            steps.append("query_embeddings")
        if self._config.build_faiss_index:
            steps.append("faiss_index")
        return steps


def main() -> None:
    """تشغيل فهرسة offline للفهرس المعكوس فقط افتراضياً."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    service = IndexingPipelineService()
    result = service.run()
    print(result)


if __name__ == "__main__":
    main()
