"""خدمة مستقلة لتحميل نموذج Embedding وترميز النصوص باستخدام Sentence Transformers."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping, Sequence, TypedDict

import numpy as np
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm

from src.indexing.faiss_vector_store_service import FaissVectorStoreService
from src.preprocessing import PreprocessingService
from src.utils.performance import current_rss_mb, log_resource_usage

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 128
DEFAULT_EMBEDDINGS_PATH = Path("data/indexes/embeddings")
DEFAULT_PROCESSED_DOCUMENTS_PATH = Path("data/processed/documents.jsonl")
DEFAULT_PROCESSED_QUERIES_PATH = Path("data/processed/queries.jsonl")
EMBEDDINGS_FILENAME = "document_embeddings.npz"
QUERY_EMBEDDINGS_FILENAME = "query_embeddings.npz"
DOCUMENT_CHECKPOINTS_DIR = "document_checkpoints"
DOCUMENT_CHECKPOINT_PREFIX = "document_embeddings_part_"
DEFAULT_CHECKPOINT_SIZE = 50_000

EmbeddingMapping = dict[str, np.ndarray]


class SearchResult(TypedDict):
    """نتيجة بحث دلالي قابلة للاستخدام لاحقاً في Hybrid Retrieval وEvaluation."""

    doc_id: str
    score: float


@dataclass(frozen=True)
class EmbeddingConfig:
    """إعدادات خدمة الـ Embeddings."""

    model_name: str = DEFAULT_MODEL_NAME
    batch_size: int = DEFAULT_BATCH_SIZE
    embeddings_path: Path = field(default_factory=lambda: DEFAULT_EMBEDDINGS_PATH)
    processed_documents_path: Path = field(
        default_factory=lambda: DEFAULT_PROCESSED_DOCUMENTS_PATH
    )
    processed_queries_path: Path = field(
        default_factory=lambda: DEFAULT_PROCESSED_QUERIES_PATH
    )
    device: str | None = None
    checkpoint_size: int = DEFAULT_CHECKPOINT_SIZE
    show_progress_bar: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.checkpoint_size <= 0:
            raise ValueError(
                f"checkpoint_size must be positive, got {self.checkpoint_size}"
            )


class EmbeddingService:
    """خدمة مستقلة لإدارة نموذج Embedding وترميز النصوص عند الطلب."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        self._config = config or EmbeddingConfig()
        self._model: SentenceTransformer | None = None
        self._document_embeddings: EmbeddingMapping | None = None
        self._query_embeddings: EmbeddingMapping | None = None
        self._document_ids: np.ndarray | None = None
        self._document_embedding_matrix: np.ndarray | None = None
        self._faiss_vector_store_service = FaissVectorStoreService()
        self._preprocessing_service = PreprocessingService()

    @property
    def config(self) -> EmbeddingConfig:
        """إعدادات الخدمة."""
        return self._config

    @property
    def model_name(self) -> str:
        """اسم نموذج Embedding المحمّل."""
        self._ensure_model_loaded()
        return self._config.model_name

    @property
    def embedding_dimension(self) -> int:
        """بُعد متجه الـ Embedding."""
        model = self._ensure_model_loaded()
        return model.get_embedding_dimension()

    def load_model(self) -> SentenceTransformer:
        """تحميل نموذج Sentence Transformers دون إنشاء Embeddings للوثائق."""
        if self._model is not None:
            logger.info("نموذج Embedding محمّل مسبقاً: %s", self._config.model_name)
            self._log_model_info()
            return self._model

        device = self._resolve_device()
        logger.info(
            "جاري تحميل نموذج Embedding: %s على الجهاز: %s",
            self._config.model_name,
            device,
        )
        self._model = SentenceTransformer(self._config.model_name, device=device)
        self._model.to(device)
        self._log_model_info()
        logger.info("تم تحميل النموذج بنجاح.")
        return self._model

    def encode_text(self, text: str) -> np.ndarray:
        """ترميز نص واحد إلى متجه Embedding."""
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")

        model = self._ensure_model_loaded()
        logger.debug("ترميز نص واحد (طول النص: %d حرف).", len(text))
        with torch.no_grad():
            embedding = model.encode(
                text,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(embedding, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """معالجة الاستعلام موحداً ثم ترميزه كـ Embedding."""
        processed_query = self._preprocessing_service.get_query_text(query)
        return self.encode_text(processed_query)

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        """ترميز مجموعة نصوص إلى مصفوفة Embeddings."""
        if not texts:
            raise ValueError("texts must contain at least one item")

        normalized_texts = list(texts)
        if any(not text or not str(text).strip() for text in normalized_texts):
            raise ValueError("all texts must be non-empty strings")

        model = self._ensure_model_loaded()
        logger.info(
            "ترميز دفعة من %d نص (batch_size=%d).",
            len(normalized_texts),
            self._config.batch_size,
        )
        with torch.no_grad():
            embeddings = model.encode(
                normalized_texts,
                batch_size=self._config.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return np.asarray(embeddings, dtype=np.float32)

    def build_document_embeddings(self) -> Path:
        """إنشاء Document Embeddings مع checkpoints قابلة للاستئناف."""
        start_time = time.perf_counter()
        final_output_path = self._document_embeddings_file()
        if final_output_path.exists():
            logger.info("ملف Document Embeddings النهائي موجود مسبقاً: %s", final_output_path)
            return final_output_path

        self._config.embeddings_path.mkdir(parents=True, exist_ok=True)
        checkpoint_dir = self._document_checkpoints_dir()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        completed_doc_ids = self._load_completed_checkpoint_doc_ids()
        total_documents = self._count_processed_documents()
        checkpoint_doc_ids: list[str] = []
        checkpoint_embeddings: list[np.ndarray] = []
        batch_ids: list[str] = []
        batch_texts: list[str] = []
        processed_since_checkpoint = 0

        logger.info(
            "بدء إنشاء Document Embeddings من: %s",
            self._config.processed_documents_path,
        )
        logger.info(
            "Resume enabled: سيتم تخطي %d وثيقة محفوظة في checkpoints.",
            len(completed_doc_ids),
        )

        progress_bar = tqdm(
            total=total_documents,
            initial=len(completed_doc_ids),
            unit="doc",
            desc="Building document embeddings",
            disable=not self._config.show_progress_bar,
        )

        try:
            for doc_id, processed_text in self._iter_processed_documents():
                if doc_id in completed_doc_ids:
                    continue

                batch_ids.append(doc_id)
                batch_texts.append(processed_text)

                if len(batch_texts) >= self._config.batch_size:
                    embeddings = self.encode_batch(batch_texts)
                    checkpoint_doc_ids.extend(batch_ids)
                    checkpoint_embeddings.extend(embeddings)
                    processed_since_checkpoint += len(batch_ids)
                    progress_bar.update(len(batch_ids))
                    batch_ids = []
                    batch_texts = []

                    if processed_since_checkpoint >= self._config.checkpoint_size:
                        self._save_document_checkpoint(
                            checkpoint_doc_ids,
                            checkpoint_embeddings,
                        )
                        completed_doc_ids.update(checkpoint_doc_ids)
                        checkpoint_doc_ids = []
                        checkpoint_embeddings = []
                        processed_since_checkpoint = 0

            if batch_texts:
                embeddings = self.encode_batch(batch_texts)
                checkpoint_doc_ids.extend(batch_ids)
                checkpoint_embeddings.extend(embeddings)
                processed_since_checkpoint += len(batch_ids)
                progress_bar.update(len(batch_ids))

            if checkpoint_doc_ids:
                self._save_document_checkpoint(checkpoint_doc_ids, checkpoint_embeddings)
        finally:
            progress_bar.close()

        output_path = self._merge_document_checkpoints()

        elapsed_seconds = time.perf_counter() - start_time

        logger.info("عدد الوثائق: %d", total_documents)
        logger.info("Embedding dimension: %d", self._read_embedding_dimension(output_path))
        logger.info("زمن إنشاء embeddings: %.2f ثانية", elapsed_seconds)

        print(f"Documents count      : {total_documents}")
        print(f"Embedding dimension  : {self._read_embedding_dimension(output_path)}")
        print(f"Embedding build time : {elapsed_seconds:.2f} seconds")
        print(f"Embeddings path      : {output_path}")

        return output_path

    def save_embeddings(
        self,
        embeddings: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """حفظ Mapping من doc_id إلى embedding داخل مجلد الـ embeddings."""
        embeddings_to_save = embeddings or self._document_embeddings
        if not embeddings_to_save:
            raise ValueError("No document embeddings available to save")

        self._config.embeddings_path.mkdir(parents=True, exist_ok=True)
        output_path = self._document_embeddings_file()

        doc_ids = np.asarray(list(embeddings_to_save.keys()), dtype=str)
        embedding_matrix = np.asarray(
            list(embeddings_to_save.values()),
            dtype=np.float32,
        )
        embedding_dimension = int(embedding_matrix.shape[1])

        np.savez_compressed(
            output_path,
            doc_ids=doc_ids,
            embeddings=embedding_matrix,
            model_name=self._config.model_name,
            embedding_dimension=embedding_dimension,
        )

        logger.info("تم حفظ Document Embeddings في: %s", output_path)
        return output_path

    def load_embeddings(self) -> EmbeddingMapping:
        """تحميل Mapping المحفوظ من doc_id إلى embedding."""
        start_time = time.perf_counter()
        start_rss_mb = current_rss_mb()
        embeddings_file = self._document_embeddings_file()
        if not embeddings_file.exists():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")

        with np.load(embeddings_file, allow_pickle=False) as data:
            doc_ids = data["doc_ids"].astype(str)
            embedding_matrix = data["embeddings"].astype(np.float32)

        document_embeddings = {
            str(doc_id): embedding_matrix[index]
            for index, doc_id in enumerate(doc_ids)
        }
        self._set_document_embeddings(document_embeddings)

        logger.info("تم تحميل Document Embeddings من: %s", embeddings_file)
        logger.info("عدد الوثائق: %d", len(document_embeddings))
        logger.info("Embedding dimension: %d", embedding_matrix.shape[1])
        log_resource_usage(logger, "document embeddings mapping", start_time, start_rss_mb)
        return document_embeddings

    def load_embedding_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        """تحميل doc_ids ومصفوفة embeddings فقط دون بناء dict كبير في الذاكرة."""
        start_time = time.perf_counter()
        start_rss_mb = current_rss_mb()
        embeddings_file = self._document_embeddings_file()
        if not embeddings_file.exists():
            raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")

        with np.load(embeddings_file, allow_pickle=False) as data:
            self._document_ids = data["doc_ids"].astype(str)
            self._document_embedding_matrix = data["embeddings"].astype(np.float32)

        logger.info("تم تحميل Document Embedding matrix من: %s", embeddings_file)
        logger.info("عدد الوثائق: %d", len(self._document_ids))
        logger.info("Embedding dimension: %d", self._document_embedding_matrix.shape[1])
        log_resource_usage(logger, "document embedding matrix", start_time, start_rss_mb)
        return self._document_ids, self._document_embedding_matrix

    def search(
        self,
        query: str,
        top_k: int = 10,
        use_faiss: bool = False,
    ) -> list[SearchResult]:
        """البحث الدلالي باستخدام Cosine Similarity مع Document Embeddings الحالية."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        if use_faiss:
            return self.search_with_faiss(query, top_k)

        document_ids, document_matrix = self._ensure_document_embedding_matrix()
        query_embedding = self.encode_query(query)
        scores = self._compute_cosine_similarity(query_embedding, document_matrix)

        results_count = min(top_k, len(document_ids))
        top_indices = np.argpartition(scores, -results_count)[-results_count:]
        ranked_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        return [
            {
                "doc_id": str(document_ids[index]),
                "score": float(scores[index]),
            }
            for index in ranked_indices
        ]

    def build_faiss_index(self, force_rebuild: bool = False) -> Path:
        """بناء FAISS vector store من ملف Document Embeddings المحفوظ."""
        return self._faiss_vector_store_service.build_index(force_rebuild=force_rebuild)

    def search_with_faiss(self, query: str, top_k: int = 10) -> list[SearchResult]:
        """البحث الدلالي عبر FAISS Vector Store عند تفعيل الميزة الإضافية."""
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        query_embedding = self.encode_query(query)
        return self._faiss_vector_store_service.search(query_embedding, top_k)

    def build_query_embeddings(self) -> EmbeddingMapping:
        """إنشاء Embeddings لجميع الاستعلامات المعالجة فقط."""
        query_embeddings: EmbeddingMapping = {}
        batch_ids: list[str] = []
        batch_texts: list[str] = []

        logger.info(
            "بدء إنشاء Query Embeddings من: %s",
            self._config.processed_queries_path,
        )

        for query_id, processed_text in self._iter_processed_queries():
            batch_ids.append(query_id)
            batch_texts.append(processed_text)

            if len(batch_texts) >= self._config.batch_size:
                self._add_batch_embeddings(query_embeddings, batch_ids, batch_texts)
                batch_ids = []
                batch_texts = []

        if batch_texts:
            self._add_batch_embeddings(query_embeddings, batch_ids, batch_texts)

        self._query_embeddings = query_embeddings

        logger.info("عدد Queries: %d", len(query_embeddings))
        logger.info("Embedding dimension: %d", self.embedding_dimension)

        print(f"Queries count        : {len(query_embeddings)}")
        print(f"Embedding dimension  : {self.embedding_dimension}")

        return query_embeddings

    def save_query_embeddings(
        self,
        embeddings: Mapping[str, np.ndarray] | None = None,
    ) -> Path:
        """حفظ Mapping من query_id إلى embedding لاستخدامه لاحقاً في Evaluation."""
        embeddings_to_save = embeddings or self._query_embeddings
        if not embeddings_to_save:
            raise ValueError("No query embeddings available to save")

        self._config.embeddings_path.mkdir(parents=True, exist_ok=True)
        output_path = self._config.embeddings_path / QUERY_EMBEDDINGS_FILENAME

        query_ids = np.asarray(list(embeddings_to_save.keys()), dtype=str)
        embedding_matrix = np.asarray(
            list(embeddings_to_save.values()),
            dtype=np.float32,
        )
        embedding_dimension = int(embedding_matrix.shape[1])

        np.savez_compressed(
            output_path,
            query_ids=query_ids,
            embeddings=embedding_matrix,
            model_name=self._config.model_name,
            embedding_dimension=embedding_dimension,
        )

        logger.info("تم حفظ Query Embeddings في: %s", output_path)
        return output_path

    def load_query_embeddings(self) -> EmbeddingMapping:
        """تحميل Mapping المحفوظ من query_id إلى embedding."""
        embeddings_file = self._config.embeddings_path / QUERY_EMBEDDINGS_FILENAME
        if not embeddings_file.exists():
            raise FileNotFoundError(f"Query embeddings file not found: {embeddings_file}")

        with np.load(embeddings_file, allow_pickle=False) as data:
            query_ids = data["query_ids"].astype(str)
            embedding_matrix = data["embeddings"].astype(np.float32)

        self._query_embeddings = {
            query_id: embedding_matrix[index]
            for index, query_id in enumerate(query_ids)
        }

        logger.info("تم تحميل Query Embeddings من: %s", embeddings_file)
        logger.info("عدد Queries: %d", len(self._query_embeddings))
        logger.info("Embedding dimension: %d", embedding_matrix.shape[1])
        return self._query_embeddings

    def _ensure_model_loaded(self) -> SentenceTransformer:
        if self._model is None:
            return self.load_model()
        return self._model

    def _resolve_device(self) -> str:
        if self._config.device:
            return self._config.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _log_model_info(self) -> None:
        model = self._model
        if model is None:
            return

        dimension = model.get_embedding_dimension()
        logger.info("اسم النموذج: %s", self._config.model_name)
        logger.info("Embedding dimension: %d", dimension)
        logger.info("Embedding device: %s", self._resolve_device())

    def _set_document_embeddings(self, embeddings: EmbeddingMapping) -> None:
        self._document_embeddings = embeddings
        self._document_ids = np.asarray(list(embeddings.keys()), dtype=str)
        self._document_embedding_matrix = np.asarray(
            list(embeddings.values()),
            dtype=np.float32,
        )

    def _ensure_document_embedding_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        if self._document_ids is None or self._document_embedding_matrix is None:
            self.load_embedding_matrix()

        if self._document_ids is None or self._document_embedding_matrix is None:
            raise ValueError("Document embeddings are not available")
        if len(self._document_ids) == 0:
            raise ValueError("Document embeddings are empty")

        return self._document_ids, self._document_embedding_matrix

    def _compute_cosine_similarity(
        self,
        query_embedding: np.ndarray,
        document_matrix: np.ndarray,
    ) -> np.ndarray:
        query_vector = np.asarray(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            raise ValueError("Query embedding norm is zero")

        document_norms = np.linalg.norm(document_matrix, axis=1)
        safe_document_norms = np.where(document_norms == 0, 1.0, document_norms)
        similarities = document_matrix @ query_vector / (safe_document_norms * query_norm)
        return np.asarray(similarities, dtype=np.float32)

    def _iter_processed_documents(self) -> Iterator[tuple[str, str]]:
        documents_path = self._config.processed_documents_path
        if not documents_path.exists():
            raise FileNotFoundError(f"Processed documents file not found: {documents_path}")

        with documents_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                document = json.loads(line)
                doc_id = str(document["id"])
                processed_text = str(document["processed_text"]).strip()
                if not processed_text:
                    logger.warning("تخطي وثيقة فارغة بعد المعالجة: %s", doc_id)
                    continue

                yield doc_id, processed_text

    def _iter_processed_queries(self) -> Iterator[tuple[str, str]]:
        queries_path = self._config.processed_queries_path
        if not queries_path.exists():
            raise FileNotFoundError(f"Processed queries file not found: {queries_path}")

        with queries_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                query = json.loads(line)
                query_id = str(query["id"])
                processed_text = str(query["processed_text"]).strip()
                if not processed_text:
                    logger.warning("تخطي Query فارغ بعد المعالجة: %s", query_id)
                    continue

                yield query_id, processed_text

    def _add_batch_embeddings(
        self,
        document_embeddings: EmbeddingMapping,
        batch_ids: Sequence[str],
        batch_texts: Sequence[str],
    ) -> None:
        embeddings = self.encode_batch(batch_texts)
        for doc_id, embedding in zip(batch_ids, embeddings):
            document_embeddings[doc_id] = embedding

    def _document_embeddings_file(self) -> Path:
        return self._config.embeddings_path / EMBEDDINGS_FILENAME

    def _document_checkpoints_dir(self) -> Path:
        return self._config.embeddings_path / DOCUMENT_CHECKPOINTS_DIR

    def _document_checkpoint_files(self) -> list[Path]:
        checkpoint_dir = self._document_checkpoints_dir()
        if not checkpoint_dir.exists():
            return []

        return sorted(checkpoint_dir.glob(f"{DOCUMENT_CHECKPOINT_PREFIX}*.npz"))

    def _load_completed_checkpoint_doc_ids(self) -> set[str]:
        completed_doc_ids: set[str] = set()
        for checkpoint_file in self._document_checkpoint_files():
            with np.load(checkpoint_file, allow_pickle=False) as data:
                completed_doc_ids.update(data["doc_ids"].astype(str).tolist())
        return completed_doc_ids

    def _save_document_checkpoint(
        self,
        doc_ids: Sequence[str],
        embeddings: Sequence[np.ndarray],
    ) -> Path:
        if not doc_ids:
            raise ValueError("doc_ids must contain at least one item")

        self._document_checkpoints_dir().mkdir(parents=True, exist_ok=True)
        checkpoint_index = len(self._document_checkpoint_files()) + 1
        checkpoint_file = (
            self._document_checkpoints_dir()
            / f"{DOCUMENT_CHECKPOINT_PREFIX}{checkpoint_index:06d}.npz"
        )
        embedding_matrix = np.asarray(embeddings, dtype=np.float32)
        np.savez_compressed(
            checkpoint_file,
            doc_ids=np.asarray(doc_ids, dtype=str),
            embeddings=embedding_matrix,
            model_name=self._config.model_name,
            embedding_dimension=int(embedding_matrix.shape[1]),
        )
        logger.info(
            "تم حفظ checkpoint: %s (%d وثيقة)",
            checkpoint_file,
            len(doc_ids),
        )
        return checkpoint_file

    def _merge_document_checkpoints(self) -> Path:
        checkpoint_files = self._document_checkpoint_files()
        if not checkpoint_files:
            raise ValueError("No document embedding checkpoints available to merge")

        output_path = self._document_embeddings_file()
        doc_id_chunks: list[np.ndarray] = []
        embedding_chunks: list[np.ndarray] = []

        for checkpoint_file in tqdm(
            checkpoint_files,
            desc="Merging embedding checkpoints",
            unit="file",
            disable=not self._config.show_progress_bar,
        ):
            with np.load(checkpoint_file, allow_pickle=False) as data:
                doc_id_chunks.append(data["doc_ids"].astype(str))
                embedding_chunks.append(data["embeddings"].astype(np.float32))

        doc_ids = np.concatenate(doc_id_chunks)
        embedding_matrix = np.vstack(embedding_chunks).astype(np.float32)
        np.savez_compressed(
            output_path,
            doc_ids=doc_ids,
            embeddings=embedding_matrix,
            model_name=self._config.model_name,
            embedding_dimension=int(embedding_matrix.shape[1]),
        )
        logger.info("تم دمج checkpoints وحفظ الملف النهائي في: %s", output_path)
        return output_path

    def _count_processed_documents(self) -> int:
        count = 0
        for _doc_id, _processed_text in self._iter_processed_documents():
            count += 1
        return count

    def _read_embedding_dimension(self, embeddings_file: Path) -> int:
        with np.load(embeddings_file, allow_pickle=False) as data:
            return int(data["embedding_dimension"])


def main() -> None:
    """تنفيذ مثال بحث دلالي Top 10 دون Hybrid Retrieval أو Evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service = EmbeddingService()
    output_path = service.build_document_embeddings()
    print(f"Model name          : {service.model_name}")
    print(f"Embeddings path     : {output_path}")


if __name__ == "__main__":
    main()
