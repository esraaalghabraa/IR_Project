"""خدمة بناء فهرس معكوس يدوي من الوثائق المعالجة."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, TypedDict

from src.preprocessing import PreprocessingService

logger = logging.getLogger(__name__)

DEFAULT_PROCESSED_DOCUMENTS_PATH = Path("data/processed/documents.jsonl")
DEFAULT_INVERTED_INDEX_PATH = Path("data/indexes/inverted_index")
DEFAULT_INDEX_FILENAME = "inverted_index.json"


class Posting(TypedDict):
    """عنصر posting داخل الفهرس المعكوس."""

    doc_id: str
    term_frequency: int


InvertedIndex = dict[str, list[Posting]]


@dataclass(frozen=True)
class InvertedIndexConfig:
    """إعدادات بناء الفهرس المعكوس."""

    processed_documents_path: Path = field(
        default_factory=lambda: DEFAULT_PROCESSED_DOCUMENTS_PATH
    )
    index_path: Path = field(default_factory=lambda: DEFAULT_INVERTED_INDEX_PATH)
    token_field: str = "tokens"
    text_field: str = "processed_text"
    use_stemmed_tokens: bool = False
    min_document_frequency: int = 1
    max_document_frequency_ratio: float = 1.0

    def __post_init__(self) -> None:
        if self.min_document_frequency <= 0:
            raise ValueError("min_document_frequency must be positive")
        if not 0 < self.max_document_frequency_ratio <= 1:
            raise ValueError("max_document_frequency_ratio must be in (0, 1]")


class InvertedIndexService:
    """بناء وحفظ وتحميل فهرس معكوس مناسب لـ TF-IDF وBM25."""

    def __init__(self, config: InvertedIndexConfig | None = None) -> None:
        self._config = config or InvertedIndexConfig()
        self._preprocessing_service = PreprocessingService()
        self._index: InvertedIndex | None = None
        self._num_documents = 0
        self._document_lengths: dict[str, int] = {}
        self._average_document_length = 0.0

    @property
    def config(self) -> InvertedIndexConfig:
        """إعدادات الخدمة."""
        return self._config

    def build_index(self) -> InvertedIndex:
        """بناء الفهرس المعكوس يدوياً من ملف الوثائق المعالجة."""
        documents_path = self._config.processed_documents_path
        if not documents_path.exists():
            raise FileNotFoundError(f"Processed documents file not found: {documents_path}")

        raw_index: dict[str, list[Posting]] = defaultdict(list)
        document_count = 0
        total_document_length = 0
        document_lengths: dict[str, int] = {}

        with documents_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                document = json.loads(line)
                doc_id = str(document["id"])
                tokens = self._extract_tokens(document)
                if not tokens:
                    continue

                document_count += 1
                document_lengths[doc_id] = len(tokens)
                total_document_length += len(tokens)
                for term, term_frequency in Counter(tokens).items():
                    raw_index[term].append(
                        {
                            "doc_id": doc_id,
                            "term_frequency": int(term_frequency),
                        }
                    )

        self._num_documents = document_count
        self._document_lengths = document_lengths
        self._average_document_length = (
            total_document_length / document_count
            if document_count
            else 0.0
        )
        self._index = self._filter_index(raw_index, document_count)
        logger.info(
            "تم بناء inverted index: terms=%d documents=%d",
            len(self._index),
            self._num_documents,
        )
        return self._index

    def save_index(self, index: InvertedIndex | None = None) -> Path:
        """حفظ الفهرس المعكوس كملف JSON."""
        index_to_save = index or self._index
        if not index_to_save:
            raise ValueError("No inverted index available to save")

        self._config.index_path.mkdir(parents=True, exist_ok=True)
        output_path = self._config.index_path / DEFAULT_INDEX_FILENAME
        payload = {
            "metadata": {
                "num_documents": self._num_documents,
                "num_terms": len(index_to_save),
                "token_field": self._config.token_field,
                "text_field": self._config.text_field,
                "use_stemmed_tokens": self._config.use_stemmed_tokens,
                "document_lengths": self._document_lengths,
                "average_document_length": self._average_document_length,
                "min_document_frequency": self._config.min_document_frequency,
                "max_document_frequency_ratio": self._config.max_document_frequency_ratio,
            },
            "index": index_to_save,
        }
        output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        logger.info("تم حفظ inverted index في: %s", output_path)
        return output_path

    def load_index(self) -> InvertedIndex:
        """تحميل الفهرس المعكوس من القرص."""
        index_file = self._config.index_path / DEFAULT_INDEX_FILENAME
        if not index_file.exists():
            raise FileNotFoundError(f"Inverted index file not found: {index_file}")

        payload = json.loads(index_file.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        self._num_documents = int(metadata["num_documents"])
        self._document_lengths = {
            str(doc_id): int(length)
            for doc_id, length in metadata.get("document_lengths", {}).items()
        }
        self._average_document_length = float(
            metadata.get("average_document_length", 0.0)
        )
        self._index = payload["index"]
        return self._index

    def get_metadata(self) -> dict[str, object]:
        """إرجاع metadata الفهرس المحمّل من القرص."""
        if self._index is None:
            self.load_index()

        return {
            "num_documents": self._num_documents,
            "num_terms": len(self._index or {}),
            "document_lengths": self._document_lengths,
            "average_document_length": self._average_document_length,
        }

    def get_postings(self, term: str) -> list[Posting]:
        """إرجاع postings لمصطلح واحد."""
        index = self._index or self.load_index()
        return index.get(term, [])

    def iter_terms(self) -> Iterator[str]:
        """تكرار على مصطلحات الفهرس."""
        index = self._index or self.load_index()
        yield from index.keys()

    def _extract_tokens(self, document: dict[str, object]) -> list[str]:
        return self._preprocessing_service.get_document_terms(
            document,
            token_field=self._config.token_field,
            text_field=self._config.text_field,
            use_stemmed=self._config.use_stemmed_tokens,
        )

    def _filter_index(
        self,
        index: dict[str, list[Posting]],
        document_count: int,
    ) -> InvertedIndex:
        max_document_frequency = max(
            1,
            int(document_count * self._config.max_document_frequency_ratio),
        )

        return {
            term: postings
            for term, postings in index.items()
            if self._config.min_document_frequency <= len(postings) <= max_document_frequency
        }


def main() -> None:
    """مثال بناء وحفظ الفهرس المعكوس."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    service = InvertedIndexService()
    index = service.build_index()
    output_path = service.save_index(index)
    print(f"Terms count : {len(index)}")
    print(f"Index path  : {output_path}")


if __name__ == "__main__":
    main()
