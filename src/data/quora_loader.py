"""تحميل واستكشاف مجموعة بيانات BEIR Quora (dev) عبر ir_datasets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import ir_datasets

DATASET_ID = "beir/quora/dev"


@dataclass(frozen=True)
class DatasetStatistics:
    """إحصائيات مجموعة البيانات."""

    num_documents: int
    num_queries: int
    num_qrels: int


class QuoraDatasetLoader:
    """محمّل لمجموعة بيانات Quora من BEIR."""

    def __init__(self, dataset_id: str = DATASET_ID) -> None:
        self.dataset_id = dataset_id
        self._dataset = ir_datasets.load(dataset_id)

    @property
    def dataset(self) -> Any:
        """كائن مجموعة البيانات الداخلي من ir_datasets."""
        return self._dataset

    def iter_documents(self) -> Iterator[Any]:
        """تكرار على جميع الوثائق."""
        yield from self._dataset.docs_iter()

    def iter_queries(self) -> Iterator[Any]:
        """تكرار على جميع الاستعلامات."""
        yield from self._dataset.queries_iter()

    def iter_qrels(self) -> Iterator[Any]:
        """تكرار على جميع علاقات الصلة (Qrels)."""
        yield from self._dataset.qrels_iter()

    def get_statistics(self) -> DatasetStatistics:
        """إرجاع إحصائيات مجموعة البيانات دون تحميل كل السجلات في الذاكرة."""
        return DatasetStatistics(
            num_documents=self._dataset.docs_count(),
            num_queries=self._dataset.queries_count(),
            num_qrels=self._dataset.qrels_count(),
        )

    def get_first_document(self) -> Any:
        """إرجاع أول وثيقة في المجموعة."""
        return next(self.iter_documents())

    def get_first_query(self) -> Any:
        """إرجاع أول استعلام في المجموعة."""
        return next(self.iter_queries())

    def get_first_qrel(self) -> Any:
        """إرجاع أول علاقة صلة في المجموعة."""
        return next(self.iter_qrels())
