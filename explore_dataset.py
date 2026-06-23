"""استكشاف مجموعة بيانات BEIR Quora (dev) — تحميل وعرض أمثلة وإحصائيات فقط."""

import sys

from src.data import QuoraDatasetLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_separator(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(title)
    print("=" * 60)


def format_document(doc) -> str:
    return (
        f"  doc_id : {doc.doc_id}\n"
        f"  text   : {doc.text}"
    )


def format_query(query) -> str:
    return (
        f"  query_id : {query.query_id}\n"
        f"  text     : {query.text}"
    )


def format_qrel(qrel) -> str:
    return (
        f"  query_id  : {qrel.query_id}\n"
        f"  doc_id    : {qrel.doc_id}\n"
        f"  relevance : {qrel.relevance}\n"
        f"  iteration : {qrel.iteration}"
    )


def explain_dataset_structure() -> None:
    print_separator("شرح بنية Dataset وكيفية الوصول إلى البيانات")
    print(
        """
مجموعة البيانات: beir/quora/dev
المصدر: BEIR Benchmark — Quora Duplicate Questions (مجموعة dev)

البنية العامة:
+-------------------------------------------------------------+
|  Documents  |  كل وثيقة = سؤال واحد من منصة Quora          |
|  Queries    |  استعلامات التقييم (أسئلة للبحث عن مكررات)   |
|  Qrels      |  علاقات الصلة بين الاستعلام والوثائق ذات الصلة|
+-------------------------------------------------------------+

1) Documents (الوثائق):
   - النوع: GenericDoc
   - الحقول:
       • doc_id  : معرّف فريد للوثيقة (نص)
       • text    : نص السؤال (الوثيقة بأكملها)

   - الوصول:
       dataset = ir_datasets.load("beir/quora/dev")
       for doc in dataset.docs_iter():
           print(doc.doc_id, doc.text)

       # أو عبر المحمّل:
       loader = QuoraDatasetLoader()
       for doc in loader.iter_documents():
           ...

2) Queries (الاستعلامات):
   - النوع: GenericQuery
   - الحقول:
       • query_id : معرّف فريد للاستعلام
       • text     : نص الاستعلام

   - الوصول:
       for query in dataset.queries_iter():
           print(query.query_id, query.text)

3) Qrels (علاقات الصلة):
   - النوع: TrecQrel
   - الحقول:
       • query_id  : معرّف الاستعلام
       • doc_id    : معرّف الوثيقة ذات الصلة
       • relevance : درجة الصلة (1 = ذات صلة)
       • iteration : رقم التكرار (عادة "0")

   - الوصول:
       for qrel in dataset.qrels_iter():
           print(qrel.query_id, qrel.doc_id, qrel.relevance)

4) الإحصائيات السريعة (بدون تحميل كامل في الذاكرة):
       dataset.docs_count()    → عدد الوثائق
       dataset.queries_count() → عدد الاستعلامات
       dataset.qrels_count()   → عدد علاقات الصلة

ملاحظة: في Quora، كل من الوثائق والاستعلامات هي أسئلة نصية.
        Qrel يربط استعلاماً بأسئلة أخرى تُعتبر مكرّرة أو ذات صلة.
"""
    )


def main() -> None:
    print_separator("تحميل Dataset: beir/quora/dev")
    loader = QuoraDatasetLoader()
    print(f"تم تحميل المجموعة بنجاح: {loader.dataset_id}")

    print_separator("إحصائيات Dataset")
    stats = loader.get_statistics()
    print(f"  عدد الوثائق (Documents) : {stats.num_documents:,}")
    print(f"  عدد الاستعلامات (Queries): {stats.num_queries:,}")
    print(f"  عدد Qrels               : {stats.num_qrels:,}")

    print_separator("مثال — Document واحد")
    doc = loader.get_first_document()
    print(format_document(doc))

    print_separator("مثال — Query واحدة")
    query = loader.get_first_query()
    print(format_query(query))

    print_separator("مثال — Qrel واحدة")
    qrel = loader.get_first_qrel()
    print(format_qrel(qrel))

    explain_dataset_structure()


if __name__ == "__main__":
    main()
