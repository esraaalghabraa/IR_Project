# Information Retrieval System - IR Project 2026

مشروع بناء نظام استرجاع معلومات كامل على مجموعة بيانات **BEIR Quora Dev**، مع دعم نماذج البحث التقليدية والدلالية والهجينة، وإطار تقييم كامل، وواجهة تفاعلية باستخدام Streamlit.

## Project Overview

النظام يطبق المتطلبات الأساسية لمشروع نظم استرجاع المعلومات:

- معالجة مسبقة للوثائق والاستعلامات.
- بناء فهارس تقليدية ودلالية.
- دعم نماذج `TF-IDF`, `BM25`, `Embedding`, و`Hybrid Retrieval`.
- دعم البحث الهجين بطريقتين: `Serial` و`Parallel`.
- تقييم النماذج باستخدام `MAP@10`, `nDCG@10`, `Recall@10`, و`Precision@10`.
- واجهة مستخدم تفاعلية للتحكم بالنماذج ومعاملات BM25.
- ميزة إضافية رسمية: **Use Vector Stores** باستخدام `FAISS`.

## Code Structure

```text
IR_Project/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── processed/
│   │   ├── documents.jsonl
│   │   ├── queries.jsonl
│   │   ├── qrels.jsonl
│   │   └── metadata.json
│   ├── indexes/
│   │   ├── inverted_index/
│   │   │   └── inverted_index.json
│   │   ├── embeddings/
│   │   │   └── document_embeddings.npz
│   │   └── faiss/
│   │       ├── document_embeddings.faiss
│   │       └── document_ids.npy
│   └── evaluation/
│       ├── evaluation_results.json
│       └── evaluation_results_with_bonus.json
└── src/
    ├── data/
    ├── preprocessing/
    ├── indexing/
    ├── retrieval/
    ├── query_refinement/
    └── evaluation/
```

## Main Services

### 1. Data Loading

Path: `src/data/quora_loader.py`

مسؤول عن تحميل Dataset من `ir_datasets`:

- Dataset: `beir/quora/dev`
- Documents
- Queries
- Qrels

### 2. Preprocessing Service

Path: `src/preprocessing/preprocessing_service.py`

ينفذ معالجة موحدة للوثائق والاستعلامات:

- Lowercasing
- Punctuation removal
- Tokenization
- Stop-word removal
- Lemmatization
- Stemming
- Text normalization

### 3. Indexing Services

Path: `src/indexing/`

الخدمات الأساسية:

- `inverted_index_service.py`: بناء وتحميل الفهرس المقلوب المستخدم في `TF-IDF` و`BM25`.
- `embedding_service.py`: تحميل نموذج Sentence Transformers وبناء/تحميل embeddings.
- `faiss_vector_store_service.py`: بناء وتحميل FAISS Vector Store للميزة الإضافية.
- `indexing_pipeline_service.py`: تشغيل خطوات الفهرسة بشكل مستقل.

### 4. Retrieval Services

Path: `src/retrieval/`

النماذج المدعومة:

- `TF-IDF`
- `BM25`
- `Semantic Search (Embedding)`
- `Hybrid Parallel (RRF)`
- `Hybrid Serial (BM25 candidates + Embedding reranking)`

الخدمة الموحدة:

- `retrieval_service.py`

كل عمليات البحث تمر عبر `RetrievalService`.

### 5. Query Refinement

Path: `src/query_refinement/query_refinement_service.py`

يعمل تلقائياً في الخلفية لكل Query قبل البحث، ويطبق:

- Spell correction
- Query expansion
- Synonym expansion

ويتم عرض الاستعلام بعد التحسين في واجهة Streamlit إذا تغيّر عن النص الأصلي.

### 6. Evaluation Service

Path: `src/evaluation/evaluation_service.py`

يقيس أداء النماذج باستخدام:

- `MAP@10`
- `nDCG@10`
- `Recall@10`
- `Precision@10`

ملفات النتائج:

- Baseline: `data/evaluation/evaluation_results.json`
- With FAISS bonus: `data/evaluation/evaluation_results_with_bonus.json`

### 7. Streamlit UI

Path: `app.py`

واجهة المستخدم تحتوي على:

- اختيار نموذج البحث.
- تحديد `Top-K`.
- التحكم بمعاملات BM25:
  - `k1`
  - `b`
- تفعيل الميزات الإضافية عبر FAISS.
- عرض زمن تنفيذ البحث.
- عرض نتائج البحث.
- عرض Dashboard للمقارنة قبل وبعد FAISS.

## Supported Retrieval Models

| Model | Description |
|---|---|
| TF-IDF | Vector Space Model using inverted index |
| BM25 | Probabilistic ranking model with tunable `k1` and `b` |
| Embedding | Dense semantic retrieval using Sentence Transformers |
| Hybrid Parallel | BM25 + Embedding results fused using RRF |
| Hybrid Serial | BM25 candidate generation followed by embedding reranking |

## Bonus Feature: FAISS Vector Store

الميزة الإضافية المختارة هي:

**Feature 11: Use Vector Stores**

تم تنفيذها باستخدام:

```text
faiss-cpu
```

عند تفعيل `Advanced Features` في الواجهة:

- يستخدم نموذج `Embedding` فهرس FAISS.
- يستخدم `Hybrid Parallel` فهرس FAISS في مرحلة الاسترجاع الدلالي.
- يتم عرض زمن التنفيذ للمقارنة مع البحث الأساسي.

## Installation

يفضل استخدام البيئة الافتراضية الموجودة في المشروع:

```powershell
cd C:\src\IR_Project
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run Streamlit UI

```powershell
cd C:\src\IR_Project
.\venv\Scripts\streamlit.exe run app.py
```

أو:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

بعد التشغيل افتح:

```text
http://localhost:8501
```

## Build Indexes

### Build Inverted Index Only

```powershell
.\venv\Scripts\python.exe -c "from src.indexing.indexing_pipeline_service import IndexingPipelineConfig, IndexingPipelineService; config = IndexingPipelineConfig(build_inverted_index=True, build_document_embeddings=False, build_query_embeddings=False); print(IndexingPipelineService(config=config).run())"
```

### Build FAISS Index

```powershell
.\venv\Scripts\python.exe -c "from src.indexing.faiss_vector_store_service import FaissVectorStoreService; print(FaissVectorStoreService().build_index())"
```

## Run Evaluation

### Baseline Evaluation

```powershell
.\venv\Scripts\python.exe -m src.evaluation.evaluation_service
```

### FAISS Bonus Evaluation

```powershell
.\venv\Scripts\python.exe -c "from src.evaluation.evaluation_service import EvaluationConfig, run_faiss_bonus_benchmark; run_faiss_bonus_benchmark(EvaluationConfig(query_limit=1000))"
```

## Current Artifacts

الملفات الأساسية التي يجب توفرها قبل التشغيل:

```text
data/processed/documents.jsonl
data/processed/queries.jsonl
data/processed/qrels.jsonl
data/indexes/inverted_index/inverted_index.json
data/indexes/embeddings/document_embeddings.npz
data/indexes/faiss/document_embeddings.faiss
data/evaluation/evaluation_results.json
data/evaluation/evaluation_results_with_bonus.json
```

## Architecture Summary

النظام مبني بأسلوب **Service Oriented Architecture (SOA)**:

- `Data Service`: تحميل Dataset.
- `Preprocessing Service`: معالجة النصوص.
- `Indexing Service`: بناء الفهارس.
- `Retrieval Service`: البحث الموحد.
- `Fusion/Ranking Service`: دمج وترتيب النتائج.
- `Query Refinement Service`: تحسين الاستعلام.
- `Evaluation Service`: حساب المقاييس.
- `UI Service`: واجهة Streamlit.

هذا التقسيم يجعل كل جزء قابلاً للتشغيل، الفحص، والتطوير بشكل مستقل.

## Notes

- أول تشغيل للبحث الدلالي قد يستغرق وقتاً بسبب تحميل نموذج `SentenceTransformer`.
- تم تطبيق Lazy Loading للـ Embeddings وFAISS لتقليل ضغط الذاكرة عند تشغيل الواجهة.
- إذا لم يعمل أمر `streamlit` مباشرة، استخدم المسار الكامل:

```powershell
.\venv\Scripts\streamlit.exe run app.py
```
