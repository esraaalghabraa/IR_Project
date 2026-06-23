<div dir="rtl">
# تقرير مشروع نظام استرجاع المعلومات
## Information Retrieval System — 2026

---

**مقدمو التقرير:** ...  
**المادة:** استرجاع المعلومات  
**المشرف النظري:** د. أبي صندوق  
**المشرف العملي:** م. مروة الهادي، م. سليمى الحايري  
**تاريخ التسليم:** 3 / 7 / 2026

---

## 1. وصف المشروع

هدف المشروع هو بناء نظام استرجاع معلومات كامل يتكون من محرك بحث قادر على استرداد الوثائق ذات الصلة من مجموعة بيانات كبيرة الحجم. يدعم النظام خمسة نماذج لتمثيل الوثائق والبحث، إضافة إلى خدمات تحسين الاستعلام والتقييم، وواجهة مستخدم تفاعلية، ومعمارية خدمات موجّهة (SOA) قائمة على REST APIs.

---

## 2. مجموعة البيانات

### 2.1 التفاصيل

| الخاصية | القيمة |
|---------|--------|
| **المعرّف** | `beir/quora/dev` |
| **المصدر** | BEIR Benchmark — Quora Duplicate Questions |
| **عدد الوثائق** | 522,931 وثيقة |
| **عدد الاستعلامات** | 5,000 استعلام |
| **عدد Qrels** | 7,626 علاقة صلة |
| **نوع البيانات** | أسئلة نصية من منصة Quora |
| **درجة الصلة** | ثنائية (0 = غير ذات صلة، 1 = ذات صلة) |

### 2.2 بنية البيانات

كل وثيقة = سؤال من منصة Quora. كل استعلام يُقابَل بالأسئلة الأخرى ذات الصلة (الأسئلة المكرّرة أو المتشابهة).

```
Documents: {doc_id, text}
Queries:   {query_id, text}
Qrels:     {query_id, doc_id, relevance}
```

---

## 3. المعالجة المسبقة (Data Pre-Processing)

### 3.1 الخطوات المُطبَّقة

تُطبَّق المعالجة على جميع الوثائق والاستعلامات بنفس الترتيب:

| الخطوة | الوصف |
|--------|-------|
| **Lowercase** | تحويل النص بالكامل إلى أحرف صغيرة |
| **Remove Punctuation** | حذف علامات الترقيم والرموز الخاصة |
| **Tokenization** | تقسيم النص إلى كلمات (tokens) |
| **Stop-word Removal** | حذف الكلمات الوظيفية غير المفيدة (the, is, a…) |
| **Lemmatization** | ردّ الكلمة إلى جذرها الصرفي (running → run) |
| **Stemming** | اختزال الكلمة إلى أصلها (studies → studi) |
| **Normalization** | توحيد الأرقام والرموز الخاصة |

### 3.2 ضمان الاتساق

تُستخدم نفس خدمة `PreprocessingService` لمعالجة الوثائق عند بناء الفهرس ومعالجة الاستعلامات عند البحث، مما يضمن التوافق الكامل بين التمثيلَين.

**الملف:** `src/preprocessing/preprocessing_service.py`

---

## 4. تمثيل الوثائق (Document Representation)

### 4.1 TF-IDF (Vector Space Model)

**المبدأ:** تمثيل كل وثيقة كمتجه أوزانها تعكس أهمية كل مصطلح بالوثيقة نسبةً إلى المجموعة.

$$TF\text{-}IDF(t,d) = TF(t,d) \times \log\frac{N+1}{df(t)+1} + 1$$

**المطابقة:** Cosine Similarity بين متجه الاستعلام ومتجهات الوثائق.

**الملف:** `src/retrieval/retrieval_service.py` (class `TFIDFRetrievalService`)

---

### 4.2 BM25 (Okapi BM25)

**المبدأ:** تحسين على TF-IDF يراعي طول الوثيقة وتشبّع تكرار المصطلح.

$$BM25(t,d) = IDF(t) \times \frac{TF(t,d) \cdot (k_1+1)}{TF(t,d) + k_1 \cdot (1 - b + b \cdot \frac{|d|}{avgdl})}$$

**المعاملات الديناميكية:** يتكيّف النظام تلقائياً مع طول الاستعلام:

| عدد الكلمات | k1 | b | السبب |
|------------|-----|------|-------|
| 1–2 كلمات | 1.2 | 0.50 | تطبيع طول أقل للاستعلامات القصيرة |
| 3–5 كلمات | 1.5 | 0.75 | القيم الافتراضية |
| 6+ كلمات  | 2.0 | 0.90 | تشبّع TF أقوى وتطبيع أشد |

**الملف:** `src/retrieval/hybrid_parallel_service.py`

---

### 4.3 Embedding (Semantic Search)

**النموذج:** `all-MiniLM-L6-v2` من Sentence Transformers  
**البُعد:** 384  
**المطابقة:** Cosine Similarity في الفضاء الدلالي  
**الميزة:** يفهم المعنى لا الكلمات — "automobile" = "car"

**الملف:** `src/indexing/embedding_service.py`

---

### 4.4 Hybrid Parallel (متوازي)

**المبدأ:** تشغيل BM25 وEmbedding بالتوازي ثم دمج نتائجهما.

**طريقة الدمج:** Reciprocal Rank Fusion (RRF):

$$RRF(d) = \sum_{r \in \text{rankings}} \frac{1}{k + rank_r(d)} \quad k=60$$

**الملف:** `src/retrieval/fusion_service.py`

---

### 4.5 Hybrid Serial (تسلسلي)

**المبدأ:** مرحلتان:
1. **Candidate Generation:** BM25 يسترد `top_k × 10` مرشحاً
2. **Re-ranking:** Embedding يُعيد ترتيب المرشحين بدقة أعلى

**الميزة:** يجمع كفاءة BM25 ودقة Embedding مع خفض التكلفة الحسابية.

**الملف:** `src/retrieval/hybrid_serial_service.py`

---

## 5. الفهرسة (Indexing)

### 5.1 الفهرس المعكوس (Inverted Index)

يُستخدم لـ TF-IDF وBM25. لكل مصطلح: قائمة الوثائق التي يظهر فيها مع تكرار ظهوره.

```
"machine" → [{doc_id: "123", tf: 3}, {doc_id: "456", tf: 1}, ...]
```

يُحفظ على القرص بصيغة JSON في `data/indexes/inverted_index/`.

**الملف:** `src/indexing/inverted_index_service.py`

### 5.2 FAISS Vector Store (ميزة إضافية)

يُخزّن embeddings الوثائق في مصفوفة محسّنة تسمح بالبحث التقريبي السريع (ANN) بدلاً من المقارنة مع كل وثيقة.

| المقياس | بدون FAISS | مع FAISS |
|---------|-----------|---------|
| وقت Embedding (1000 استعلام) | ~490 ثانية | **~127 ثانية** |
| التسريع | — | **3.86×** |

**الملف:** `src/indexing/faiss_vector_store_service.py`

---

## 6. معالجة الاستعلام (Query Processing)

يمرّ كل استعلام بنفس خطوات Pre-Processing المطبّقة على الوثائق، ثم يُمثَّل بنفس طريقة تمثيل الوثائق (TF-IDF vector / BM25 terms / Embedding vector) لضمان التوافق.

---

## 7. تحسين الاستعلام (Query Refinement)

### 7.1 المكوّنات

| التقنية | الوصف | الأداة |
|---------|-------|--------|
| **Spell Correction** | تصحيح الأخطاء الإملائية | قاموس NLTK (236,736 كلمة) |
| **Query Expansion** | إضافة مصطلحات ذات صلة | قاموس مدمج + مصطلحات نطاقية |
| **Synonym Expansion** | إضافة مرادفات | WordNet (عبر NLTK) |
| **Search History** | حفظ آخر 20 استعلام بالجلسة | Session State |

### 7.2 مثال تطبيقي

```
الاستعلام الأصلي: "mahcine leraning algoritm"
بعد Spell Correction:   "machine leaning algorithm"
بعد Synonym Expansion:  "machine leaning algorithm program code"
```

**الملف:** `src/query_refinement/query_refinement_service.py`

---

## 8. المطابقة والترتيب (Query Matching & Ranking)

| النموذج | دالة المطابقة | ترتيب النتائج |
|---------|--------------|--------------|
| TF-IDF | Cosine Similarity | تنازلي حسب Score |
| BM25 | Okapi BM25 Score | تنازلي حسب Score |
| Embedding | Cosine Similarity | تنازلي حسب Score |
| Hybrid Parallel | RRF Score | تنازلي حسب RRF Score |
| Hybrid Serial | Embedding Score بعد Re-ranking | تنازلي حسب Score |

---

## 9. معمارية الخدمات (SOA)

### 9.1 مخطط المعمارية

```
┌──────────────────────────────────────────────────────────┐
│                    Client Layer                          │
│   Streamlit UI (:8501)   |   PowerShell / Browser        │
└──────────────────────┬───────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼───────────────────────────────────┐
│              API Gateway  :8000                          │
│  GET /health  |  GET /services  |  GET /models           │
│  POST /search |  GET /results   |  POST /run             │
└──────────────┬──────────────────┬───────────────────────-┘
               │ HTTP Proxy       │ HTTP Proxy
┌──────────────▼──────┐  ┌────────▼──────────────────────-┐
│  Retrieval API :8001 │  │  Evaluation API :8002           │
│  POST /search        │  │  GET  /results                  │
│  GET  /models        │  │  GET  /results/bonus            │
│  GET  /health        │  │  POST /run                      │
└──────────────────────┘  │  GET  /health                   │
                          └─────────────────────────────────┘
                                      │
             ┌────────────────────────┼──────────────────┐
             │                        │                  │
┌────────────▼──────┐ ┌───────────────▼──┐ ┌────────────▼───────┐
│ Preprocessing     │ │ Indexing Service  │ │ Query Refinement   │
│ Service           │ │ InvertedIndex     │ │ Service            │
│                   │ │ FAISS             │ │ NLTK + WordNet     │
└───────────────────┘ │ Embeddings        │ └────────────────────┘
                      └───────────────────┘
```

### 9.2 الخدمات ومسؤولياتها

| الخدمة | الملف | المسؤولية |
|--------|-------|-----------|
| **Preprocessing Service** | `src/preprocessing/preprocessing_service.py` | تنظيف وتوحيد النصوص |
| **Indexing Service** | `src/indexing/` | بناء وحفظ الفهارس |
| **Retrieval Service** | `src/retrieval/retrieval_service.py` | تنفيذ البحث بجميع النماذج |
| **Evaluation Service** | `src/evaluation/evaluation_service.py` | حساب مقاييس الأداء |
| **Query Refinement Service** | `src/query_refinement/` | تحسين الاستعلام |
| **Retrieval API** | `api/retrieval_api.py` | REST API :8001 |
| **Evaluation API** | `api/evaluation_api.py` | REST API :8002 |
| **API Gateway** | `api/gateway.py` | نقطة الدخول الموحّدة :8000 |

### 9.3 مبادئ التصميم المُطبَّقة

- **Loose Coupling:** كل خدمة مستقلة ولا تعتمد على داخليات الخدمات الأخرى
- **Single Responsibility:** كل ملف مسؤول عن مهمة واحدة فقط
- **Scalability:** يمكن نشر كل API على خادم منفصل
- **REST API:** تواصل عبر HTTP/JSON معياري
- **Lazy Loading:** الفهارس الثقيلة تُحمَّل مرة واحدة عند أول طلب

---

## 10. التقييم (System Evaluation)

### 10.1 المقاييس المُستخدمة

| المقياس | التعريف |
|---------|---------|
| **MAP** (Mean Average Precision) | متوسط دقة الترتيب عبر الاستعلامات |
| **Recall@10** | نسبة الوثائق ذات الصلة التي تُسترد ضمن أول 10 نتائج |
| **Precision@10** | نسبة النتائج الصحيحة من أول 10 نتائج |
| **nDCG@10** | جودة ترتيب النتائج مع مراعاة الموضع |

### 10.2 النتائج (قبل الميزات الإضافية) — 1,000 استعلام

| النموذج | MAP | Recall@10 | Precision@10 | nDCG@10 |
|---------|-----|-----------|--------------|---------|
| TF-IDF | 0.5776 | 0.7310 | 0.1208 | 0.6361 |
| BM25 | 0.5952 | 0.7400 | 0.1296 | 0.6493 |
| Embedding | **0.7015** | **0.8560** | **0.1455** | **0.7588** |
| Hybrid Parallel | 0.6971 | 0.8542 | 0.1453 | 0.7562 |
| Hybrid Serial | 0.6934 | 0.8520 | 0.1440 | 0.7539 |

### 10.3 النتائج (بعد تفعيل FAISS — ميزة إضافية)

| النموذج | MAP | Recall@10 | وقت التنفيذ | التسريع |
|---------|-----|-----------|-------------|---------|
| Embedding (بدون FAISS) | 0.7015 | 0.8560 | ~490s | — |
| Embedding (مع FAISS) | 0.7014 | 0.8564 | **~127s** | **3.86×** |

**ملاحظة:** FAISS يحافظ على نفس الدقة تقريباً مع تسريع مذهل في الأداء.

### 10.4 تحليل النتائج

1. **Embedding الأفضل أداءً:** MAP = 0.7015 و Recall = 0.856، لأنه يفهم المعنى الدلالي لا مجرد تطابق الكلمات.

2. **BM25 يتفوق على TF-IDF:** MAP = 0.5952 مقابل 0.5776، بفضل تطبيع طول الوثيقة في BM25.

3. **Hybrid لم يتفوق على Embedding منفرداً** في هذه المجموعة، لأن Quora تعتمد كثيراً على التشابه الدلالي.

4. **FAISS:** يخفض وقت الاستجابة بمقدار 3.86× بدون تأثير يُذكر على الدقة.

---

## 11. واجهة المستخدم (UI)

تم بناء الواجهة باستخدام **Streamlit** وتشمل:

| المكوّن | الوصف |
|---------|-------|
| **Model Selector** | اختيار من 5 نماذج |
| **Top-K Slider** | التحكم بعدد النتائج (1–30) |
| **Dynamic BM25** | k1 و b ديناميكيَّان حسب طول الاستعلام |
| **FAISS Toggle** | تفعيل/تعطيل FAISS للنماذج الدلالية |
| **Live Search Tab** | بحث فوري مع بطاقات النتائج |
| **Refined Query** | عرض الاستعلام المحسّن بعد البحث |
| **Performance Dashboard** | مقارنة النماذج بجميع المقاييس |
| **Search History Tab** | آخر 20 استعلام بالجلسة |

---

## 12. الميزات الإضافية

### 12.1 FAISS Vector Store

تخزين embeddings الوثائق في مصفوفة محسّنة للبحث السريع، مما يُقلل وقت البحث الدلالي من ~490ث إلى ~127ث (تسريع 3.86×) بدون تراجع ملموس في الدقة.

---

## 13. بنية المشروع

```
IR_Project/
├── app.py                          # Streamlit UI
├── api/
│   ├── gateway.py                  # API Gateway :8000
│   ├── retrieval_api.py            # Retrieval REST API :8001
│   └── evaluation_api.py           # Evaluation REST API :8002
├── src/
│   ├── data/
│   │   └── quora_loader.py         # تحميل Dataset
│   ├── preprocessing/
│   │   └── preprocessing_service.py
│   ├── indexing/
│   │   ├── inverted_index_service.py
│   │   ├── embedding_service.py
│   │   ├── faiss_vector_store_service.py
│   │   └── indexing_pipeline_service.py
│   ├── retrieval/
│   │   ├── retrieval_service.py
│   │   ├── hybrid_parallel_service.py
│   │   ├── hybrid_serial_service.py
│   │   └── fusion_service.py
│   ├── query_refinement/
│   │   └── query_refinement_service.py
│   └── evaluation/
│       └── evaluation_service.py
├── data/
│   ├── processed/                  # الوثائق والاستعلامات بعد المعالجة
│   ├── indexes/                    # الفهارس المحفوظة
│   └── evaluation/                 # نتائج التقييم
└── requirements.txt
```

---

## 14. تعليمات التشغيل

### المتطلبات
```
Python 3.12+
```

### التثبيت
```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m nltk.downloader words wordnet
```

### التشغيل

**Streamlit UI فقط:**
```bash
python -m streamlit run app.py
```

**SOA الكامل (3 terminals):**
```bash
# Terminal 1
python -m uvicorn api.retrieval_api:app --port 8001

# Terminal 2
python -m uvicorn api.evaluation_api:app --port 8002

# Terminal 3 — API Gateway
python -m uvicorn api.gateway:app --port 8000
```

---

## 15. المصادر

1. BEIR Benchmark: https://github.com/beir-cellar/beir
2. ir-datasets: https://ir-datasets.com
3. Sentence Transformers: https://www.sbert.net
4. FAISS: https://github.com/facebookresearch/faiss
5. Robertson, S. et al. (1994). *Some Simple Effective Approximations to the 2-Poisson Model for Probabilistic Weighted Retrieval* (BM25)
6. Salton, G. & McGill, M.J. (1983). *Introduction to Modern Information Retrieval* (TF-IDF / VSM)
7. NLTK: https://www.nltk.org
8. FastAPI: https://fastapi.tiangolo.com

</div>