"""Streamlit UI for the IR project retrieval and evaluation services."""

from __future__ import annotations

import json
import logging
import time
from json import JSONDecodeError
from pathlib import Path
from typing import Any, Literal, Mapping

import streamlit as st

from src.utils.performance import current_rss_mb, log_resource_usage

ROOT_DIR = Path(__file__).resolve().parent
DOCUMENTS_PATH = ROOT_DIR / "data" / "processed" / "documents.jsonl"
EVALUATION_RESULTS_PATH = ROOT_DIR / "data" / "evaluation" / "evaluation_results.json"
BONUS_EVALUATION_RESULTS_PATH = (
    ROOT_DIR / "data" / "evaluation" / "evaluation_results_with_bonus.json"
)

DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60

ModelType = Literal[
    "tfidf",
    "bm25",
    "embedding",
    "hybrid_parallel",
    "hybrid_serial",
]

MODEL_OPTIONS: dict[str, ModelType] = {
    "TF-IDF": "tfidf",
    "BM25": "bm25",
    "Semantic Search (Embedding)": "embedding",
    "Hybrid Search - Parallel (RRF)": "hybrid_parallel",
    "Hybrid Search - Serial (Reranking)": "hybrid_serial",
}
BM25_BACKED_MODELS: set[ModelType] = {"bm25", "hybrid_parallel", "hybrid_serial"}
FAISS_BACKED_MODELS: set[ModelType] = {"embedding", "hybrid_parallel"}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "tfidf": "TF-IDF",
    "bm25": "BM25",
    "embedding": "Semantic Search (Embedding)",
    "hybrid_parallel": "Hybrid Search - Parallel (RRF)",
    "hybrid_serial": "Hybrid Search - Serial (Reranking)",
}

METRIC_KEYS: tuple[tuple[str, str], ...] = (
    ("average_precision_at_k", "MAP"),
    ("ndcg_at_k", "nDCG"),
    ("recall_at_k", "Recall"),
    ("precision_at_k", "Precision"),
)

logger = logging.getLogger(__name__)
APP_START_TIME = time.perf_counter()

MAX_HISTORY_SIZE = 20


def init_session_state() -> None:
    """Initialize session state keys on first run."""
    if "search_history" not in st.session_state:
        st.session_state.search_history = []


def add_to_history(
    query: str,
    refined_query: str,
    model: str,
    top_k: int,
    num_results: int,
    elapsed: float,
) -> None:
    """Prepend a search entry to the session history (max MAX_HISTORY_SIZE)."""
    entry = {
        "query": query,
        "refined_query": refined_query,
        "model": model,
        "top_k": top_k,
        "num_results": num_results,
        "elapsed": elapsed,
        "timestamp": time.strftime("%H:%M:%S"),
    }
    history: list[dict] = st.session_state.search_history
    history.insert(0, entry)
    if len(history) > MAX_HISTORY_SIZE:
        history.pop()


def configure_page() -> None:
    """Configure Streamlit page metadata and app-level styles."""
    st.set_page_config(
        page_title="IR Retrieval System",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .metric-card {
            border: 1px solid rgba(120, 120, 120, 0.22);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            margin: 0.75rem 0;
            background: rgba(250, 250, 250, 0.04);
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
        }
        .result-header {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: center;
            margin-bottom: 0.35rem;
        }
        .doc-id {
            font-weight: 700;
            color: #4F8BF9;
        }
        .score-pill {
            border-radius: 999px;
            padding: 0.2rem 0.55rem;
            background: rgba(79, 139, 249, 0.14);
            color: #4F8BF9;
            font-size: 0.85rem;
            white-space: nowrap;
        }
        .doc-text {
            line-height: 1.55;
            margin-top: 0.4rem;
        }
        .muted {
            opacity: 0.72;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


class DocumentLookupService:
    """On-demand document text lookup without loading all texts into memory."""

    def __init__(self, documents_path: Path) -> None:
        self._documents_path = documents_path
        self._offsets: dict[str, int] | None = None
        self._text_cache: dict[str, str] = {}

    def get_document_by_id(self, doc_id: str) -> str:
        """Return one document text by id, loading only that document body."""
        normalized_doc_id = str(doc_id)
        if normalized_doc_id in self._text_cache:
            return self._text_cache[normalized_doc_id]

        offsets = self._ensure_offsets()
        offset = offsets.get(normalized_doc_id)
        if offset is None:
            return "Document text was not found in the local store."

        with self._documents_path.open("rb") as file:
            file.seek(offset)
            line = file.readline().decode("utf-8")

        record = json.loads(line)
        text = str(
            record.get("original_text")
            or record.get("normalized_text")
            or record.get("processed_text")
            or ""
        ).strip()
        self._text_cache[normalized_doc_id] = text
        return text

    def _ensure_offsets(self) -> dict[str, int]:
        if self._offsets is not None:
            return self._offsets

        if not self._documents_path.exists():
            raise FileNotFoundError(f"Documents file not found: {self._documents_path}")

        start_time = time.perf_counter()
        start_rss_mb = current_rss_mb()
        offsets: dict[str, int] = {}
        with self._documents_path.open("rb") as file:
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                if not line.strip():
                    continue

                record = json.loads(line)
                offsets[str(record["id"])] = offset

        self._offsets = offsets
        log_resource_usage(logger, "document offset index", start_time, start_rss_mb)
        logger.info("Document offset index entries: %d", len(offsets))
        return offsets


@st.cache_resource(show_spinner="Preparing retrieval service...")
def load_retrieval_service() -> RetrievalService:
    """Create one shared RetrievalService without loading heavy indexes at startup."""
    from src.indexing import EmbeddingService
    from src.retrieval import (
        BM25RetrievalService,
        FusionConfig,
        FusionService,
        HybridParallelRetrievalService,
        HybridSerialRetrievalService,
        RetrievalService,
        TFIDFRetrievalService,
    )

    start_time = time.perf_counter()
    start_rss_mb = current_rss_mb()
    tfidf_service = TFIDFRetrievalService()
    bm25_service = BM25RetrievalService()
    embedding_service = EmbeddingService()

    hybrid_parallel_base = HybridParallelRetrievalService(
        bm25_service=bm25_service,
        embedding_service=embedding_service,
    )
    rrf_fusion_service = FusionService(
        config=FusionConfig(
            bm25_weight=0.5,
            embedding_weight=0.5,
            fusion_method="rrf",
            rrf_k=DEFAULT_RRF_K,
        ),
        hybrid_parallel_service=hybrid_parallel_base,
    )
    hybrid_serial_service = HybridSerialRetrievalService(
        bm25_service=bm25_service,
        embedding_service=embedding_service,
    )

    service = RetrievalService(
        tfidf_service=tfidf_service,
        bm25_service=bm25_service,
        embedding_service=embedding_service,
        hybrid_parallel_service=rrf_fusion_service,
        hybrid_serial_service=hybrid_serial_service,
    )
    log_resource_usage(logger, "retrieval service shell", start_time, start_rss_mb)
    return service


@st.cache_resource(show_spinner="Preparing document lookup...")
def load_document_lookup_service() -> DocumentLookupService:
    """Create an on-demand document lookup service without loading document texts."""
    start_time = time.perf_counter()
    start_rss_mb = current_rss_mb()
    service = DocumentLookupService(DOCUMENTS_PATH)
    log_resource_usage(logger, "document lookup service shell", start_time, start_rss_mb)
    return service


def load_evaluation_results(results_path: Path) -> dict[str, Any] | None:
    """Read evaluation JSON safely because the file may be absent or updating."""
    if not results_path.exists():
        return None

    try:
        return json.loads(results_path.read_text(encoding="utf-8"))
    except JSONDecodeError:
        logger.warning("Evaluation results JSON is not ready yet.", exc_info=True)
        return None


def render_sidebar() -> tuple[ModelType, str, int, float, float, bool, bool]:
    """Render sidebar controls and return selected model and top-k."""
    with st.sidebar:
        st.title("IR Controls")
        st.caption("Choose a retrieval model and the number of results.")

        model_label = st.selectbox(
            "Model Selector",
            options=list(MODEL_OPTIONS.keys()),
            index=1,
        )
        top_k = st.slider(
            "Top-K Results",
            min_value=1,
            max_value=30,
            value=10,
            step=1,
        )
        model_type = MODEL_OPTIONS[model_label]

        bm25_k1 = DEFAULT_BM25_K1
        bm25_b = DEFAULT_BM25_B
        use_dynamic_bm25 = False
        if model_type in BM25_BACKED_MODELS:
            st.divider()
            st.markdown("### BM25 Parameters")
            use_dynamic_bm25 = st.checkbox(
                "Dynamic BM25 (auto k1 & b)",
                value=True,
                help=(
                    "Automatically adjusts k1 and b based on query length:\n"
                    "- Short (1-2 words): k1=1.2, b=0.50\n"
                    "- Medium (3-5 words): k1=1.5, b=0.75\n"
                    "- Long (6+ words): k1=2.0, b=0.90"
                ),
            )
            if not use_dynamic_bm25:
                bm25_k1 = st.slider(
                    "BM25 k1",
                    min_value=0.5,
                    max_value=3.0,
                    value=DEFAULT_BM25_K1,
                    step=0.05,
                    help="Controls term-frequency saturation in BM25.",
                )
                bm25_b = st.slider(
                    "BM25 b",
                    min_value=0.0,
                    max_value=1.0,
                    value=DEFAULT_BM25_B,
                    step=0.05,
                    help="Controls document-length normalization in BM25.",
                )
            else:
                st.caption("k1 and b will be set automatically after you type a query.")

        advanced_features = st.checkbox(
            "تفعيل الميزات الإضافية (Advanced Features)",
            value=False,
        )

        st.divider()
        st.markdown("### Active Model")
        st.info(model_label)
        if model_type in BM25_BACKED_MODELS:
            if use_dynamic_bm25:
                st.caption("BM25 mode: **Dynamic** (query-length adaptive)")
            else:
                st.caption(f"BM25 parameters: `k1={bm25_k1:.2f}`, `b={bm25_b:.2f}`")
        if advanced_features:
            if model_type in FAISS_BACKED_MODELS:
                st.caption("Advanced Features enabled: FAISS Vector Store is active.")
            else:
                st.caption("Advanced Features enabled. FAISS applies to Embedding/Hybrid RRF.")
        st.caption(
            "Heavy indexes and document embeddings are loaded once with "
            "`st.cache_resource`."
        )

    return model_type, model_label, top_k, bm25_k1, bm25_b, advanced_features, use_dynamic_bm25


def render_live_search_tab(
    document_lookup_service: DocumentLookupService,
    model_type: ModelType,
    model_label: str,
    top_k: int,
    bm25_k1: float,
    bm25_b: float,
    advanced_features: bool,
    use_dynamic_bm25: bool = False,
) -> None:
    """Render live search controls and result cards."""
    st.subheader("🔍 Live Search")
    st.caption("Enter a query and retrieve ranked documents from the selected model.")

    with st.form("live_search_form"):
        query = st.text_area(
            "Query Input",
            placeholder="Example: how to invest in share market?",
            height=110,
        )
        submitted = st.form_submit_button("Search", type="primary")

    if not submitted:
        st.info("Type a query and click Search to view ranked results.")
        return

    query = query.strip()
    if not query:
        st.warning("Please enter a non-empty query.")
        return

    with st.spinner(f"Searching with {model_label}..."):
        try:
            retrieval_service = load_retrieval_service()
            started_at = time.perf_counter()
            response = retrieval_service.search(
                query=query,
                model_type=model_type,
                top_k=top_k,
                model_params=model_params_for(
                    model_type,
                    bm25_k1,
                    bm25_b,
                    use_faiss=advanced_features,
                    use_dynamic_bm25=use_dynamic_bm25,
                ),
            )
            execution_time = time.perf_counter() - started_at
        except Exception as exc:
            st.error(f"Search failed: {exc}")
            logger.exception("Live search failed.")
            return

    results = response["results"]
    refined_query = str(response.get("refined_query", query)).strip()
    add_to_history(
        query=query,
        refined_query=refined_query,
        model=model_label,
        top_k=top_k,
        num_results=len(results),
        elapsed=execution_time,
    )
    st.success(f"Retrieved {len(results)} documents using {model_label}.")
    st.metric("Execution Time", f"{execution_time:.4f} seconds")

    if refined_query and refined_query != query:
        st.info(
            f"**Query Refinement applied:**  \n"
            f"Original → `{query}`  \n"
            f"Refined &nbsp;&nbsp;→ `{refined_query}`",
            icon="✏️",
        )

    if model_type in BM25_BACKED_MODELS:
        if use_dynamic_bm25:
            from src.retrieval.hybrid_parallel_service import dynamic_bm25_params
            num_terms = len(query.split())
            actual_k1, actual_b = dynamic_bm25_params(num_terms)
            st.caption(
                f"Dynamic BM25: query has **{num_terms} word(s)** → "
                f"`k1={actual_k1:.2f}`, `b={actual_b:.2f}`"
            )
        else:
            st.caption(f"Applied BM25 parameters: `k1={bm25_k1:.2f}`, `b={bm25_b:.2f}`")
    if advanced_features and model_type in FAISS_BACKED_MODELS:
        st.caption("FAISS Vector Store was used for the embedding retrieval stage.")
    elif advanced_features:
        st.caption("Advanced Features are enabled, but this model has no FAISS stage.")

    if not results:
        st.warning("No documents were retrieved for this query.")
        return

    for result in results:
        doc_id = str(result["doc_id"])
        doc_text = document_lookup_service.get_document_by_id(doc_id)
        render_result_card(
            rank=int(result["rank"]),
            doc_id=doc_id,
            score=float(result["score"]),
            doc_text=doc_text,
        )


def render_result_card(rank: int, doc_id: str, score: float, doc_text: str) -> None:
    """Render one ranked document card."""
    safe_text = escape_html(doc_text)
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="result-header">
                <div><span class="doc-id">#{rank}</span> · Doc ID: <code>{doc_id}</code></div>
                <div class="score-pill">Score: {score:.6f}</div>
            </div>
            <div class="doc-text">{safe_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_performance_dashboard(advanced_features: bool) -> None:
    """Render evaluation metrics from data/evaluation/evaluation_results.json."""
    st.subheader("📊 System Performance Dashboard")
    st.caption("Evaluation summaries for the baseline and FAISS bonus feature.")

    baseline_report = load_evaluation_results(EVALUATION_RESULTS_PATH)
    if not baseline_report:
        st.warning(
            "Baseline evaluation results are not available yet, or the file is currently "
            "being updated. Please wait until the evaluation service finishes."
        )
        return

    summary = baseline_report.get("summary")
    if not isinstance(summary, dict) or not summary:
        st.warning("The evaluation file exists, but it does not contain a valid summary.")
        return

    top_k = int(baseline_report.get("config", {}).get("top_k", 10))
    rows = build_metrics_rows(summary, top_k)
    if not rows:
        st.warning("No model metrics were found in the evaluation summary.")
        return

    st.markdown("### Baseline Evaluation")
    st.dataframe(rows, use_container_width=True, hide_index=True)

    if advanced_features:
        render_bonus_evaluation_comparison(baseline_report, top_k)

    config = baseline_report.get("config", {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Evaluation Top-K", str(top_k))
    col2.metric("Query Limit", str(config.get("query_limit") or "All"))
    col3.metric("Models", str(len(rows)))

    with st.expander("Evaluation File Details"):
        st.write(f"Path: `{EVALUATION_RESULTS_PATH}`")
        st.json(config)


def render_bonus_evaluation_comparison(
    baseline_report: Mapping[str, Any],
    top_k: int,
) -> None:
    """Render FAISS bonus evaluation and compare it against the baseline."""
    bonus_report = load_evaluation_results(BONUS_EVALUATION_RESULTS_PATH)
    if not bonus_report:
        st.warning(
            "FAISS bonus evaluation results are not available yet. Run the bonus "
            "evaluation to create `data/evaluation/evaluation_results_with_bonus.json`."
        )
        st.code(
            ".\\venv\\Scripts\\python.exe -c \"from src.evaluation.evaluation_service "
            "import run_faiss_bonus_benchmark; run_faiss_bonus_benchmark()\"",
            language="powershell",
        )
        return

    bonus_summary = bonus_report.get("summary")
    if not isinstance(bonus_summary, dict) or not bonus_summary:
        st.warning("The FAISS bonus file exists, but it does not contain a valid summary.")
        return

    st.markdown("### FAISS Vector Store Evaluation")
    bonus_rows = build_metrics_rows(bonus_summary, top_k)
    st.dataframe(bonus_rows, use_container_width=True, hide_index=True)

    comparison_rows = build_bonus_comparison_rows(
        baseline_report.get("summary", {}),
        bonus_summary,
        top_k,
    )
    if comparison_rows:
        st.markdown("### Before vs After FAISS")
        st.dataframe(comparison_rows, use_container_width=True, hide_index=True)

    with st.expander("FAISS Evaluation File Details"):
        st.write(f"Path: `{BONUS_EVALUATION_RESULTS_PATH}`")
        st.json(bonus_report.get("config", {}))


def build_metrics_rows(summary: Mapping[str, Any], top_k: int) -> list[dict[str, Any]]:
    """Convert saved evaluation summary into table rows for Streamlit."""
    rows: list[dict[str, Any]] = []
    for model_key, model_result in summary.items():
        if not isinstance(model_result, dict):
            continue

        metrics = model_result.get("metrics", {})
        if not isinstance(metrics, dict):
            continue

        row: dict[str, Any] = {
            "Model": MODEL_DISPLAY_NAMES.get(str(model_key), str(model_key)),
            "Queries": model_result.get("evaluated_queries", 0),
        }
        for metric_key, metric_label in METRIC_KEYS:
            row[f"{metric_label}@{top_k}"] = round(float(metrics.get(metric_key, 0.0)), 6)

        elapsed = float(model_result.get("elapsed_seconds", 0.0))
        row["Time (s)"] = round(elapsed, 2)
        rows.append(row)

    return rows


def build_bonus_comparison_rows(
    baseline_summary: Mapping[str, Any],
    bonus_summary: Mapping[str, Any],
    top_k: int,
) -> list[dict[str, Any]]:
    """Build a before/after table for models present in both reports."""
    rows: list[dict[str, Any]] = []
    for model_key, bonus_result in bonus_summary.items():
        baseline_result = baseline_summary.get(model_key)
        if not isinstance(baseline_result, dict) or not isinstance(bonus_result, dict):
            continue

        baseline_metrics = baseline_result.get("metrics", {})
        bonus_metrics = bonus_result.get("metrics", {})
        if not isinstance(baseline_metrics, dict) or not isinstance(bonus_metrics, dict):
            continue

        baseline_time = float(baseline_result.get("elapsed_seconds", 0.0))
        bonus_time = float(bonus_result.get("elapsed_seconds", 0.0))
        speedup = baseline_time / bonus_time if bonus_time > 0 else 0.0

        row: dict[str, Any] = {
            "Model": MODEL_DISPLAY_NAMES.get(str(model_key), str(model_key)),
            f"Baseline MAP@{top_k}": round(
                float(baseline_metrics.get("average_precision_at_k", 0.0)),
                6,
            ),
            f"FAISS MAP@{top_k}": round(
                float(bonus_metrics.get("average_precision_at_k", 0.0)),
                6,
            ),
            f"Δ MAP@{top_k}": round(
                float(bonus_metrics.get("average_precision_at_k", 0.0))
                - float(baseline_metrics.get("average_precision_at_k", 0.0)),
                6,
            ),
            "Baseline Time (s)": round(baseline_time, 2),
            "FAISS Time (s)": round(bonus_time, 2),
            "Speedup": round(speedup, 2),
        }
        rows.append(row)
    return rows


def model_params_for(
    model_type: ModelType,
    bm25_k1: float,
    bm25_b: float,
    use_faiss: bool,
    use_dynamic_bm25: bool = False,
) -> dict[str, float]:
    """Return model-specific parameters passed into RetrievalService.search."""
    params: dict[str, float] = {}
    if model_type in BM25_BACKED_MODELS and not use_dynamic_bm25:
        params.update({"k1": bm25_k1, "b": bm25_b})
    if use_faiss and model_type in FAISS_BACKED_MODELS:
        params["use_faiss"] = 1.0
    return params


def render_search_history_tab() -> None:
    """Display the search history stored in session state."""
    st.subheader("🕓 Search History")
    history: list[dict] = st.session_state.get("search_history", [])

    if not history:
        st.info("No searches yet. Go to the Live Search tab and run a query.")
        return

    col_clear, col_info = st.columns([1, 4])
    with col_clear:
        if st.button("🗑 Clear History", type="secondary"):
            st.session_state.search_history = []
            st.rerun()
    with col_info:
        st.caption(f"{len(history)} search(es) this session — max {MAX_HISTORY_SIZE}")

    st.divider()

    for i, entry in enumerate(history):
        refined = entry.get("refined_query", "")
        was_refined = refined and refined != entry["query"]
        with st.expander(
            f"#{i + 1}  [{entry['timestamp']}]  {entry['query'][:60]}",
            expanded=(i == 0),
        ):
            c1, c2, c3 = st.columns(3)
            c1.metric("Model", entry["model"])
            c2.metric("Results", entry["num_results"])
            c3.metric("Time", f"{entry['elapsed']:.4f}s")
            st.markdown(f"**Query:** `{entry['query']}`")
            if was_refined:
                st.markdown(f"**Refined Query:** `{refined}`")
            st.caption(f"Top-K: {entry['top_k']}")


def escape_html(text: str) -> str:
    """Escape minimal HTML entities for safe custom card rendering."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


def main() -> None:
    """Run the Streamlit application."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    startup_rss_mb = current_rss_mb()
    configure_page()
    init_session_state()
    logger.info(
        "Streamlit page configured in %.3fs | RSS: %.2f MB",
        time.perf_counter() - APP_START_TIME,
        startup_rss_mb,
    )

    st.title("Information Retrieval System")
    st.markdown(
        "Interactive search over the Quora collection with TF-IDF, BM25, "
        "semantic embeddings, and hybrid retrieval."
    )

    (
        model_type,
        model_label,
        top_k,
        bm25_k1,
        bm25_b,
        advanced_features,
        use_dynamic_bm25,
    ) = render_sidebar()

    try:
        document_lookup_service = load_document_lookup_service()
    except Exception as exc:
        st.error(f"Failed to initialize the application resources: {exc}")
        logger.exception("Streamlit app initialization failed.")
        st.stop()

    live_search_tab, performance_tab, history_tab = st.tabs(
        ["🔍 Live Search", "📊 System Performance Dashboard", "🕓 Search History"]
    )

    with live_search_tab:
        render_live_search_tab(
            document_lookup_service=document_lookup_service,
            model_type=model_type,
            model_label=model_label,
            top_k=top_k,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            advanced_features=advanced_features,
            use_dynamic_bm25=use_dynamic_bm25,
        )

    with performance_tab:
        render_performance_dashboard(advanced_features)

    with history_tab:
        render_search_history_tab()


if __name__ == "__main__":
    main()
