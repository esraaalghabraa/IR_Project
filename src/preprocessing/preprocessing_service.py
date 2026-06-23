"""خدمة المعالجة المسبقة للنصوص والوثائق والاستعلامات."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

logger = logging.getLogger(__name__)


def _load_nltk_stopwords() -> set[str]:
    """تحميل قائمة stop words من NLTK (179 كلمة)."""
    try:
        from nltk.corpus import stopwords
        words = set(stopwords.words("english"))
        logger.debug("تم تحميل NLTK stop words: %d كلمة", len(words))
        return words
    except Exception as exc:
        logger.warning("تعذّر تحميل NLTK stop words، سيُستخدم القاموس المدمج: %s", exc)
        return set()


def _get_wordnet_pos(treebank_tag: str) -> str:
    """
    تحويل POS tag من Penn Treebank إلى WordNet POS.
    مأخوذ مباشرة من محاضرة Text Processing.
    """
    try:
        from nltk.corpus import wordnet
        tag = treebank_tag[0].upper()
        tag_dict = {
            "J": wordnet.ADJ,
            "N": wordnet.NOUN,
            "V": wordnet.VERB,
            "R": wordnet.ADV,
        }
        return tag_dict.get(tag, wordnet.NOUN)
    except Exception:
        return "n"


def _ensure_nltk_data() -> None:
    """تنزيل البيانات الضرورية من NLTK إذا لم تكن موجودة."""
    try:
        import nltk
        for resource, path in [
            ("stopwords",                    "corpora/stopwords"),
            ("wordnet",                      "corpora/wordnet"),
            ("averaged_perceptron_tagger",   "taggers/averaged_perceptron_tagger"),
            ("averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng"),
            ("omw-1.4",                      "corpora/omw-1.4"),
            ("punkt_tab",                    "tokenizers/punkt_tab"),
        ]:
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(resource, quiet=True)
    except Exception as exc:
        logger.warning("تعذّر تحضير بيانات NLTK: %s", exc)


DEFAULT_STOP_WORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for",
    "from", "how", "i", "if", "in", "is", "it", "of", "on",
    "or", "the", "to", "what", "when", "where", "who", "why", "with",
}


@dataclass(frozen=True)
class PreprocessingConfig:
    """إعدادات خطوات المعالجة المسبقة."""

    lowercase: bool = True
    remove_punctuation: bool = True
    remove_stop_words: bool = True
    lemmatize: bool = True
    stem: bool = True
    use_nltk: bool = True
    stop_words: set[str] = field(default_factory=lambda: set(DEFAULT_STOP_WORDS))


@dataclass(frozen=True)
class ProcessedText:
    """الناتج الموحد لمعالجة نص واحد."""

    original_text: str
    normalized_text: str
    tokens: list[str]
    tokens_stemmed: list[str]
    processed_text: str
    processed_text_stemmed: str


class PreprocessingService:
    """خدمة مستقلة لمعالجة الوثائق والاستعلامات بنفس الخطوات."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self._config = config or PreprocessingConfig()
        self._stemmer = None
        self._lemmatizer = None
        self._stop_words: set[str] = set(self._config.stop_words)

        if self._config.use_nltk:
            _ensure_nltk_data()
            self._init_nltk()

    def _init_nltk(self) -> None:
        """تهيئة مكوّنات NLTK عند أول استخدام."""
        try:
            from nltk.stem import PorterStemmer
            from nltk.stem import WordNetLemmatizer
            self._stemmer = PorterStemmer()
            self._lemmatizer = WordNetLemmatizer()
            logger.debug("تم تهيئة NLTK PorterStemmer و WordNetLemmatizer")
        except Exception as exc:
            logger.warning("تعذّر تهيئة NLTK: %s — سيُستخدم التنفيذ المدمج", exc)
            self._stemmer = None
            self._lemmatizer = None

        nltk_stop = _load_nltk_stopwords()
        if nltk_stop:
            self._stop_words = nltk_stop | self._config.stop_words

    @property
    def config(self) -> PreprocessingConfig:
        return self._config

    def preprocess_text(self, text: str) -> ProcessedText:
        """تطبيق normalization و tokenization و stop words و stemming على نص واحد."""
        if text is None or not str(text).strip():
            raise ValueError("text must be a non-empty string")

        original_text = str(text)
        normalized_text = self._normalize_text(original_text)
        tokens = self._tokenize(normalized_text)

        if self._config.remove_stop_words:
            tokens = [t for t in tokens if t not in self._stop_words]
        if self._config.lemmatize:
            tokens = self._lemmatize_tokens_with_pos(tokens)

        tokens_stemmed = (
            [self._stem_token(t) for t in tokens]
            if self._config.stem
            else list(tokens)
        )

        return ProcessedText(
            original_text=original_text,
            normalized_text=normalized_text,
            tokens=tokens,
            tokens_stemmed=tokens_stemmed,
            processed_text=" ".join(tokens),
            processed_text_stemmed=" ".join(tokens_stemmed),
        )

    def preprocess_document(self, doc_id: str, text: str) -> dict[str, Any]:
        """معالجة وثيقة وإرجاع dict جاهز للحفظ بصيغة JSONL."""
        processed = self.preprocess_text(text)
        return {"id": str(doc_id), **asdict(processed)}

    def preprocess_query(self, query: str) -> ProcessedText:
        """معالجة الاستعلام بنفس خطوات معالجة الوثائق لضمان التوافق."""
        return self.preprocess_text(query)

    def get_query_terms(self, query: str, use_stemmed: bool = False) -> list[str]:
        """إرجاع مصطلحات الاستعلام بعد المعالجة الموحدة."""
        processed_query = self.preprocess_query(query)
        return processed_query.tokens_stemmed if use_stemmed else processed_query.tokens

    def get_query_text(self, query: str, use_stemmed: bool = False) -> str:
        """إرجاع نص الاستعلام المعالج لاستخدامه مع نماذج Embedding."""
        processed_query = self.preprocess_query(query)
        return (
            processed_query.processed_text_stemmed
            if use_stemmed
            else processed_query.processed_text
        )

    def get_document_terms(
        self,
        document: dict[str, Any],
        token_field: str = "tokens",
        text_field: str = "processed_text",
        use_stemmed: bool = False,
    ) -> list[str]:
        """إرجاع مصطلحات وثيقة معالجة دون تكرار منطق tokenization في خدمات أخرى."""
        stemmed_field = f"{token_field}_stemmed"
        if use_stemmed and isinstance(document.get(stemmed_field), list):
            return [str(t) for t in document[stemmed_field]]

        value = document.get(token_field)
        if isinstance(value, list):
            return [str(t) for t in value]

        text_value = document.get(text_field)
        if isinstance(text_value, str) and text_value.strip():
            processed = self.preprocess_text(text_value)
            return processed.tokens_stemmed if use_stemmed else processed.tokens

        original_text = document.get("original_text")
        if isinstance(original_text, str) and original_text.strip():
            processed = self.preprocess_text(original_text)
            return processed.tokens_stemmed if use_stemmed else processed.tokens

        return []

    def write_processed_documents(
        self,
        documents: Iterable[tuple[str, str]],
        output_path: Path,
    ) -> int:
        """حفظ وثائق معالجة في JSONL وإرجاع عدد الوثائق."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with output_path.open("w", encoding="utf-8") as file:
            for doc_id, text in documents:
                file.write(
                    json.dumps(
                        self.preprocess_document(doc_id, text),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
        logger.info("تم حفظ %d وثيقة معالجة في: %s", count, output_path)
        return count

    def iter_processed_jsonl(self, path: Path) -> Iterator[dict[str, Any]]:
        """قراءة ملف JSONL للوثائق أو الاستعلامات المعالجة."""
        with path.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    yield json.loads(line)

    def _normalize_text(self, text: str) -> str:
        normalized = text.lower() if self._config.lowercase else text
        if self._config.remove_punctuation:
            normalized = re.sub(r"[^\w\s]", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    def _tokenize(self, text: str) -> list[str]:
        """Tokenization باستخدام NLTK word_tokenize إذا كان متاحاً، وإلا Regex."""
        if self._config.use_nltk:
            try:
                from nltk.tokenize import word_tokenize
                return [t for t in word_tokenize(text) if t.isalpha()]
            except Exception:
                pass
        return re.findall(r"\b\w+\b", text)

    def _lemmatize_tokens_with_pos(self, tokens: list[str]) -> list[str]:
        """
        Lemmatization مع POS Tagging — مأخوذ من محاضرة Text Processing.
        يستخدم pos_tag لتحديد نوع الكلمة (فعل/اسم/صفة/ظرف)
        ثم يمرّره لـ WordNetLemmatizer للحصول على نتيجة دقيقة.

        مثال:
            "running" مع pos=VERB → "run"  ✅
            "running" بدون pos (NOUN افتراضي) → "running" ❌
        """
        if self._lemmatizer is None:
            return [self._lemmatize_token(t) for t in tokens]
        try:
            from nltk import pos_tag
            pos_tags = pos_tag(tokens)
            return [
                self._lemmatizer.lemmatize(word, pos=_get_wordnet_pos(tag))
                for word, tag in pos_tags
            ]
        except Exception:
            return [self._lemmatize_token(t) for t in tokens]

    def _lemmatize_token(self, token: str) -> str:
        """Lemmatization لكلمة واحدة بدون POS (Fallback)."""
        if self._lemmatizer is not None:
            try:
                return self._lemmatizer.lemmatize(token)
            except Exception:
                pass
        # Fallback: قواعد بسيطة
        if len(token) > 4 and token.endswith("ies"):
            return f"{token[:-3]}y"
        if len(token) > 3 and token.endswith("s"):
            return token[:-1]
        return token

    def _stem_token(self, token: str) -> str:
        """Stemming باستخدام NLTK PorterStemmer."""
        if self._stemmer is not None:
            try:
                return self._stemmer.stem(token)
            except Exception:
                pass
        # Fallback: حذف نهايات شائعة
        for suffix in ("ingly", "edly", "ing", "ed", "ly", "ment"):
            if len(token) > len(suffix) + 2 and token.endswith(suffix):
                return token[: -len(suffix)]
        return token


def main() -> None:
    """مثال سريع يقارن المعالجة القديمة والجديدة (NLTK)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service_nltk = PreprocessingService(PreprocessingConfig(use_nltk=True))
    service_legacy = PreprocessingService(PreprocessingConfig(use_nltk=False))

    test_queries = [
        "What is the best way to increase internet speed?",
        "running studies easily",
        "was were are is",
    ]

    print("\nمقارنة NLTK vs Legacy Preprocessing:")
    print("=" * 60)
    for q in test_queries:
        r_nltk = service_nltk.preprocess_query(q)
        r_legacy = service_legacy.preprocess_query(q)
        print(f"Query  : {q}")
        print(f"NLTK   : tokens={r_nltk.tokens} | stemmed={r_nltk.tokens_stemmed}")
        print(f"Legacy : tokens={r_legacy.tokens} | stemmed={r_legacy.tokens_stemmed}")
        print("-" * 60)


if __name__ == "__main__":
    main()
