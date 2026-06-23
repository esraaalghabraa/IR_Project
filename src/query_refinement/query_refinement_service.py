"""خدمة مستقلة لتحسين استعلام المستخدم قبل تمريره إلى أنظمة البحث."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from difflib import get_close_matches
from typing import Mapping, TypedDict

logger = logging.getLogger(__name__)


def _load_nltk_vocabulary() -> set[str]:
    """
    تحميل قاموس NLTK (236,736 كلمة إنجليزية) كمجموعة lowercase.
    يُعيد مجموعة فارغة إذا لم تكن NLTK مثبّتة.
    """
    try:
        from nltk.corpus import words as nltk_words
        vocab = {w.lower() for w in nltk_words.words()}
        logger.info("تم تحميل قاموس NLTK: %d كلمة", len(vocab))
        return vocab
    except Exception as exc:
        logger.warning("تعذّر تحميل قاموس NLTK، سيُستخدم القاموس المدمج: %s", exc)
        return set()


_STOP_WORDS_FOR_SYNONYMS: frozenset[str] = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "doing",
    "have", "has", "had", "having",
    "will", "would", "shall", "should", "may", "might", "must", "can", "could",
    "i", "me", "my", "we", "our", "you", "your", "he", "his", "she", "her",
    "it", "its", "they", "their", "them",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "and", "or", "but", "not", "nor", "so", "yet",
    "at", "by", "for", "in", "of", "on", "to", "up", "as", "if",
    "this", "that", "these", "those", "with", "from", "into", "than",
})


def _get_wordnet_synonyms(word: str, max_synonyms: int = 2) -> list[str]:
    """
    استرجاع مرادفات كلمة من WordNet — أول Synset فقط (المعنى الأشيع).
    يُعيد كلمات مفردة فقط (بدون مسافات أو شرطة سفلية).
    """
    try:
        from nltk.corpus import wordnet
        synsets = wordnet.synsets(word)
        if not synsets:
            return []

        synonyms: list[str] = []
        first_synset = synsets[0]
        for lemma in first_synset.lemmas():
            raw = lemma.name().lower()
            if "_" in raw or " " in raw or "-" in raw:
                continue
            if raw == word or len(raw) < 3:
                continue
            synonyms.append(raw)
            if len(synonyms) >= max_synonyms:
                break
        return synonyms
    except Exception:
        return []


DEFAULT_QUERY_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "quora": ("question", "answer", "community", "platform"),
    "vpn": ("virtual", "private", "network"),
    "internet": ("web", "online", "connection"),
    "investment": ("invest", "stock", "market"),
    "job": ("career", "work", "employment"),
    "education": ("learning", "school", "university"),
    "ml": ("machine", "learning", "algorithm"),
    "ai": ("artificial", "intelligence"),
    "nlp": ("natural", "language", "processing"),
    "db": ("database", "data"),
}

DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "fast": ("quick", "rapid"),
    "increase": ("improve", "boost"),
    "important": ("essential", "significant"),
    "buy": ("purchase",),
    "car": ("automobile", "vehicle"),
    "job": ("work", "career"),
    "question": ("query",),
    "answer": ("response",),
    "begin": ("start",),
    "finish": ("end", "complete"),
    "hard": ("difficult",),
    "easy": ("simple",),
    "big": ("large",),
    "small": ("tiny", "little"),
    "good": ("excellent", "great"),
    "bad": ("poor",),
    "make": ("create", "build"),
    "use": ("utilize",),
}

DEFAULT_VOCABULARY: set[str] = {
    "quora", "question", "answer", "moderator", "internet",
    "connection", "vpn", "investment", "invest", "share",
    "stock", "market", "education", "important", "increase",
    "speed", "career", "job", "work", "python", "data",
    "search", "retrieval",
}


class QueryRefinementResult(TypedDict):
    """نتيجة تحسين الاستعلام الجاهزة للاستخدام في محركات البحث."""

    original_query: str
    refined_query: str


@dataclass(frozen=True)
class QueryRefinementConfig:
    """إعدادات تقنيات تحسين الاستعلام."""

    enable_query_expansion: bool = True
    enable_synonym_expansion: bool = True
    enable_spell_correction: bool = True
    use_nltk_vocabulary: bool = True
    use_wordnet_synonyms: bool = True
    lowercase: bool = True
    spelling_cutoff: float = 0.82
    max_expansion_terms_per_token: int = 2
    expansion_terms: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: DEFAULT_QUERY_EXPANSIONS
    )
    synonym_map: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: DEFAULT_SYNONYMS
    )
    vocabulary: set[str] = field(default_factory=lambda: set(DEFAULT_VOCABULARY))

    def __post_init__(self) -> None:
        if not 0 <= self.spelling_cutoff <= 1:
            raise ValueError(
                f"spelling_cutoff must be between 0 and 1, got {self.spelling_cutoff}"
            )
        if self.max_expansion_terms_per_token < 0:
            raise ValueError(
                "max_expansion_terms_per_token must be non-negative, "
                f"got {self.max_expansion_terms_per_token}"
            )


class QueryRefinementService:
    """طبقة SOA لتحسين الاستعلام قبل TF-IDF أو BM25 أو Embeddings أو Hybrid."""

    def __init__(self, config: QueryRefinementConfig | None = None) -> None:
        self._config = config or QueryRefinementConfig()
        self._vocabulary = self._build_vocabulary()
        self._vocab_list: list[str] | None = None

    @property
    def config(self) -> QueryRefinementConfig:
        return self._config

    def refine_query(self, query: str) -> QueryRefinementResult:
        """تحسين الاستعلام وفق التقنيات المفعلة في Config."""
        self._validate_query(query)

        original_query = query.strip()
        refined_query = original_query.lower() if self._config.lowercase else original_query

        if self._config.enable_spell_correction:
            refined_query = self.correct_spelling(refined_query)
        if self._config.enable_query_expansion:
            refined_query = self.expand_query(refined_query)
        if self._config.enable_synonym_expansion:
            refined_query = self.add_synonyms(refined_query)

        refined_query = self._join_unique_terms(self._tokenize(refined_query))
        logger.info("Query refinement: %s -> %s", original_query, refined_query)

        return {
            "original_query": original_query,
            "refined_query": refined_query,
        }

    def expand_query(self, query: str) -> str:
        """إضافة مصطلحات توسعة عامة للاستعلام."""
        self._validate_query(query)
        terms = self._tokenize(query)
        expanded_terms: list[str] = []

        for term in terms:
            expanded_terms.append(term)
            extra_terms = self._config.expansion_terms.get(term, ())
            expanded_terms.extend(
                extra_terms[: self._config.max_expansion_terms_per_token]
            )

        return self._join_unique_terms(expanded_terms)

    def correct_spelling(self, query: str) -> str:
        """
        تصحيح إملائي باستخدام قاموس NLTK (236K كلمة) إذا كان متاحاً،
        أو القاموس المدمج كاحتياطي.
        """
        self._validate_query(query)
        corrected_terms = [
            self._correct_term(term)
            for term in self._tokenize(query)
        ]
        return " ".join(corrected_terms)

    def add_synonyms(self, query: str) -> str:
        """
        إضافة مرادفات باستخدام WordNet إذا كان متاحاً،
        ثم القاموس المدمج.
        """
        self._validate_query(query)
        terms = self._tokenize(query)
        expanded_terms: list[str] = []

        for term in terms:
            expanded_terms.append(term)
            synonyms = self._get_synonyms_for_term(term)
            expanded_terms.extend(synonyms[: self._config.max_expansion_terms_per_token])

        return self._join_unique_terms(expanded_terms)

    def _get_synonyms_for_term(self, term: str) -> list[str]:
        """WordNet أولاً ثم القاموس المدمج كاحتياطي. يتجاوز الكلمات القصيرة والـ stop words."""
        if len(term) <= 2:
            return []
        if term.lower() in _STOP_WORDS_FOR_SYNONYMS:
            return []

        if self._config.use_wordnet_synonyms:
            wn_synonyms = _get_wordnet_synonyms(term, self._config.max_expansion_terms_per_token)
            if wn_synonyms:
                return wn_synonyms

        static_synonyms = self._config.synonym_map.get(term, ())
        return list(static_synonyms)

    def _correct_term(self, term: str) -> str:
        if term in self._vocabulary or len(term) <= 2:
            return term

        candidates = self._get_length_filtered_vocab(len(term))
        matches = get_close_matches(
            word=term,
            possibilities=candidates,
            n=1,
            cutoff=self._config.spelling_cutoff,
        )
        corrected = matches[0] if matches else term
        if corrected != term:
            logger.debug("Spell correction: %s → %s", term, corrected)
        return corrected

    def _get_length_filtered_vocab(self, word_len: int) -> list[str]:
        """
        تصفية القاموس بالكلمات ذات الطول المشابه (±2 حرف) لتسريع المطابقة.
        """
        margin = 2
        return [
            w for w in self._vocabulary
            if abs(len(w) - word_len) <= margin
        ]

    def _build_vocabulary(self) -> set[str]:
        vocab = set(self._config.vocabulary)
        vocab.update(self._config.expansion_terms.keys())
        vocab.update(self._config.synonym_map.keys())

        for terms in self._config.expansion_terms.values():
            vocab.update(terms)
        for synonyms in self._config.synonym_map.values():
            vocab.update(synonyms)

        if self._config.use_nltk_vocabulary:
            nltk_vocab = _load_nltk_vocabulary()
            if nltk_vocab:
                vocab.update(nltk_vocab)
                return {term.lower() for term in vocab}

        return {term.lower() for term in vocab}

    def _tokenize(self, query: str) -> list[str]:
        return re.findall(r"\b\w+\b", query.lower() if self._config.lowercase else query)

    def _join_unique_terms(self, terms: list[str]) -> str:
        unique_terms: list[str] = []
        seen_terms: set[str] = set()

        for term in terms:
            if term in seen_terms:
                continue
            seen_terms.add(term)
            unique_terms.append(term)

        return " ".join(unique_terms)

    def _validate_query(self, query: str) -> None:
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")


def main() -> None:
    """عرض أمثلة قبل وبعد تحسين الاستعلام."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    service = QueryRefinementService()

    examples = [
        "quora answr",
        "increase internet speed vpn",
        "important job education",
        "mahcine leraning algoritm",
        "investmnt strategi",
        "how to becme a programer",
    ]

    print("\nQuery Refinement Examples (NLTK + WordNet):")
    print("=" * 55)
    for query in examples:
        result = service.refine_query(query)
        print(f"Before: {result['original_query']}")
        print(f"After : {result['refined_query']}")
        print("-" * 55)


if __name__ == "__main__":
    main()
