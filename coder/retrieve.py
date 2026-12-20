"""Leaf-only BM25 retriever over ICD-11 MMS titles and parent titles.

Pure Python standard-library implementation (Okapi BM25 with an inverted index)
so the Docker runtime image needs no extra retrieval dependencies.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from coder.hierarchy import parent, z_sibling
from coder.validate import DEFAULT_MMS_PATH, load_catalog

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Compact English stopword list (keeps negation/clinical tokens minimal here;
# LLM extraction handles negation and context in Phase 3).
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "did", "do", "does", "done", "for", "from", "had", "has",
        "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
        "may", "me", "might", "more", "most", "my", "myself", "no", "nor", "not",
        "now", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
        "out", "over", "own", "same", "shall", "she", "should", "so", "some",
        "such", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to", "too",
        "under", "until", "up", "very", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with", "would",
        "yet", "you", "your", "yours",
    }
)


def tokenize(text: object) -> list[str]:
    """Lowercase, strip punctuation, and drop stopwords / 1-char tokens."""
    if not isinstance(text, str):
        return []
    return [
        tok
        for tok in _TOKEN_RE.findall(text.lower())
        if len(tok) > 1 and tok not in STOPWORDS
    ]


@dataclass(frozen=True)
class BM25Index:
    """Inverted-index Okapi BM25 over leaf MMS codes."""

    codes: tuple[str, ...]
    titles: tuple[str, ...]
    doc_lens: tuple[int, ...]
    avg_dl: float
    idf: dict[str, float]
    postings: dict[str, tuple[tuple[int, int], ...]]
    code_to_idx: dict[str, int]
    k1: float = 1.5
    b: float = 0.75

    def score_all(self, query_tokens: list[str]) -> dict[int, float]:
        """Return {doc_idx: bm25_score} for all documents matching any query token."""
        if not query_tokens or self.avg_dl <= 0.0:
            return {}
        q_counts = Counter(query_tokens)
        scores: dict[int, float] = defaultdict(float)
        k1 = self.k1
        b = self.b
        avg_dl = self.avg_dl
        doc_lens = self.doc_lens

        for term, _qtf in q_counts.items():
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for doc_idx, tf in posting:
                dl = doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / avg_dl)
                scores[doc_idx] += idf * (tf * (k1 + 1.0)) / denom
        return scores


def _build_doc_text(code: str, title: str, mms_path: Path) -> str:
    """Build index text for a leaf code: title + immediate parent title."""
    p = parent(code, mms_path)
    if p is not None:
        parent_entry = load_catalog(mms_path).get(p)
        if parent_entry and parent_entry.get("title"):
            return f"{title} {parent_entry['title']}"
    return title


@lru_cache(maxsize=4)
def _build_index_cached(resolved_path: str) -> BM25Index:
    path = Path(resolved_path)
    catalog = load_catalog(path)

    codes: list[str] = []
    titles: list[str] = []
    doc_lens: list[int] = []
    postings_acc: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for code in sorted(catalog.leaf_codes):
        entry = catalog.by_code[code]
        title = str(entry.get("title") or "")
        tokens = tokenize(_build_doc_text(code, title, path))
        doc_idx = len(codes)
        codes.append(code)
        titles.append(title)
        doc_lens.append(len(tokens))
        tf_counts = Counter(tokens)
        for term, tf in tf_counts.items():
            postings_acc[term].append((doc_idx, tf))

    n_docs = len(codes)
    avg_dl = sum(doc_lens) / n_docs if n_docs else 0.0
    idf: dict[str, float] = {}
    postings: dict[str, tuple[tuple[int, int], ...]] = {}
    for term, plist in postings_acc.items():
        df = len(plist)
        idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        postings[term] = tuple(plist)

    code_to_idx = {c: i for i, c in enumerate(codes)}
    return BM25Index(
        codes=tuple(codes),
        titles=tuple(titles),
        doc_lens=tuple(doc_lens),
        avg_dl=avg_dl,
        idf=idf,
        postings=postings,
        code_to_idx=code_to_idx,
    )


def get_index(mms_path: str | Path | None = None) -> BM25Index:
    """Return the cached BM25Index for the given MMS catalog path."""
    path = Path(mms_path) if mms_path is not None else DEFAULT_MMS_PATH
    return _build_index_cached(str(path.resolve()))


def search(
    query_text: str,
    k: int = 40,
    mms_path: str | Path | None = None,
    include_z_siblings: bool = True,
) -> list[tuple[str, str, float]]:
    """Search leaf ICD-11 codes using BM25 over title + parent title.

    Returns up to k tuples of (code, title, score), highest score first.
    Always returns leaf-only codes. When include_z_siblings is True and k > 3,
    ensures the unspecified 'Z' sibling (z_sibling) of the top-scoring parents
    is included within the top-k candidate list without displacing ranks 1-3.
    """
    if k <= 0:
        return []
    tokens = tokenize(query_text)
    if not tokens:
        return []

    path = Path(mms_path) if mms_path is not None else DEFAULT_MMS_PATH
    catalog = load_catalog(path)
    index = get_index(path)

    raw_scores = index.score_all(tokens)
    if not raw_scores:
        return []

    ranked_idxs = sorted(
        raw_scores.keys(),
        key=lambda idx: (-raw_scores[idx], index.codes[idx]),
    )
    top_idxs = ranked_idxs[:k]
    results: list[tuple[str, str, float]] = [
        (index.codes[idx], index.titles[idx], float(raw_scores[idx]))
        for idx in top_idxs
    ]

    if include_z_siblings and k > 3:
        present = {code for code, _, _ in results}
        seen_parents: set[str] = set()
        z_extras: list[tuple[str, str, float]] = []
        max_z = min(8, max(1, k // 4))
        for code, _, _ in results:
            if len(z_extras) >= max_z:
                break
            p = parent(code, path)
            if p is None or p in seen_parents:
                continue
            seen_parents.add(p)
            zs = z_sibling(code, path)
            if zs is None or zs in present or zs not in catalog.leaf_codes:
                continue
            z_idx = index.code_to_idx.get(zs)
            z_score = float(raw_scores.get(z_idx, 0.0)) if z_idx is not None else 0.0
            z_extras.append((zs, str(catalog.by_code[zs].get("title") or ""), z_score))
            present.add(zs)

        if z_extras:
            # Keep at least the top 3 direct matches untouched.
            keep_n = max(3, k - len(z_extras))
            results = results[:keep_n] + z_extras
            results = results[:k]

    return results
