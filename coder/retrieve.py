"""Leaf-only weighted BM25 retriever over the compact enriched ICD-11 index.

Reads only data/index/leaves_index.jsonl (title, parent_title, deduplicated
synonyms derived from WHO ICD-API 2026-01 indexTerm + inclusion labels) at
runtime — no raw WHO files and no network access. Pure Python stdlib.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from coder.hierarchy import parent, z_sibling
from coder.validate import DEFAULT_MMS_PATH, load_catalog

DEFAULT_INDEX_PATH = Path(__file__).resolve().parent.parent / "data" / "index" / "leaves_index.jsonl"

# Default field weights: (title, synonyms, parent_title).
# Uniform (1.0, 1.0, 1.0) is simplest and outperformed down-weighted parent
# configs on recall@40 (0.750) and score.py (17.9/75) without tuning to dev.
DEFAULT_WEIGHTS: tuple[float, float, float] = (1.0, 1.0, 1.0)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Compact English stopword list (negation/context handled by LLM in Phase 3).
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
    """Inverted-index field-weighted Okapi BM25 over leaf MMS codes."""

    codes: tuple[str, ...]
    titles: tuple[str, ...]
    doc_lens: tuple[float, ...]
    avg_dl: float
    idf: dict[str, float]
    postings: dict[str, tuple[tuple[int, float], ...]]
    code_to_idx: dict[str, int]
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS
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


@lru_cache(maxsize=8)
def _build_index_cached(
    resolved_index_path: str,
    weights: tuple[float, float, float],
) -> BM25Index:
    w_title, w_syn, w_parent = weights
    index_path = Path(resolved_index_path)

    codes: list[str] = []
    titles: list[str] = []
    doc_lens: list[float] = []
    postings_acc: dict[str, list[tuple[int, float]]] = defaultdict(list)

    with index_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            code = str(record["code"])
            title = str(record.get("title") or "")
            parent_title = str(record.get("parent_title") or "")
            synonyms = record.get("synonyms") or []

            t_tokens = tokenize(title) if w_title > 0.0 else []
            s_tokens = tokenize(" ".join(synonyms)) if (w_syn > 0.0 and synonyms) else []
            p_tokens = tokenize(parent_title) if (w_parent > 0.0 and parent_title) else []

            tf_weighted: dict[str, float] = defaultdict(float)
            if w_title > 0.0:
                for tok, cnt in Counter(t_tokens).items():
                    tf_weighted[tok] += w_title * cnt
            if w_syn > 0.0 and s_tokens:
                for tok, cnt in Counter(s_tokens).items():
                    tf_weighted[tok] += w_syn * cnt
            if w_parent > 0.0 and p_tokens:
                for tok, cnt in Counter(p_tokens).items():
                    tf_weighted[tok] += w_parent * cnt

            wdl = w_title * len(t_tokens) + w_syn * len(s_tokens) + w_parent * len(p_tokens)
            doc_idx = len(codes)
            codes.append(code)
            titles.append(title)
            doc_lens.append(wdl)
            for term, wtf in tf_weighted.items():
                postings_acc[term].append((doc_idx, wtf))

    n_docs = len(codes)
    avg_dl = sum(doc_lens) / n_docs if n_docs else 0.0
    idf: dict[str, float] = {}
    postings: dict[str, tuple[tuple[int, float], ...]] = {}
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
        weights=weights,
    )


def get_index(
    index_path: str | Path | None = None,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> BM25Index:
    """Return the cached BM25Index loaded from data/index/leaves_index.jsonl."""
    path = Path(index_path) if index_path is not None else DEFAULT_INDEX_PATH
    w = (float(weights[0]), float(weights[1]), float(weights[2]))
    return _build_index_cached(str(path.resolve()), w)


def search(
    query_text: str,
    k: int = 40,
    mms_path: str | Path | None = None,
    index_path: str | Path | None = None,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    include_z_siblings: bool = True,
) -> list[tuple[str, str, float]]:
    """Search leaf ICD-11 codes using weighted BM25 over title + synonyms + parent title.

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

    resolved_mms = Path(mms_path) if mms_path is not None else DEFAULT_MMS_PATH
    catalog = load_catalog(resolved_mms)
    index = get_index(index_path=index_path, weights=weights)

    raw_scores = index.score_all(tokens)
    if not raw_scores:
        return []

    ranked_idxs = sorted(
        raw_scores.keys(),
        key=lambda idx: (-raw_scores[idx], index.codes[idx]),
    )
    results: list[tuple[str, str, float]] = [
        (index.codes[idx], index.titles[idx], float(raw_scores[idx]))
        for idx in ranked_idxs[:k]
        if index.codes[idx] in catalog.leaf_codes
    ]

    if include_z_siblings and k > 3:
        present = {code for code, _, _ in results}
        seen_parents: set[str] = set()
        z_extras: list[tuple[str, str, float]] = []
        max_z = min(8, max(1, k // 4))
        for code, _, _ in results:
            if len(z_extras) >= max_z:
                break
            p = parent(code, resolved_mms)
            if p is None or p in seen_parents:
                continue
            seen_parents.add(p)
            zs = z_sibling(code, resolved_mms)
            if zs is None or zs in present or zs not in catalog.leaf_codes:
                continue
            z_idx = index.code_to_idx.get(zs)
            z_score = float(raw_scores.get(z_idx, 0.0)) if z_idx is not None else 0.0
            z_extras.append((zs, str(catalog.by_code[zs].get("title") or ""), z_score))
            present.add(zs)

        if z_extras:
            keep_n = max(3, k - len(z_extras))
            results = results[:keep_n] + z_extras
            results = results[:k]

    return results
