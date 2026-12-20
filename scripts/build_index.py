"""Build a compact, deterministic leaf-only search index from WHO ICD-API JSON.

Reads data/mms-2026-01.json and data/raw_sources/who_api/*.json and writes
data/index/leaves_index.jsonl with one JSON object per MMS leaf code:
    {"code", "title", "parent_title", "synonyms"}

Synonyms contain deduplicated indexTerm labels plus inclusion labels where
present (excluding exact matches to title). Exclusions and definitions are
intentionally NOT included in this index version.

Usage:
    python scripts/build_index.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder.validate import DEFAULT_MMS_PATH, load_catalog  # noqa: E402

DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw_sources" / "who_api"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "index" / "leaves_index.jsonl"


def safe_filename(code: str) -> str:
    """Match scripts/fetch_who.py's filename mapping for leaf codes."""
    cleaned = code.strip().upper().replace("/", "_").replace("&", "_")
    return f"{cleaned}.json"


def _extract_label_text(item: Any) -> str:
    """Extract normalized text label from a WHO indexTerm/inclusion entry."""
    if not isinstance(item, dict):
        return ""
    label = item.get("label")
    if isinstance(label, dict):
        val = label.get("@value")
        if isinstance(val, str):
            return " ".join(val.split())
    elif isinstance(label, str):
        return " ".join(label.split())
    return ""


def extract_synonyms(
    raw_entity: dict[str, Any],
    title: str,
) -> tuple[list[str], int, int, bool]:
    """Return (deduped_synonyms, n_index_terms, n_inclusions, empty_index_term).

    Uses only indexTerm and inclusion labels (NEVER exclusion or definition).
    Deduplicates case-insensitively while preserving order, skipping exact
    duplicates of the leaf's own title.
    """
    seen: set[str] = set()
    title_key = " ".join(title.split()).casefold()
    if title_key:
        seen.add(title_key)

    synonyms: list[str] = []
    index_terms = raw_entity.get("indexTerm") or []
    inclusions = raw_entity.get("inclusion") or []
    empty_index_term = not any(_extract_label_text(x) for x in index_terms)

    n_idx = 0
    for item in index_terms:
        text = _extract_label_text(item)
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            synonyms.append(text)
            n_idx += 1

    n_incl = 0
    for item in inclusions:
        text = _extract_label_text(item)
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            synonyms.append(text)
            n_incl += 1

    return synonyms, n_idx, n_incl, empty_index_term


def build_index(
    mms_path: Path = DEFAULT_MMS_PATH,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_path: Path = DEFAULT_OUT_PATH,
) -> dict[str, Any]:
    """Build deterministic JSONL index and return summary statistics."""
    catalog = load_catalog(mms_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".jsonl.tmp")

    missing_raw: list[str] = []
    empty_index_terms: list[str] = []
    no_synonyms_total = 0
    total_index_terms_added = 0
    total_inclusions_added = 0
    total_leaves = 0

    with tmp_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        for code in sorted(catalog.leaf_codes):
            total_leaves += 1
            entry = catalog.by_code[code]
            title = " ".join(str(entry.get("title") or "").split())

            p = catalog.parent_map.get(code)
            parent_title = ""
            if p is not None:
                p_entry = catalog.get(p)
                if p_entry and p_entry.get("title"):
                    parent_title = " ".join(str(p_entry["title"]).split())

            raw_path = raw_dir / safe_filename(code)
            if not raw_path.is_file():
                missing_raw.append(code)
                synonyms: list[str] = []
            else:
                raw_entity = json.loads(raw_path.read_text(encoding="utf-8"))
                synonyms, n_idx, n_incl, is_empty_idx = extract_synonyms(raw_entity, title)
                total_index_terms_added += n_idx
                total_inclusions_added += n_incl
                if is_empty_idx:
                    empty_index_terms.append(code)

            if not synonyms:
                no_synonyms_total += 1

            record = {
                "code": code,
                "title": title,
                "parent_title": parent_title,
                "synonyms": synonyms,
            }
            out_fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    tmp_path.replace(out_path)
    size_bytes = out_path.stat().st_size
    return {
        "out_path": str(out_path),
        "leaves": total_leaves,
        "size_bytes": size_bytes,
        "size_mb": size_bytes / (1024 * 1024),
        "missing_raw": missing_raw,
        "empty_index_terms": empty_index_terms,
        "no_synonyms_total": no_synonyms_total,
        "total_index_terms_added": total_index_terms_added,
        "total_inclusions_added": total_inclusions_added,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build compact enriched ICD-11 leaf index")
    ap.add_argument("--mms", type=Path, default=DEFAULT_MMS_PATH)
    ap.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = ap.parse_args(argv)

    stats = build_index(args.mms, args.raw_dir, args.out)
    print(f"wrote {stats['leaves']} leaves to {stats['out_path']}")
    print(f"size: {stats['size_bytes']:,} bytes ({stats['size_mb']:.2f} MB)")
    print(f"missing raw files: {len(stats['missing_raw'])}")
    print(f"empty indexTerm lists: {len(stats['empty_index_terms'])}")
    print(f"leaves with zero synonyms (title fallback): {stats['no_synonyms_total']}")
    print(f"deduped indexTerms added: {stats['total_index_terms_added']:,}")
    print(f"deduped inclusions added: {stats['total_inclusions_added']:,}")
    if stats["missing_raw"]:
        sample = ", ".join(stats["missing_raw"][:20])
        print(f"missing raw sample: {sample}")
    if stats["empty_index_terms"]:
        sample = ", ".join(stats["empty_index_terms"][:20])
        print(f"empty indexTerm sample: {sample}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
