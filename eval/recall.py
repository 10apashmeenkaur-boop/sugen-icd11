"""Evaluate retrieval recall@K on a gold JSONL file using coder.retrieve.search().

Usage:
    python eval/recall.py --gold eval/dev_notes.jsonl --mms data/mms-2026-01.json
    python eval/recall.py --weights 2,1.5,0.5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder.retrieve import DEFAULT_INDEX_PATH, DEFAULT_WEIGHTS, get_index, search  # noqa: E402
from coder.validate import DEFAULT_MMS_PATH, norm  # noqa: E402

KS = (3, 10, 20, 40)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_weights(raw: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise SystemExit("--weights must have 3 comma-separated floats: title,synonyms,parent")
    return (parts[0], parts[1], parts[2])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=REPO_ROOT / "eval" / "dev_notes.jsonl")
    ap.add_argument("--mms", type=Path, default=DEFAULT_MMS_PATH)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX_PATH)
    ap.add_argument("--weights", type=str, default=",".join(str(x) for x in DEFAULT_WEIGHTS))
    ap.add_argument("--no-z-siblings", action="store_true", help="Disable z_sibling injection")
    args = ap.parse_args(argv)

    weights = parse_weights(args.weights)

    t_build0 = time.perf_counter()
    idx = get_index(index_path=args.index, weights=weights)
    t_build = time.perf_counter() - t_build0

    rows = load_jsonl(args.gold)
    hits = {k: 0 for k in KS}
    top1 = 0
    by_style: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, **{f"r{k}": 0 for k in KS}})
    max_k = max(KS)

    t_q0 = time.perf_counter()
    for row in rows:
        gold = {norm(c) for c in row.get("gold", [])}
        gold.discard(None)
        results = search(
            row.get("text", ""),
            k=max_k,
            mms_path=args.mms,
            index_path=args.index,
            weights=weights,
            include_z_siblings=not args.no_z_siblings,
        )
        codes = [c for c, _t, _s in results]
        style = str(row.get("style", "unknown"))
        by_style[style]["n"] += 1
        if codes and codes[0] in gold:
            top1 += 1
        for k in KS:
            if any(c in gold for c in codes[:k]):
                hits[k] += 1
                by_style[style][f"r{k}"] += 1
    t_q = time.perf_counter() - t_q0

    n = len(rows)
    print(f"index: {args.index.name}  docs={len(idx.codes)}  weights={weights}  build={t_build:.2f}s  query={t_q:.2f}s ({t_q / n * 1000:.1f} ms/note)")
    print(f"notes: {n}  z_siblings: {not args.no_z_siblings}")
    print(f"top1: {top1}/{n} ({top1 / n:.3f})")
    for k in KS:
        print(f"recall@{k:<2d}: {hits[k]:>2d}/{n} ({hits[k] / n:.3f})")
    print("by style:")
    for style in sorted(by_style):
        st = by_style[style]
        sn = st["n"]
        parts = "  ".join(f"r@{k}={st[f'r{k}'] / sn:.3f}" for k in KS)
        print(f"  {style:<20s} n={sn:<2d}  {parts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
