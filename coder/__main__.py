"""ICD-11 MMS coder entrypoint.

Usage:
    python -m coder <input_jsonl> <output_jsonl>

Reads {"id", "text"} JSONL lines and immediately writes up to 3 valid ICD-11
MMS leaf codes per note, flushing after every line. Currently uses BM25
retrieval-only fallback (Phase 2b-A).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from coder.retrieve import get_index, search
from coder.validate import DEFAULT_MMS_PATH, load_catalog


def load_fallback_leaf_code(mms_path: Path) -> str:
    """Return a deterministic valid leaf stem code from the MMS catalog."""
    catalog = load_catalog(mms_path)
    if not catalog.leaf_codes:
        raise ValueError(f"No leaf codes found in {mms_path}")
    return sorted(catalog.leaf_codes)[0]


def predict_codes(text: object, mms_path: Path, fallback_code: str) -> list[str]:
    """Return 1-3 valid leaf codes for a note using BM25 retrieval fallback."""
    query = text if isinstance(text, str) else ""
    try:
        hits = search(query, k=3, mms_path=mms_path)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        print(f"warning: retrieval failed, using fallback code: {exc}", file=sys.stderr)
        return [fallback_code]

    catalog = load_catalog(mms_path)
    codes = [code for code, _title, _score in hits[:3] if catalog.is_leaf(code)]
    return codes if codes else [fallback_code]


def run_coder(input_path: Path, output_path: Path, mms_path: Path) -> int:
    """Stream input JSONL and flush one prediction line per unique input id."""
    fallback_code = load_fallback_leaf_code(mms_path)
    # Warm enriched BM25 index once before processing notes.
    get_index()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_ids: set[str] = set()

    with (
        input_path.open("r", encoding="utf-8", errors="replace") as in_fh,
        output_path.open("w", encoding="utf-8", newline="\n") as out_fh,
    ):
        for line_no, raw_line in enumerate(in_fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"warning: skipping malformed JSON at {input_path}:{line_no}: {exc}", file=sys.stderr)
                continue
            if not isinstance(record, dict):
                print(f"warning: skipping non-object JSON at {input_path}:{line_no}", file=sys.stderr)
                continue
            note_id = record.get("id")
            if note_id is None:
                print(f"warning: skipping line without id at {input_path}:{line_no}", file=sys.stderr)
                continue
            id_key = json.dumps(note_id, sort_keys=True, ensure_ascii=False)
            if id_key in seen_ids:
                print(f"warning: skipping duplicate id {note_id!r} at {input_path}:{line_no}", file=sys.stderr)
                continue
            seen_ids.add(id_key)

            codes = predict_codes(record.get("text"), mms_path, fallback_code)
            payload = {"id": note_id, "codes": codes}
            out_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            out_fh.flush()
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ICD-11 MMS coder (BM25 baseline)")
    parser.add_argument("input_path", type=Path, help="Input JSONL with {id, text}")
    parser.add_argument("output_path", type=Path, help="Output JSONL with {id, codes}")
    parser.add_argument(
        "--mms",
        type=Path,
        default=Path(os.environ.get("MMS_PATH", str(DEFAULT_MMS_PATH))),
        help="Path to mms-2026-01.json",
    )
    args = parser.parse_args(argv)
    count = run_coder(args.input_path, args.output_path, args.mms)
    print(f"wrote {count} predictions to {args.output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
