"""Phase 0/1 dummy coder entrypoint.

Usage:
    python -m coder <input_jsonl> <output_jsonl>

Reads {"id", "text"} JSONL lines and immediately writes one valid ICD-11 MMS
leaf code per note, flushing after every line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from coder.validate import DEFAULT_MMS_PATH, load_catalog


def load_first_leaf_code(mms_path: Path) -> str:
    """Return a deterministic valid leaf stem code from the MMS catalog."""
    catalog = load_catalog(mms_path)
    if not catalog.leaf_codes:
        raise ValueError(f"No leaf codes found in {mms_path}")
    return sorted(catalog.leaf_codes)[0]


def run_dummy(input_path: Path, output_path: Path, mms_path: Path) -> int:
    """Stream input JSONL and flush one valid leaf prediction per note."""
    fallback_code = load_first_leaf_code(mms_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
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
            note_id = record.get("id")
            if note_id is None:
                print(f"warning: skipping line without id at {input_path}:{line_no}", file=sys.stderr)
                continue
            payload = {"id": note_id, "codes": [fallback_code]}
            out_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            out_fh.flush()
            written += 1
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ICD-11 MMS coder (dummy baseline)")
    parser.add_argument("input_path", type=Path, help="Input JSONL with {id, text}")
    parser.add_argument("output_path", type=Path, help="Output JSONL with {id, codes}")
    parser.add_argument(
        "--mms",
        type=Path,
        default=Path(os.environ.get("MMS_PATH", str(DEFAULT_MMS_PATH))),
        help="Path to mms-2026-01.json",
    )
    args = parser.parse_args(argv)
    count = run_dummy(args.input_path, args.output_path, args.mms)
    print(f"wrote {count} predictions to {args.output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
