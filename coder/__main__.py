"""ICD-11 MMS coder entrypoint (two-call LLM pipeline with retrieval fallback).

Usage:
    python -m coder <input_jsonl> <output_jsonl> [--limit N] [--debug-dir DIR]

Reads {"id", "text"} JSONL lines and immediately writes up to 3 valid ICD-11
MMS leaf codes per unique input id, flushing after every completed line.
When no API key is set (or on any LLM/budget/time failure), falls back cleanly
to BM25 retrieval top-3.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from coder.budget import (
    DEFAULT_BUDGET_USD,
    DEFAULT_CONCURRENCY,
    DEFAULT_STOP_RATIO,
    DEFAULT_WALL_CLOCK_S,
    BudgetExceededError,
    BudgetTracker,
    TimeLimitExceededError,
)
from coder.extract import build_retrieval_query, extract_diagnosis
from coder.llm import LLMClient, LLMResponse, build_default_client
from coder.retrieve import DEFAULT_INDEX_PATH, get_index, search
from coder.select import select_codes
from coder.validate import DEFAULT_MMS_PATH, MMSCatalog, load_catalog, norm

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


class _NoteCountingClient:
    """Per-note proxy wrapping an LLMClient to record exact note token/cost totals."""

    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost_usd = 0.0
        self.calls = 0

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        role: str = "extract",
        max_tokens: int = 300,
        json_mode: bool = True,
    ) -> LLMResponse:
        resp = self._inner.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            role=role,
            max_tokens=max_tokens,
            json_mode=json_mode,
        )
        self.input_tokens += resp.input_tokens
        self.output_tokens += resp.output_tokens
        self.cost_usd += resp.cost_usd
        self.calls += 1
        return resp


def _safe_debug_filename(note_id: object) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(note_id)).strip("._") or "note"
    return f"{cleaned[:80]}.json"


def _write_debug_record(debug_dir: Path, payload: dict[str, Any]) -> None:
    debug_dir.mkdir(parents=True, exist_ok=True)
    out_path = debug_dir / _safe_debug_filename(payload["id"])
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    tmp_path.replace(out_path)


def load_fallback_leaf_code(mms_path: Path) -> str:
    """Return a deterministic valid leaf stem code from the MMS catalog."""
    catalog = load_catalog(mms_path)
    if not catalog.leaf_codes:
        raise ValueError(f"No leaf codes found in {mms_path}")
    return sorted(catalog.leaf_codes)[0]


def finalize_codes(
    selected: list[str] | None,
    retrieval_hits: list[tuple[str, str, float]],
    catalog: MMSCatalog,
    fallback_code: str,
) -> list[str]:
    """Validate leaf-only codes, dedupe, pad to 3 from retrieval, and guarantee >=1 code."""
    out: list[str] = []
    seen: set[str] = set()

    for raw in selected or []:
        c = norm(raw)
        if c is not None and c not in seen and catalog.is_leaf(c):
            seen.add(c)
            out.append(c)
            if len(out) >= 3:
                return out

    for code, _title, _score in retrieval_hits:
        c = norm(code)
        if c is not None and c not in seen and catalog.is_leaf(c):
            seen.add(c)
            out.append(c)
            if len(out) >= 3:
                return out

    return out if out else [fallback_code]


def _safe_search(
    query: str,
    k: int,
    mms_path: Path,
    index_path: Path,
    include_z_siblings: bool = True,
) -> list[tuple[str, str, float]]:
    try:
        return search(
            query,
            k=k,
            mms_path=mms_path,
            index_path=index_path,
            include_z_siblings=include_z_siblings,
        )
    except TypeError:
        # Support tests/callers that monkeypatch search(query, k=..., mms_path=...).
        return search(query, k=k, mms_path=mms_path)
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        print(f"warning: retrieval failed, using fallback code: {exc}", file=sys.stderr)
        return []


def _code_note_with_debug(
    note_id: object,
    text: object,
    mms_path: Path,
    index_path: Path,
    fallback_code: str,
    client: LLMClient | None = None,
    budget: BudgetTracker | None = None,
) -> tuple[list[str], dict[str, Any]]:
    catalog = load_catalog(mms_path)
    raw_note = text if isinstance(text, str) else ""
    if not raw_note.strip():
        final_codes = [fallback_code]
        return final_codes, {
            "id": note_id,
            "extracted": None,
            "retrieval_query": "",
            "candidates": [],
            "selected_raw": None,
            "final_codes": final_codes,
            "used_fallback": True,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    # Retrieval-only path when no LLM client or budget/time guard already tripped.
    if client is None or (budget is not None and not budget.check_can_call()[0]):
        hits = _safe_search(raw_note, k=3, mms_path=mms_path, index_path=index_path)
        final_codes = finalize_codes(None, hits, catalog, fallback_code)
        return final_codes, {
            "id": note_id,
            "extracted": None,
            "retrieval_query": raw_note,
            "candidates": [{"code": c, "title": t, "score": s} for c, t, s in hits],
            "selected_raw": None,
            "final_codes": final_codes,
            "used_fallback": True,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    meter = _NoteCountingClient(client)
    extracted: dict[str, Any] | None = None
    guarded = False
    try:
        extracted = extract_diagnosis(raw_note, meter)
    except (BudgetExceededError, TimeLimitExceededError):
        guarded = True

    query = build_retrieval_query(extracted, raw_note)
    candidates = _safe_search(
        query,
        k=40,
        mms_path=mms_path,
        index_path=index_path,
        include_z_siblings=True,
    )

    selected: list[str] | None = None
    if not guarded and candidates and (budget is None or budget.check_can_call()[0]):
        try:
            selected = select_codes(
                note_text=raw_note,
                extracted=extracted,
                candidates=candidates,
                client=meter,
                mms_path=mms_path,
                index_path=index_path,
            )
        except (BudgetExceededError, TimeLimitExceededError):
            selected = None

    final_codes = finalize_codes(selected, candidates, catalog, fallback_code)
    debug_info = {
        "id": note_id,
        "extracted": extracted,
        "retrieval_query": query,
        "candidates": [{"code": c, "title": t, "score": s} for c, t, s in candidates],
        "selected_raw": selected,
        "final_codes": final_codes,
        "used_fallback": selected is None,
        "calls": meter.calls,
        "input_tokens": meter.input_tokens,
        "output_tokens": meter.output_tokens,
        "cost_usd": meter.cost_usd,
    }
    return final_codes, debug_info


def code_note(
    text: object,
    mms_path: Path,
    index_path: Path,
    fallback_code: str,
    client: LLMClient | None = None,
    budget: BudgetTracker | None = None,
) -> list[str]:
    """Code a single note via extract -> retrieve(40) -> select, with full fallback."""
    codes, _debug = _code_note_with_debug(
        note_id="",
        text=text,
        mms_path=mms_path,
        index_path=index_path,
        fallback_code=fallback_code,
        client=client,
        budget=budget,
    )
    return codes


def _read_unique_records(input_path: Path, limit: int | None = None) -> list[tuple[Any, Any]]:
    records: list[tuple[Any, Any]] = []
    seen_ids: set[str] = set()
    with input_path.open("r", encoding="utf-8", errors="replace") as in_fh:
        for line_no, raw_line in enumerate(in_fh, 1):
            if limit is not None and len(records) >= limit:
                break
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
            records.append((note_id, record.get("text")))
    return records


def run_coder(
    input_path: Path,
    output_path: Path,
    mms_path: Path = DEFAULT_MMS_PATH,
    index_path: Path = DEFAULT_INDEX_PATH,
    client: LLMClient | None = None,
    budget: BudgetTracker | None = None,
    concurrency: int | None = None,
    use_env_client: bool = False,
    limit: int | None = None,
    debug_dir: Path | None = None,
) -> int:
    """Stream predictions for every unique input id, flushing each line immediately."""
    fallback_code = load_fallback_leaf_code(mms_path)
    get_index(index_path=index_path)

    if budget is None:
        budget = BudgetTracker(
            max_budget_usd=float(os.environ.get("CODER_BUDGET_USD", str(DEFAULT_BUDGET_USD))),
            stop_ratio=float(os.environ.get("CODER_BUDGET_STOP_RATIO", str(DEFAULT_STOP_RATIO))),
            wall_clock_limit_s=float(os.environ.get("CODER_WALL_CLOCK_MINUTES", str(DEFAULT_WALL_CLOCK_S / 60.0))) * 60.0,
        )
    if client is None and use_env_client:
        client = build_default_client(budget)

    workers = concurrency if concurrency is not None else int(os.environ.get("CODER_CONCURRENCY", str(DEFAULT_CONCURRENCY)))
    workers = max(1, workers)

    if limit is not None and limit < 0:
        limit = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    seen_ids: set[str] = set()

    with output_path.open("w", encoding="utf-8", newline="\n") as out_fh:
        if client is None or workers == 1:
            with input_path.open("r", encoding="utf-8", errors="replace") as in_fh:
                for line_no, raw_line in enumerate(in_fh, 1):
                    if limit is not None and written >= limit:
                        break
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

                    codes, debug_info = _code_note_with_debug(
                        note_id=note_id,
                        text=record.get("text"),
                        mms_path=mms_path,
                        index_path=index_path,
                        fallback_code=fallback_code,
                        client=client,
                        budget=budget,
                    )
                    if debug_dir is not None:
                        _write_debug_record(debug_dir, debug_info)
                    out_fh.write(json.dumps({"id": note_id, "codes": codes}, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    written += 1
        else:
            records = _read_unique_records(input_path, limit=limit)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_id = {
                    pool.submit(
                        _code_note_with_debug,
                        note_id,
                        text,
                        mms_path,
                        index_path,
                        fallback_code,
                        client,
                        budget,
                    ): note_id
                    for note_id, text in records
                }
                for fut in as_completed(future_to_id):
                    note_id = future_to_id[fut]
                    try:
                        codes, debug_info = fut.result()
                    except Exception as exc:  # pragma: no cover - defensive runtime guard
                        print(f"warning: coding failed for {note_id!r}: {exc}", file=sys.stderr)
                        codes = [fallback_code]
                        debug_info = {
                            "id": note_id,
                            "extracted": None,
                            "retrieval_query": "",
                            "candidates": [],
                            "selected_raw": None,
                            "final_codes": codes,
                            "used_fallback": True,
                            "calls": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cost_usd": 0.0,
                        }
                    if debug_dir is not None:
                        _write_debug_record(debug_dir, debug_info)
                    out_fh.write(json.dumps({"id": note_id, "codes": codes}, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    written += 1

    summary = budget.summary()
    summary["notes_written"] = written
    summary["concurrency"] = workers
    cfg = getattr(client, "config", None)
    if cfg is not None:
        summary["provider"] = cfg.provider
        summary["extract_model"] = cfg.extract_model
        summary["select_model"] = cfg.select_model
        summary["is_dev_endpoint"] = cfg.is_dev_endpoint

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)
        (debug_dir / "_run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )

    if client is not None:
        per_note = summary["cost_usd"] / written if written else 0.0
        print(
            f"llm summary: calls={summary['calls']} retries={summary['retries']} "
            f"in_tok={summary['input_tokens']} out_tok={summary['output_tokens']} "
            f"cost=${summary['cost_usd']:.4f} (${per_note:.5f}/note) "
            f"elapsed={summary['elapsed_s']:.1f}s stopped={summary['stopped_reason']}",
            file=sys.stderr,
        )
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ICD-11 MMS coder")
    parser.add_argument("input_path", type=Path, help="Input JSONL with {id, text}")
    parser.add_argument("output_path", type=Path, help="Output JSONL with {id, codes}")
    parser.add_argument(
        "--mms",
        type=Path,
        default=Path(os.environ.get("MMS_PATH", str(DEFAULT_MMS_PATH))),
        help="Path to mms-2026-01.json",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path(os.environ.get("INDEX_PATH", str(DEFAULT_INDEX_PATH))),
        help="Path to data/index/leaves_index.jsonl",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N unique notes")
    parser.add_argument("--debug-dir", type=Path, default=None, help="Write per-note debug JSON files here")
    args = parser.parse_args(argv)
    count = run_coder(
        args.input_path,
        args.output_path,
        mms_path=args.mms,
        index_path=args.index,
        use_env_client=True,
        limit=args.limit,
        debug_dir=args.debug_dir,
    )
    print(f"wrote {count} predictions to {args.output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
