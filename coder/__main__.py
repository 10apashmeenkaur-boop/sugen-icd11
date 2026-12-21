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
import shutil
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
from coder.llm import (
    LLMClient,
    LLMResponse,
    build_default_client,
    check_llm_connection,
    endpoint_host,
    load_config_from_env,
    redact_secrets,
)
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
            "fallback_reason": "empty_note",
            "error": None,
            "extract_error": None,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    # Retrieval-only path when no LLM client or budget/time guard already tripped.
    if client is None:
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
            "fallback_reason": "no_key",
            "error": None,
            "extract_error": None,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }

    if budget is not None:
        allowed, guard_reason = budget.check_can_call()
        if not allowed:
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
                "fallback_reason": guard_reason or "budget",
                "error": None,
                "extract_error": None,
                "calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            }

    meter = _NoteCountingClient(client)
    extracted: dict[str, Any] | None = None
    extract_errors: list[tuple[str, str]] = []
    select_errors: list[tuple[str, str]] = []
    guarded_reason: str | None = None
    try:
        extracted = extract_diagnosis(raw_note, meter, error_sink=extract_errors)
    except BudgetExceededError as exc:
        guarded_reason = "budget"
        extract_errors.append(("budget", redact_secrets(exc)))
    except TimeLimitExceededError as exc:
        guarded_reason = "timeout"
        extract_errors.append(("timeout", redact_secrets(exc)))

    query = build_retrieval_query(extracted, raw_note)
    candidates = _safe_search(
        query,
        k=40,
        mms_path=mms_path,
        index_path=index_path,
        include_z_siblings=True,
    )

    selected: list[str] | None = None
    if guarded_reason is None and candidates:
        if budget is not None:
            allowed, guard_reason = budget.check_can_call()
            if not allowed:
                guarded_reason = "budget" if guard_reason == "budget" else "timeout"
        if guarded_reason is None:
            try:
                selected = select_codes(
                    note_text=raw_note,
                    extracted=extracted,
                    candidates=candidates,
                    client=meter,
                    mms_path=mms_path,
                    index_path=index_path,
                    error_sink=select_errors,
                )
            except BudgetExceededError as exc:
                guarded_reason = "budget"
                select_errors.append(("budget", redact_secrets(exc)))
            except TimeLimitExceededError as exc:
                guarded_reason = "timeout"
                select_errors.append(("timeout", redact_secrets(exc)))

    fallback_reason: str | None = None
    error_msg: str | None = None
    extract_error_msg = redact_secrets(extract_errors[-1][1]) if extract_errors else None
    if selected is None:
        if guarded_reason is not None:
            fallback_reason = guarded_reason
            if select_errors:
                error_msg = redact_secrets(select_errors[-1][1])
            elif extract_errors:
                error_msg = extract_error_msg
        elif select_errors:
            fallback_reason = select_errors[-1][0]
            error_msg = redact_secrets(select_errors[-1][1])
        elif extract_errors:
            fallback_reason = extract_errors[-1][0]
            error_msg = extract_error_msg
        elif not candidates:
            fallback_reason = "no_candidates"
        else:
            fallback_reason = "llm_error"

    final_codes = finalize_codes(selected, candidates, catalog, fallback_code)
    debug_info = {
        "id": note_id,
        "extracted": extracted,
        "retrieval_query": query,
        "candidates": [{"code": c, "title": t, "score": s} for c, t, s in candidates],
        "selected_raw": selected,
        "final_codes": final_codes,
        "used_fallback": selected is None,
        "fallback_reason": fallback_reason,
        "error": error_msg,
        "extract_error": extract_error_msg,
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


def _load_existing_ids(output_path: Path) -> set[str]:
    """Read already-written prediction IDs from output_path (ignoring bad/blank tail lines)."""
    seen: set[str] = set()
    if not output_path.is_file():
        return seen
    with output_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("id") is not None:
                seen.add(json.dumps(obj["id"], sort_keys=True, ensure_ascii=False))
    return seen


def _id_key(note_id: object) -> str:
    return json.dumps(note_id, sort_keys=True, ensure_ascii=False)


def _find_fallback_ids(debug_dir: Path) -> set[str]:
    """Return canonical id keys whose debug JSON has used_fallback=True or extracted=None."""
    redo: set[str] = set()
    for p in sorted(debug_dir.glob("*.json")):
        if p.name == "_run_summary.json":
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(obj, dict) or obj.get("id") is None:
            continue
        if obj.get("used_fallback") is True or obj.get("extracted") is None:
            redo.add(_id_key(obj["id"]))
    return redo


def _strip_ids_from_jsonl(output_path: Path, drop_keys: set[str]) -> int:
    """Atomically remove lines whose id is in drop_keys from output_path."""
    kept: list[str] = []
    removed = 0
    with output_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                kept.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")
                continue
            if isinstance(obj, dict) and obj.get("id") is not None and _id_key(obj["id"]) in drop_keys:
                removed += 1
                continue
            kept.append(raw_line if raw_line.endswith("\n") else raw_line + "\n")
    tmp_path = output_path.with_name(output_path.name + ".tmp")
    tmp_path.write_text("".join(kept), encoding="utf-8", newline="\n")
    tmp_path.replace(output_path)
    return removed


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
    resume: bool = False,
    force: bool = False,
    redo_fallbacks: bool = False,
) -> int:
    """Stream predictions for every unique input id, flushing each line immediately.

    Refuses to overwrite an existing non-empty output file unless resume=True
    (appends missing ids), redo_fallbacks=True (backs up, removes fallback ids
    from debug_dir, and re-runs them), or force=True (overwrites).
    """
    if redo_fallbacks:
        if debug_dir is None or not debug_dir.is_dir():
            raise ValueError("--redo-fallbacks requires an existing --debug-dir")
        if not output_path.is_file():
            raise FileNotFoundError(f"--redo-fallbacks requires an existing output file: {output_path}")

    output_exists_nonempty = output_path.is_file() and output_path.stat().st_size > 0
    if output_exists_nonempty and not resume and not force and not redo_fallbacks:
        raise FileExistsError(
            f"Refusing to overwrite existing non-empty output file: {output_path}. "
            "Pass --resume to append remaining ids or --force to overwrite."
        )

    all_records = _read_unique_records(input_path, limit=limit)
    already_done = 0

    if redo_fallbacks:
        assert debug_dir is not None
        redo_ids = _find_fallback_ids(debug_dir)
        records = [(note_id, text) for note_id, text in all_records if _id_key(note_id) in redo_ids]
        total_target = len(records)
        if not records:
            print("redo-fallbacks summary: redone=0, still_fallback=0", file=sys.stderr, flush=True)
            return 0
        bak_path = output_path.with_name(output_path.name + ".bak")
        shutil.copy2(output_path, bak_path)
        removed = _strip_ids_from_jsonl(output_path, {_id_key(note_id) for note_id, _text in records})
        print(
            f"redo-fallbacks: backup={bak_path}, removed={removed} lines, re-running {len(records)} ids",
            file=sys.stderr,
            flush=True,
        )
        file_mode = "a"
    else:
        existing_ids = _load_existing_ids(output_path) if resume else set()
        total_target = len(all_records)
        records = [
            (note_id, text)
            for note_id, text in all_records
            if _id_key(note_id) not in existing_ids
        ]
        already_done = total_target - len(records)
        file_mode = "a" if resume and output_exists_nonempty else "w"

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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    still_fallback = 0
    reason_counts: dict[str, int] = {
        "no_key": 0,
        "llm_error": 0,
        "budget": 0,
        "timeout": 0,
        "exception": 0,
        "bad_json": 0,
    }
    first_error: str | None = None

    def _record_and_log(note_id: object, dbg: dict[str, Any]) -> None:
        nonlocal first_error, still_fallback
        reason = dbg.get("fallback_reason")
        if reason:
            still_fallback += 1
            count_key = "timeout" if reason == "wall_clock" else reason
            if count_key in reason_counts:
                reason_counts[count_key] += 1
        err = dbg.get("error") or dbg.get("extract_error")
        if err and first_error is None:
            first_error = redact_secrets(err)
        if debug_dir is not None:
            _write_debug_record(debug_dir, dbg)
        status = f"fallback: {reason}" if reason else "ok"
        print(f"[{already_done + written + 1}/{total_target}] {note_id} {status}", file=sys.stderr, flush=True)

    if resume and already_done > 0:
        print(
            f"resuming {output_path}: skipping {already_done} already-written ids, {len(records)} remaining",
            file=sys.stderr,
            flush=True,
        )

    with output_path.open(file_mode, encoding="utf-8", newline="\n") as out_fh:
        if client is None or workers == 1:
            for note_id, text in records:
                try:
                    codes, debug_info = _code_note_with_debug(
                        note_id=note_id,
                        text=text,
                        mms_path=mms_path,
                        index_path=index_path,
                        fallback_code=fallback_code,
                        client=client,
                        budget=budget,
                    )
                except Exception as exc:  # pragma: no cover - defensive runtime guard
                    err_text = redact_secrets(f"{type(exc).__name__}: {exc}")
                    print(f"warning: coding failed for {note_id!r}: {err_text}", file=sys.stderr)
                    codes = [fallback_code]
                    debug_info = {
                        "id": note_id,
                        "extracted": None,
                        "retrieval_query": "",
                        "candidates": [],
                        "selected_raw": None,
                        "final_codes": codes,
                        "used_fallback": True,
                        "fallback_reason": "exception",
                        "error": err_text,
                        "extract_error": None,
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "cost_usd": 0.0,
                    }
                _record_and_log(note_id, debug_info)
                out_fh.write(json.dumps({"id": note_id, "codes": codes}, ensure_ascii=False) + "\n")
                out_fh.flush()
                written += 1
        else:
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
                        err_text = redact_secrets(f"{type(exc).__name__}: {exc}")
                        print(f"warning: coding failed for {note_id!r}: {err_text}", file=sys.stderr)
                        codes = [fallback_code]
                        debug_info = {
                            "id": note_id,
                            "extracted": None,
                            "retrieval_query": "",
                            "candidates": [],
                            "selected_raw": None,
                            "final_codes": codes,
                            "used_fallback": True,
                            "fallback_reason": "exception",
                            "error": err_text,
                            "extract_error": None,
                            "calls": 0,
                            "input_tokens": 0,
                            "output_tokens": 0,
                            "cost_usd": 0.0,
                        }
                    _record_and_log(note_id, debug_info)
                    out_fh.write(json.dumps({"id": note_id, "codes": codes}, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    written += 1

    summary = budget.summary()
    summary["notes_written"] = written
    summary["notes_skipped_resume"] = already_done
    summary["concurrency"] = workers
    summary["fallback_reasons"] = reason_counts
    summary["first_error"] = first_error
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
    if redo_fallbacks:
        nonzero = ", ".join(f"{k}={v}" for k, v in reason_counts.items() if v > 0)
        suffix = f" ({nonzero})" if nonzero else ""
        print(
            f"redo-fallbacks summary: redone={written}, still_fallback={still_fallback}{suffix}",
            file=sys.stderr,
            flush=True,
        )
    if any(reason_counts.values()) or first_error:
        extra = f", bad_json={reason_counts['bad_json']}" if reason_counts["bad_json"] else ""
        print(
            f"fallback reasons: no_key={reason_counts['no_key']}, "
            f"llm_error={reason_counts['llm_error']}, "
            f"budget={reason_counts['budget']}, "
            f"timeout={reason_counts['timeout']}, "
            f"exception={reason_counts['exception']}{extra}",
            file=sys.stderr,
        )
        if first_error:
            print(f"first error: {first_error}", file=sys.stderr)
    return written


def run_check_llm() -> int:
    """Make one tiny diagnostic LLM call and report ok or redacted error."""
    cfg = load_config_from_env()
    if cfg is None:
        print("no_key: OPENAI_API_KEY and ANTHROPIC_API_KEY are not set", file=sys.stderr)
        return 1
    host = endpoint_host(cfg)
    budget = BudgetTracker(
        max_budget_usd=float(os.environ.get("CODER_BUDGET_USD", str(DEFAULT_BUDGET_USD))),
        stop_ratio=float(os.environ.get("CODER_BUDGET_STOP_RATIO", str(DEFAULT_STOP_RATIO))),
        wall_clock_limit_s=float(os.environ.get("CODER_WALL_CLOCK_MINUTES", str(DEFAULT_WALL_CLOCK_S / 60.0))) * 60.0,
    )
    from coder.llm import HTTPSLLMClient

    client = HTTPSLLMClient(cfg, budget)
    ok, detail = check_llm_connection(client)
    print(f"host={host} model={cfg.extract_model} provider={cfg.provider}")
    print(detail)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ICD-11 MMS coder")
    parser.add_argument("input_path", type=Path, nargs="?", help="Input JSONL with {id, text}")
    parser.add_argument("output_path", type=Path, nargs="?", help="Output JSONL with {id, codes}")
    parser.add_argument("--check-llm", action="store_true", help="Run one tiny LLM connectivity check and exit")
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
    parser.add_argument("--resume", action="store_true", help="Skip ids already in output_path and append remaining notes")
    parser.add_argument("--force", action="store_true", help="Overwrite output_path if it already exists and is non-empty")
    parser.add_argument(
        "--redo-fallbacks",
        action="store_true",
        help="Back up output_path, remove fallback/null-extract ids from --debug-dir, and re-run them",
    )
    args = parser.parse_args(argv)
    if args.check_llm:
        return run_check_llm()
    if args.input_path is None or args.output_path is None:
        parser.error("input_path and output_path are required unless --check-llm is given")
    try:
        count = run_coder(
            args.input_path,
            args.output_path,
            mms_path=args.mms,
            index_path=args.index,
            use_env_client=True,
            limit=args.limit,
            debug_dir=args.debug_dir,
            resume=args.resume,
            force=args.force,
            redo_fallbacks=args.redo_fallbacks,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {count} predictions to {args.output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
