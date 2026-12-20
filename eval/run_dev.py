"""Summarize a dev evaluation run from predictions.jsonl and --debug-dir.

Usage:
    python eval/run_dev.py --gold eval/dev_notes.jsonl --pred out/dev_preds.jsonl --debug-dir debug/dev
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder.validate import DEFAULT_MMS_PATH, norm  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_debug_records(debug_dir: Path | None) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    by_id: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] | None = None
    if debug_dir is None or not debug_dir.is_dir():
        return by_id, summary
    for p in sorted(debug_dir.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "_run_summary.json":
            summary = obj
        elif isinstance(obj, dict) and obj.get("id") is not None:
            by_id[str(obj["id"])] = obj
    return by_id, summary


def analyze_run(
    gold_path: Path,
    pred_path: Path,
    mms_path: Path = DEFAULT_MMS_PATH,
    debug_dir: Path | None = None,
) -> dict[str, Any]:
    gold_rows = _load_jsonl(gold_path)
    pred_rows = _load_jsonl(pred_path)
    preds: dict[str, list[str]] = {}
    for p in pred_rows:
        pid = str(p.get("id"))
        if pid not in preds:
            codes = [norm(c) for c in (p.get("codes") or [])[:3]]
            preds[pid] = [c for c in codes if c is not None]

    debug_by_id, summary = _load_debug_records(debug_dir)

    by_style: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "top1": 0, "top3": 0})
    selector_misses: list[dict[str, Any]] = []
    retrieval_misses: list[dict[str, Any]] = []
    in_tok_sum = 0
    out_tok_sum = 0
    cost_sum = 0.0
    fallback_count = 0

    evaluated_gold = [g for g in gold_rows if str(g["id"]) in preds]
    # If running on a full eval, evaluate all gold rows; if --limit subset, show matched count too.
    rows_for_style = evaluated_gold if evaluated_gold else gold_rows

    for g in rows_for_style:
        gid = str(g["id"])
        gset = {norm(c) for c in g.get("gold", [])}
        gset.discard(None)
        pcodes = preds.get(gid, [])
        top1 = bool(pcodes) and pcodes[0] in gset
        top3 = any(c in gset for c in pcodes)

        style = str(g.get("style", "unknown"))
        by_style[style]["n"] += 1
        by_style[style]["top1"] += int(top1)
        by_style[style]["top3"] += int(top3)

        dbg = debug_by_id.get(gid)
        if dbg is None:
            continue

        in_tok_sum += int(dbg.get("input_tokens") or 0)
        out_tok_sum += int(dbg.get("output_tokens") or 0)
        cost_sum += float(dbg.get("cost_usd") or 0.0)
        if dbg.get("used_fallback"):
            fallback_count += 1

        cands = [norm(c.get("code")) for c in (dbg.get("candidates") or [])]
        cand_rank = next((i + 1 for i, c in enumerate(cands) if c in gset), None)
        extracted = dbg.get("extracted") or {}
        primary = extracted.get("primary_diagnosis_en") if isinstance(extracted, dict) else None

        if cand_rank is None:
            retrieval_misses.append({
                "id": gid,
                "style": style,
                "gold": sorted(gset),
                "pred": pcodes,
                "primary_diagnosis_en": primary,
                "retrieval_query": dbg.get("retrieval_query", ""),
                "top3_cands": [c for c in cands[:3] if c is not None],
            })
        elif not top1:
            selector_misses.append({
                "id": gid,
                "style": style,
                "gold": sorted(gset),
                "pred": pcodes,
                "cand_rank": cand_rank,
                "in_top3": top3,
                "used_fallback": bool(dbg.get("used_fallback")),
                "primary_diagnosis_en": primary,
            })

    total_in = int(summary["input_tokens"]) if summary and int(summary.get("input_tokens") or 0) > 0 else in_tok_sum
    total_out = int(summary["output_tokens"]) if summary and int(summary.get("output_tokens") or 0) > 0 else out_tok_sum
    total_cost = float(summary["cost_usd"]) if summary and float(summary.get("cost_usd") or 0.0) > 0.0 else cost_sum
    elapsed_s = float(summary["elapsed_s"]) if summary and "elapsed_s" in summary else None

    return {
        "gold_total": len(gold_rows),
        "pred_matched": len(evaluated_gold),
        "by_style": dict(sorted(by_style.items())),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": total_cost,
        "elapsed_s": elapsed_s,
        "fallback_count": fallback_count,
        "summary": summary,
        "selector_misses": selector_misses,
        "retrieval_misses": retrieval_misses,
    }


def print_report(report: dict[str, Any]) -> None:
    print(f"matched predictions: {report['pred_matched']}/{report['gold_total']}")
    print("by style:")
    for style, st in report["by_style"].items():
        n = st["n"]
        t1 = st["top1"] / n if n else 0.0
        t3 = st["top3"] / n if n else 0.0
        print(f"  {style:<20s} n={n:<2d}  top1={st['top1']}/{n} ({t1:.3f})  top3={st['top3']}/{n} ({t3:.3f})")

    total_tok = report["total_input_tokens"] + report["total_output_tokens"]
    elapsed_str = f"{report['elapsed_s']:.1f}s" if report["elapsed_s"] is not None else "n/a"
    print(
        f"tokens: in={report['total_input_tokens']} out={report['total_output_tokens']} total={total_tok}  "
        f"cost=${report['total_cost_usd']:.4f}  elapsed={elapsed_str}  fallbacks={report['fallback_count']}"
    )
    summary = report.get("summary")
    if summary:
        model_info = summary.get("extract_model") or summary.get("select_model")
        if model_info:
            print(
                f"provider={summary.get('provider')} extract={summary.get('extract_model')} "
                f"select={summary.get('select_model')} calls={summary.get('calls')} "
                f"retries={summary.get('retries')} stopped={summary.get('stopped_reason')}"
            )

    sel_misses = report["selector_misses"]
    print(f"\n(a) Gold IN candidates, selector did NOT pick as top-1 ({len(sel_misses)}):")
    for m in sel_misses:
        top3_tag = "in-top3" if m["in_top3"] else "missed-top3"
        fb_tag = " [fallback]" if m["used_fallback"] else ""
        print(
            f"  {m['id']} ({m['style']}) gold={m['gold']} rank={m['cand_rank']} "
            f"pred={m['pred']} [{top3_tag}]{fb_tag} dx={m['primary_diagnosis_en']!r}"
        )

    ret_misses = report["retrieval_misses"]
    print(f"\n(b) Gold NOT in candidates at all ({len(ret_misses)}):")
    for m in ret_misses:
        q = (m["retrieval_query"] or "")[:90]
        print(
            f"  {m['id']} ({m['style']}) gold={m['gold']} pred={m['pred']} "
            f"top3_cands={m['top3_cands']} dx={m['primary_diagnosis_en']!r} q={q!r}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyze a dev coding run")
    ap.add_argument("--gold", type=Path, default=REPO_ROOT / "eval" / "dev_notes.jsonl")
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--mms", type=Path, default=DEFAULT_MMS_PATH)
    ap.add_argument("--debug-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    print("=== score.py ===")
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "eval" / "score.py"), "--gold", str(args.gold), "--pred", str(args.pred), "--mms", str(args.mms)],
        check=True,
    )
    print("\n=== run_dev.py breakdown ===")
    report = analyze_run(args.gold, args.pred, args.mms, args.debug_dir)
    print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
