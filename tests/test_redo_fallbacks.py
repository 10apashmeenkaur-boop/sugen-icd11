"""Tests for --redo-fallbacks in coder.__main__."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder import __main__ as coder_main  # noqa: E402
from coder.llm import LLMError, LLMResponse  # noqa: E402
from coder.validate import DEFAULT_MMS_PATH  # noqa: E402


class _FakeClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str, role: str = "extract", max_tokens: int = 300, json_mode: bool = True) -> LLMResponse:
        self.calls += 1
        item = self._responses.pop(0) if self._responses else '{"codes": []}'
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, input_tokens=150, output_tokens=40, cost_usd=0.0, provider="fake", model="fake")


def _extract_ok(dx: str) -> str:
    return json.dumps({
        "language": "en",
        "primary_diagnosis_en": dx,
        "alternative_names_en": [dx],
        "supporting_terms_en": [],
        "negated_or_excluded": [],
        "history_only": [],
    })


def test_redo_fallbacks_backs_up_strips_and_reruns_only_target_ids(tmp_path: Path, capsys):
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "dev_60.jsonl"
    dbg = tmp_path / "debug"
    dbg.mkdir()

    inp.write_text(
        "\n".join([
            json.dumps({"id": "n1", "text": "good note kept untouched"}),
            json.dumps({"id": "n2", "text": "acute pyelonephritis fever loin pain"}),
            json.dumps({"id": "n3", "text": "acute urticaria itchy raised wheals"}),
        ]) + "\n",
        encoding="utf-8",
    )
    original_lines = [
        {"id": "n1", "codes": ["1F40.Z", "1F40.0", "1F40.Y"]},
        {"id": "n2", "codes": ["1A00"]},
        {"id": "n3", "codes": ["1A00"]},
    ]
    original_text = "\n".join(json.dumps(r) for r in original_lines) + "\n"
    out.write_text(original_text, encoding="utf-8")

    # n1: ok (must stay untouched)
    (dbg / "n1.json").write_text(
        json.dumps({"id": "n1", "used_fallback": False, "extracted": {"primary_diagnosis_en": "malaria"}}),
        encoding="utf-8",
    )
    # n2: used_fallback=True
    (dbg / "n2.json").write_text(
        json.dumps({"id": "n2", "used_fallback": True, "extracted": {"primary_diagnosis_en": "pyelo"}}),
        encoding="utf-8",
    )
    # n3: used_fallback=False, BUT extracted is null -> must also be redone
    (dbg / "n3.json").write_text(
        json.dumps({"id": "n3", "used_fallback": False, "extracted": None}),
        encoding="utf-8",
    )
    (dbg / "_run_summary.json").write_text(json.dumps({"calls": 3}), encoding="utf-8")

    # n2 succeeds; n3 hits LLMError on both extract and select -> still_fallback=1
    fake = _FakeClient([
        _extract_ok("Acute pyelonephritis"),
        json.dumps({"codes": ["GB51"]}),
        LLMError("openai HTTP 429 (Too Many Requests)", retryable=True, status_code=429),
        LLMError("openai HTTP 429 (Too Many Requests)", retryable=True, status_code=429),
    ])

    count = coder_main.run_coder(
        inp,
        out,
        DEFAULT_MMS_PATH,
        client=fake,
        concurrency=1,
        debug_dir=dbg,
        redo_fallbacks=True,
    )
    assert count == 2
    assert fake.calls == 4

    # Backup matches original output file exactly
    bak = tmp_path / "dev_60.jsonl.bak"
    assert bak.is_file()
    assert bak.read_text(encoding="utf-8") == original_text

    # n1 preserved verbatim, n2 updated with GB51, n3 re-run
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["id"] for r in rows] == ["n1", "n2", "n3"]
    assert rows[0]["codes"] == ["1F40.Z", "1F40.0", "1F40.Y"]
    assert rows[1]["codes"][0] == "GB51"

    n2_dbg = json.loads((dbg / "n2.json").read_text(encoding="utf-8"))
    assert n2_dbg["used_fallback"] is False
    n3_dbg = json.loads((dbg / "n3.json").read_text(encoding="utf-8"))
    assert n3_dbg["used_fallback"] is True
    assert n3_dbg["fallback_reason"] == "llm_error"

    err = capsys.readouterr().err
    assert "[1/2] n2 ok" in err
    assert "[2/2] n3 fallback: llm_error" in err
    assert "redo-fallbacks summary: redone=2, still_fallback=1 (llm_error=1)" in err


def test_redo_fallbacks_no_op_and_validation(tmp_path: Path, capsys):
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    dbg = tmp_path / "dbg"
    dbg.mkdir()
    inp.write_text(json.dumps({"id": "n1", "text": "malaria"}) + "\n", encoding="utf-8")
    out.write_text(json.dumps({"id": "n1", "codes": ["1F40.Z"]}) + "\n", encoding="utf-8")
    (dbg / "n1.json").write_text(
        json.dumps({"id": "n1", "used_fallback": False, "extracted": {"primary_diagnosis_en": "malaria"}}),
        encoding="utf-8",
    )

    count = coder_main.run_coder(inp, out, DEFAULT_MMS_PATH, client=None, debug_dir=dbg, redo_fallbacks=True)
    assert count == 0
    assert not (tmp_path / "out.jsonl.bak").exists()
    assert "redo-fallbacks summary: redone=0, still_fallback=0" in capsys.readouterr().err

    # Missing debug_dir fails cleanly via CLI
    rc = coder_main.main([str(inp), str(out), "--redo-fallbacks"])
    assert rc == 1
    assert "--debug-dir" in capsys.readouterr().err

    # Missing output file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        coder_main.run_coder(inp, tmp_path / "missing.jsonl", DEFAULT_MMS_PATH, debug_dir=dbg, redo_fallbacks=True)
