"""Tests for --resume, --force, progress logs, 429 wait budget, and CODER_TPM_LIMIT."""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder import __main__ as coder_main  # noqa: E402
from coder.budget import BudgetTracker  # noqa: E402
from coder.llm import (  # noqa: E402
    HTTPSLLMClient,
    InputTokenPacer,
    LLMConfig,
    LLMError,
    LLMResponse,
    _parse_retry_wait_from_detail,
    load_config_from_env,
)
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
        return LLMResponse(text=item, input_tokens=200, output_tokens=50, cost_usd=0.0, provider="fake", model="fake")


def _extract_ok(dx: str = "Acute pyelonephritis") -> str:
    return json.dumps({
        "language": "en",
        "primary_diagnosis_en": dx,
        "alternative_names_en": ["kidney infection"],
        "supporting_terms_en": ["fever", "loin pain"],
        "negated_or_excluded": [],
        "history_only": [],
    })


def test_refuse_overwrite_force_and_resume(tmp_path: Path, capsys):
    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    inp.write_text(
        "\n".join([
            json.dumps({"id": "d1", "text": "acute pyelonephritis fever loin pain"}),
            json.dumps({"id": "d2", "text": "acute urticaria itchy raised wheals"}),
            json.dumps({"id": "d3", "text": "vulvovaginal thrush itchy discharge"}),
        ]) + "\n",
        encoding="utf-8",
    )
    # Existing output with d1 already written
    out.write_text(json.dumps({"id": "d1", "codes": ["GB51"]}) + "\n", encoding="utf-8")

    # Without --resume or --force, refuse to overwrite
    with pytest.raises(FileExistsError):
        coder_main.run_coder(inp, out, DEFAULT_MMS_PATH, client=None)

    rc = coder_main.main([str(inp), str(out)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "--resume" in err and "--force" in err
    # Original content untouched
    assert out.read_text(encoding="utf-8").strip() == json.dumps({"id": "d1", "codes": ["GB51"]})

    # --resume skips d1, appends d2 and d3, prints progress lines
    fake = _FakeClient([
        _extract_ok("Acute urticaria"),
        json.dumps({"codes": ["EB00.0"]}),
        LLMError("openai HTTP 500 (Internal Server Error)", retryable=True),  # d3 extract fails
        LLMError("openai HTTP 500 (Internal Server Error)", retryable=True),  # d3 select fails
    ])
    written = coder_main.run_coder(inp, out, DEFAULT_MMS_PATH, client=fake, concurrency=1, resume=True)
    assert written == 2
    err = capsys.readouterr().err
    assert "skipping 1 already-written ids" in err
    assert "[2/3] d2 ok" in err
    assert "[3/3] d3 fallback: llm_error" in err
    assert "fallback reasons: no_key=0, llm_error=1" in err

    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["id"] for r in rows] == ["d1", "d2", "d3"]
    assert rows[0]["codes"] == ["GB51"]
    assert rows[1]["codes"][0] == "EB00.0"

    # --force overwrites cleanly
    written2 = coder_main.run_coder(inp, out, DEFAULT_MMS_PATH, client=None, force=True, limit=1)
    assert written2 == 1
    rows2 = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["id"] for r in rows2] == ["d1"]


def test_dev_defaults_and_tpm_env(monkeypatch: pytest.MonkeyPatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CODER_PROVIDER", "OPENAI_BASE_URL", "CODER_TPM_LIMIT", "LLM_MAX_RETRIES", "LLM_MAX_WAIT_S"):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    cfg_prod = load_config_from_env()
    assert cfg_prod is not None
    assert cfg_prod.max_retries == 2
    assert cfg_prod.max_wait_s == pytest.approx(30.0)
    assert cfg_prod.tpm_limit is None

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("CODER_TPM_LIMIT", "6500")
    cfg_dev = load_config_from_env()
    assert cfg_dev is not None
    assert cfg_dev.max_retries == 6
    assert cfg_dev.max_wait_s == pytest.approx(90.0)
    assert cfg_dev.tpm_limit == 6500


def test_429_parses_body_wait_logs_sleep_and_respects_wait_budget(monkeypatch: pytest.MonkeyPatch, capsys):
    assert _parse_retry_wait_from_detail("Please try again in 22.7228s. Need more") == pytest.approx(22.7228)
    assert _parse_retry_wait_from_detail("no wait here") is None

    slept: list[float] = []
    monkeypatch.setattr("coder.llm.time.sleep", lambda s: slept.append(s))

    cfg = LLMConfig(
        provider="openai",
        api_key="sk-fake",
        extract_model="qwen/qwen3.8-27b",
        select_model="qwen/qwen3.8-27b",
        input_price_per_m=0.0,
        output_price_per_m=0.0,
        max_retries=6,
        max_wait_s=90.0,
        openai_url="https://api.groq.com/openai/v1/chat/completions",
        is_dev_endpoint=True,
    )
    client = HTTPSLLMClient(cfg, BudgetTracker())
    calls = {"n": 0}

    class _OkResp:
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '{"codes": ["1F40.Z"]}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_open(req, timeout=30.0):
        calls["n"] += 1
        if calls["n"] == 1:
            body = json.dumps({"error": {"message": "Rate limit reached. Please try again in 2.5s."}}).encode("utf-8")
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))
        return _OkResp()

    monkeypatch.setattr(client._opener, "open", fake_open)
    resp = client.complete("sys", "user", role="select")
    assert calls["n"] == 2
    assert json.loads(resp.text) == {"codes": ["1F40.Z"]}
    assert slept == [pytest.approx(3.0)]  # 2.5 + 0.5 safety cushion
    assert "HTTP 429, sleeping 3.0s" in capsys.readouterr().err

    # Exceeding max_wait_s raises LLMError instead of sleeping past budget
    cfg_tight = LLMConfig(
        provider="openai",
        api_key="sk-fake",
        extract_model="qwen/qwen3.8-27b",
        select_model="qwen/qwen3.8-27b",
        input_price_per_m=0.0,
        output_price_per_m=0.0,
        max_retries=6,
        max_wait_s=5.0,
        openai_url="https://api.groq.com/openai/v1/chat/completions",
        is_dev_endpoint=True,
    )
    client_tight = HTTPSLLMClient(cfg_tight, BudgetTracker())

    def fake_open_big_wait(req, timeout=30.0):
        body = json.dumps({"error": {"message": "Please try again in 22.0s."}}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))

    monkeypatch.setattr(client_tight._opener, "open", fake_open_big_wait)
    with pytest.raises(LLMError) as exc_info:
        client_tight.complete("sys", "user")
    assert exc_info.value.status_code == 429


def test_input_token_pacer_waits_adjusts_and_releases(monkeypatch: pytest.MonkeyPatch, capsys):
    now = {"t": 100.0}
    slept: list[float] = []

    def fake_monotonic():
        return now["t"]

    def fake_sleep(s: float):
        slept.append(s)
        now["t"] += s

    monkeypatch.setattr("coder.llm.time.monotonic", fake_monotonic)
    monkeypatch.setattr("coder.llm.time.sleep", fake_sleep)

    pacer = InputTokenPacer(tpm_limit=1000, window_s=60.0)
    r1 = pacer.acquire(600)
    pacer.adjust(r1, 700)
    # Requesting 500 needs 700+500 > 1000 -> must wait ~60.1s
    r2 = pacer.acquire(500)
    assert slept and slept[0] >= 60.0
    assert "TPM limit (1000/min): pacing, sleeping" in capsys.readouterr().err

    # Release frees capacity immediately without sleeping
    slept.clear()
    pacer.release(r2)
    r3 = pacer.acquire(800)
    assert r3 > r2
    assert slept == []
