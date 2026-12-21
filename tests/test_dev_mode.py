"""Tests for Phase 3b dev-only endpoint, --limit, --debug-dir, and eval/run_dev.py."""
from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder import __main__ as coder_main  # noqa: E402
from coder.budget import BudgetTracker  # noqa: E402
from coder.llm import (  # noqa: E402
    DEFAULT_OPENAI_INPUT_PRICE_PER_M,
    DEFAULT_OPENAI_OUTPUT_PRICE_PER_M,
    OPENAI_URL,
    HTTPSLLMClient,
    LLMConfig,
    LLMResponse,
    _normalize_openai_url,
    _parse_retry_after,
    load_config_from_env,
)
from coder.validate import DEFAULT_MMS_PATH  # noqa: E402
from eval.run_dev import analyze_run  # noqa: E402


class FakeDevClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete(self, system_prompt: str, user_prompt: str, role: str = "extract", max_tokens: int = 300, json_mode: bool = True) -> LLMResponse:
        self.calls += 1
        text = self._responses.pop(0) if self._responses else '{"codes": []}'
        return LLMResponse(
            text=text,
            input_tokens=400,
            output_tokens=80,
            cost_usd=0.0,
            provider="openai",
            model="fake-dev-model",
        )


def test_openai_base_url_default_vs_dev_mode(monkeypatch: pytest.MonkeyPatch, capsys):
    for k in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "CODER_PROVIDER",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OPENAI_INPUT_PRICE_PER_M",
        "OPENAI_OUTPUT_PRICE_PER_M",
    ):
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    cfg_default = load_config_from_env()
    assert cfg_default is not None
    assert cfg_default.openai_url == OPENAI_URL
    assert cfg_default.is_dev_endpoint is False
    assert cfg_default.input_price_per_m == DEFAULT_OPENAI_INPUT_PRICE_PER_M
    assert cfg_default.output_price_per_m == DEFAULT_OPENAI_OUTPUT_PRICE_PER_M
    assert "DEV MODE" not in capsys.readouterr().err

    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("OPENAI_MODEL", "openai/gpt-oss-20b")
    cfg_dev = load_config_from_env()
    assert cfg_dev is not None
    assert cfg_dev.openai_url == "https://api.groq.com/openai/v1/chat/completions"
    assert cfg_dev.is_dev_endpoint is True
    assert cfg_dev.extract_model == "openai/gpt-oss-20b"
    assert cfg_dev.input_price_per_m == 0.0
    assert cfg_dev.output_price_per_m == 0.0
    assert "DEV MODE: non-OpenAI endpoint, not for submission" in capsys.readouterr().err

    # Explicit price env vars override the 0.0 dev default
    monkeypatch.setenv("OPENAI_INPUT_PRICE_PER_M", "0.20")
    monkeypatch.setenv("OPENAI_OUTPUT_PRICE_PER_M", "0.60")
    cfg_dev_priced = load_config_from_env()
    assert cfg_dev_priced is not None
    assert cfg_dev_priced.input_price_per_m == pytest.approx(0.20)
    assert cfg_dev_priced.output_price_per_m == pytest.approx(0.60)
    assert _normalize_openai_url("https://example.com/v1/chat/completions/") == "https://example.com/v1/chat/completions"


def test_retry_after_float_and_429_on_custom_base_url(monkeypatch: pytest.MonkeyPatch):
    assert _parse_retry_after("2.5") == pytest.approx(2.5)
    assert _parse_retry_after("120") == pytest.approx(90.0)
    assert _parse_retry_after("not-a-number") is None

    slept: list[float] = []
    monkeypatch.setattr("coder.llm.time.sleep", lambda s: slept.append(s))

    cfg = LLMConfig(
        provider="openai",
        api_key="sk-fake",
        extract_model="fake-groq",
        select_model="fake-groq",
        input_price_per_m=0.0,
        output_price_per_m=0.0,
        max_retries=2,
        openai_url="https://api.groq.com/openai/v1/chat/completions",
        is_dev_endpoint=True,
    )
    client = HTTPSLLMClient(cfg, BudgetTracker())
    seen_urls: list[str] = []

    class _FakeResp:
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '{"codes": ["1F40.Z"]}'}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_open(req, timeout=30.0):
        seen_urls.append(req.full_url)
        if len(seen_urls) == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                {"Retry-After": "1.75"},
                io.BytesIO(b""),
            )
        return _FakeResp()

    monkeypatch.setattr(client._opener, "open", fake_open)
    resp = client.complete("sys", "user", role="select")
    assert seen_urls == [
        "https://api.groq.com/openai/v1/chat/completions",
        "https://api.groq.com/openai/v1/chat/completions",
    ]
    assert slept == [pytest.approx(2.25)]  # 1.75 + 0.5s safety cushion
    assert resp.cost_usd == 0.0


def test_limit_debug_dir_and_run_dev_report(tmp_path: Path):
    gold_path = tmp_path / "gold.jsonl"
    out_path = tmp_path / "preds.jsonl"
    debug_dir = tmp_path / "debug"

    gold_rows = [
        {"id": "g1", "text": "vulvovaginal thrush itchy curd discharge", "gold": ["1F23.10"], "style": "short_consult"},
        {"id": "g2", "text": "completely unrelated xyzzyspoon text", "gold": ["1A07.Z"], "style": "typed_consult"},
        {"id": "g3", "text": "should be skipped by limit", "gold": ["1F40.Z"], "style": "ambient_transcript"},
    ]
    gold_path.write_text("\n".join(json.dumps(r) for r in gold_rows) + "\n", encoding="utf-8")

    # g1: gold 1F23.10 IS in candidates, selector picks wrong candidate (forces selector miss)
    # g2: extractor returns unrelated term, gold 1A07.Z NOT in candidates (forces retrieval miss)
    fake = FakeDevClient([
        json.dumps({
            "language": "en",
            "primary_diagnosis_en": "Vulvovaginal candidosis",
            "alternative_names_en": ["vaginal thrush"],
            "supporting_terms_en": ["curd discharge"],
            "negated_or_excluded": [],
            "history_only": [],
        }),
        json.dumps({"codes": ["1F23.1Z"]}),  # valid candidate sibling, not gold 1F23.10
        json.dumps({
            "language": "en",
            "primary_diagnosis_en": "xyzzyspoon syndrome",
            "alternative_names_en": ["qqqwwwzzz"],
            "supporting_terms_en": [],
            "negated_or_excluded": [],
            "history_only": [],
        }),
        json.dumps({"codes": []}),
    ])

    budget = BudgetTracker()
    count = coder_main.run_coder(
        gold_path,
        out_path,
        DEFAULT_MMS_PATH,
        client=fake,
        budget=budget,
        concurrency=1,
        limit=2,
        debug_dir=debug_dir,
    )
    assert count == 2
    assert (debug_dir / "g1.json").is_file()
    assert (debug_dir / "g2.json").is_file()
    assert not (debug_dir / "g3.json").exists()
    assert (debug_dir / "_run_summary.json").is_file()

    g1_dbg = json.loads((debug_dir / "g1.json").read_text(encoding="utf-8"))
    assert g1_dbg["input_tokens"] == 800
    assert g1_dbg["output_tokens"] == 160
    assert g1_dbg["extracted"]["primary_diagnosis_en"] == "Vulvovaginal candidosis"
    assert len(g1_dbg["candidates"]) >= 1

    report = analyze_run(gold_path, out_path, DEFAULT_MMS_PATH, debug_dir=debug_dir)
    assert report["pred_matched"] == 2
    assert [m["id"] for m in report["selector_misses"]] == ["g1"]
    assert [m["id"] for m in report["retrieval_misses"]] == ["g2"]
    # g1: 2 calls (800 in / 160 out); g2: extract + select empty + 1 retry = 3 calls (1200 in / 240 out)
    assert report["total_input_tokens"] == 2000
    assert report["total_output_tokens"] == 400


def test_env_client_with_custom_base_url_is_called_and_errors_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys,
):
    fake_secret = "gsk_TESTSECRET1234567890"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("OPENAI_MODEL", "fake-deprecated-model")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CODER_PROVIDER", raising=False)

    seen_urls: list[str] = []

    def fake_opener_404(self, req, timeout=30.0):
        seen_urls.append(req.full_url)
        body = json.dumps({
            "error": {"message": f"model decommissioned (bad key {fake_secret})"}
        }).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(body))

    import urllib.request
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_opener_404)

    inp = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    dbg = tmp_path / "dbg"
    inp.write_text(json.dumps({"id": "n1", "text": "fever chills falciparum malaria"}) + "\n", encoding="utf-8")

    count = coder_main.run_coder(
        inp,
        out,
        DEFAULT_MMS_PATH,
        use_env_client=True,
        concurrency=1,
        debug_dir=dbg,
    )
    assert count == 1
    assert seen_urls == [
        "https://api.groq.com/openai/v1/chat/completions",
        "https://api.groq.com/openai/v1/chat/completions",
    ]
    err = capsys.readouterr().err
    assert "DEV MODE: non-OpenAI endpoint, not for submission" in err
    assert "fallback reasons: no_key=0, llm_error=1, budget=0, timeout=0, exception=0" in err
    assert "HTTP 404" in err
    assert "model decommissioned" in err
    assert fake_secret not in err

    n1_dbg = json.loads((dbg / "n1.json").read_text(encoding="utf-8"))
    assert n1_dbg["used_fallback"] is True
    assert n1_dbg["fallback_reason"] == "llm_error"
    assert "HTTP 404" in n1_dbg["error"]
    assert fake_secret not in n1_dbg["error"]
    assert "[REDACTED]" in n1_dbg["error"]


def test_check_llm_cli_ok_and_error(monkeypatch: pytest.MonkeyPatch, capsys):
    fake_secret = "gsk_CHECKSECRET123456789"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("OPENAI_MODEL", "fake-ok-model")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    import urllib.request

    class _OkResp:
        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            }).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", lambda self, req, timeout=30.0: _OkResp())
    rc_ok = coder_main.main(["--check-llm"])
    out_ok = capsys.readouterr().out
    assert rc_ok == 0
    assert "host=api.groq.com" in out_ok
    assert "model=fake-ok-model" in out_ok
    assert "ok (" in out_ok
    assert fake_secret not in out_ok

    def fake_401(self, req, timeout=30.0):
        body = json.dumps({"error": {"message": f"Invalid key {fake_secret}"}}).encode("utf-8")
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_401)
    rc_err = coder_main.main(["--check-llm"])
    out_err = capsys.readouterr().out
    assert rc_err == 1
    assert "host=api.groq.com" in out_err
    assert "HTTP 401" in out_err
    assert "Invalid key" in out_err
    assert fake_secret not in out_err
