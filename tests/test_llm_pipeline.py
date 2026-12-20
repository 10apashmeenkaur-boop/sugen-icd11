"""Unit tests for Phase 3 LLM pipeline using fake clients (zero real API calls)."""
from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
from pathlib import Path

import pytest

from coder import __main__ as coder_main
from coder.budget import (
    BudgetExceededError,
    BudgetTracker,
    TimeLimitExceededError,
    compute_cost_usd,
)
from coder.extract import build_retrieval_query, extract_diagnosis, validate_extraction
from coder.llm import (
    DEFAULT_ANTHROPIC_INPUT_PRICE_PER_M,
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_ANTHROPIC_OUTPUT_PRICE_PER_M,
    DEFAULT_OPENAI_INPUT_PRICE_PER_M,
    DEFAULT_OPENAI_MODEL,
    DEFAULT_OPENAI_OUTPUT_PRICE_PER_M,
    HTTPSLLMClient,
    LLMConfig,
    LLMError,
    LLMResponse,
    build_default_client,
    load_config_from_env,
    parse_json_object,
)
from coder.retrieve import search
from coder.select import format_candidates, select_codes, validate_selection
from coder.validate import DEFAULT_MMS_PATH, load_catalog


class FakeLLMClient:
    """Scriptable fake LLM client for deterministic offline testing."""

    def __init__(self, responses: list[str | Exception], cost_per_call: float = 0.0004) -> None:
        self._lock = threading.Lock()
        self._responses = list(responses)
        self._cost = cost_per_call
        self.calls: list[dict] = []

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        role: str = "extract",
        max_tokens: int = 300,
        json_mode: bool = True,
    ) -> LLMResponse:
        with self._lock:
            self.calls.append(
                {
                    "role": role,
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "max_tokens": max_tokens,
                    "json_mode": json_mode,
                }
            )
            item = self._responses.pop(0) if self._responses else '{"codes": []}'
        if isinstance(item, Exception):
            raise item
        return LLMResponse(
            text=item,
            input_tokens=500,
            output_tokens=100,
            cost_usd=self._cost,
            provider="fake",
            model="fake-model",
        )


def _valid_extract_json(primary: str = "Vulvovaginal candidosis", **overrides) -> str:
    payload = {
        "language": "en",
        "primary_diagnosis_en": primary,
        "alternative_names_en": ["vaginal thrush", "candida vulvovaginitis", "vulvovaginal candidiasis"],
        "supporting_terms_en": ["white curd-like discharge", "vulval itch"],
        "negated_or_excluded": ["UTI"],
        "history_only": ["recent antibiotics"],
    }
    payload.update(overrides)
    return json.dumps(payload)


def test_parse_json_object_and_fences():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_object("")
    with pytest.raises(ValueError):
        parse_json_object("[1, 2, 3]")
    with pytest.raises(ValueError):
        parse_json_object("not json")


def test_budget_tracker_hard_stop_and_wall_clock():
    assert compute_cost_usd(1_000_000, 1_000_000, 0.10, 0.40) == pytest.approx(0.50)

    b = BudgetTracker(max_budget_usd=1.00, stop_ratio=0.85, wall_clock_limit_s=3000.0)
    assert b.hard_limit_usd == pytest.approx(0.85)
    assert b.check_can_call()[0] is True
    b.record_usage(1000, 500, 0.84)
    assert b.check_can_call()[0] is True
    b.record_usage(1000, 500, 0.01)
    assert b.check_can_call() == (False, "budget")
    with pytest.raises(BudgetExceededError):
        b.ensure_can_call()

    # Wall-clock guard at 50 minutes
    b_time = BudgetTracker(max_budget_usd=1.00, stop_ratio=0.85, wall_clock_limit_s=50 * 60, start_time=time.monotonic() - 3001)
    assert b_time.check_can_call() == (False, "wall_clock")
    with pytest.raises(TimeLimitExceededError):
        b_time.ensure_can_call()


def test_env_config_no_key_and_overrides(monkeypatch: pytest.MonkeyPatch):
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CODER_PROVIDER", "OPENAI_MODEL", "ANTHROPIC_MODEL"):
        monkeypatch.delenv(k, raising=False)

    budget = BudgetTracker()
    assert load_config_from_env() is None
    assert build_default_client(budget) is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    cfg = load_config_from_env()
    assert cfg is not None
    assert cfg.provider == "openai"
    assert cfg.extract_model == DEFAULT_OPENAI_MODEL
    assert cfg.select_model == DEFAULT_OPENAI_MODEL
    assert cfg.input_price_per_m == DEFAULT_OPENAI_INPUT_PRICE_PER_M
    assert cfg.output_price_per_m == DEFAULT_OPENAI_OUTPUT_PRICE_PER_M

    monkeypatch.setenv("OPENAI_SELECT_MODEL", "gpt-4.1-mini")
    cfg2 = load_config_from_env()
    assert cfg2 is not None and cfg2.select_model == "gpt-4.1-mini"

    monkeypatch.setenv("CODER_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
    cfg3 = load_config_from_env()
    assert cfg3 is not None
    assert cfg3.provider == "anthropic"
    assert cfg3.extract_model == DEFAULT_ANTHROPIC_MODEL
    assert cfg3.input_price_per_m == DEFAULT_ANTHROPIC_INPUT_PRICE_PER_M
    assert cfg3.output_price_per_m == DEFAULT_ANTHROPIC_OUTPUT_PRICE_PER_M


def test_extract_retry_and_fallback_query():
    # First reply invalid JSON, second valid -> succeeds after 1 retry
    client = FakeLLMClient(["not-json{{{", _valid_extract_json()])
    out = extract_diagnosis("note text", client)
    assert out is not None
    assert out["primary_diagnosis_en"] == "Vulvovaginal candidosis"
    assert len(client.calls) == 2

    query = build_retrieval_query(out, "raw note should not appear")
    assert "Vulvovaginal candidosis" in query
    assert "vaginal thrush" in query
    assert "white curd-like discharge" in query
    assert "raw note should not appear" not in query
    assert "UTI" not in query  # negated_or_excluded excluded from query

    # Both attempts bad -> returns None -> falls back to raw note
    client_fail = FakeLLMClient(["bad1", '{"language": "en"}'])
    assert extract_diagnosis("raw note fallback", client_fail) is None
    assert len(client_fail.calls) == 2
    assert build_retrieval_query(None, "raw note fallback") == "raw note fallback"


def test_validate_extraction_rejects_bad_schema():
    with pytest.raises(ValueError):
        validate_extraction({"language": "en", "primary_diagnosis_en": ""})
    with pytest.raises(ValueError):
        validate_extraction({"language": "en", "primary_diagnosis_en": "flu", "alternative_names_en": "not-a-list"})


def test_format_candidates_and_select_validation():
    catalog = load_catalog()
    cands = search("vulvovaginal thrush", k=10)
    formatted = format_candidates(cands)
    assert "1F23.10" in formatted
    assert "parent:" in formatted
    assert "syn:" in formatted

    allowed = {c for c, _t, _s in cands}
    # Drops invented code, non-leaf parent code, and duplicates; keeps valid allowed leaf
    valid = validate_selection(
        {"codes": ["FAKE.99", "1F23", "1F23.10", "1f23.10&xk8g"]},
        allowed_codes=allowed,
        catalog=catalog,
    )
    assert valid == ["1F23.10"]


def test_select_retry_invalid_code_and_timeout():
    cands = search("vulvovaginal thrush", k=10)
    # First reply contains only invalid code, retry returns valid allowed leaf
    client = FakeLLMClient(['{"codes": ["NOPE.1"]}', '{"codes": ["1F23.10", "1F23"]}'])
    selected = select_codes("thrush note", {"primary_diagnosis_en": "thrush"}, cands, client)
    assert selected == ["1F23.10"]
    assert len(client.calls) == 2

    # Timeout/LLMError -> returns None (no retry at select layer)
    timeout_client = FakeLLMClient([LLMError("timed out", retryable=True)])
    assert select_codes("thrush note", None, cands, timeout_client) is None
    assert len(timeout_client.calls) == 1


def test_full_pipeline_happy_path_pads_to_3_and_dedupes(tmp_path: Path):
    catalog = load_catalog()
    inp = tmp_path / "notes.jsonl"
    out = tmp_path / "preds.jsonl"
    inp.write_text(
        json.dumps({"id": "n1", "text": "27F itchy curd-like vaginal discharge"}) + "\n",
        encoding="utf-8",
    )
    fake = FakeLLMClient([
        _valid_extract_json("Vulvovaginal candidosis"),
        json.dumps({"codes": ["1F23.10", "BAD_CODE", "1F23.10"]}),
    ])
    budget = BudgetTracker()
    count = coder_main.run_coder(inp, out, DEFAULT_MMS_PATH, client=fake, budget=budget, concurrency=1)
    assert count == 1

    preds = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(preds) == 1
    codes = preds[0]["codes"]
    assert codes[0] == "1F23.10"
    assert len(codes) == 3
    assert len(set(codes)) == 3
    assert all(catalog.is_leaf(c) for c in codes)
    # Retrieval query in Call 2 prompt should show extracted JSON and candidates
    assert len(fake.calls) == 2
    assert fake.calls[0]["role"] == "extract"
    assert fake.calls[1]["role"] == "select"


def test_pipeline_timeout_budget_stop_no_key_and_empty_note(tmp_path: Path):
    catalog = load_catalog()
    inp = tmp_path / "notes.jsonl"
    inp.write_text(
        "\n".join([
            json.dumps({"id": "empty", "text": "   "}),
            json.dumps({"id": "n1", "text": "27F acute pyelonephritis fever loin pain"}),
            json.dumps({"id": "n2", "text": "55M acute gout great toe"}),
            json.dumps({"id": "n1", "text": "duplicate should be ignored"}),
        ]) + "\n",
        encoding="utf-8",
    )

    # 1. Empty note skips LLM; n1 hits timeout -> fallback; n2 succeeds
    out_timeout = tmp_path / "out_timeout.jsonl"
    fake_timeout = FakeLLMClient([
        LLMError("timeout", retryable=True),  # n1 extract fails -> raw-note retrieval
        LLMError("timeout", retryable=True),  # n1 select fails -> retrieval top-3
        _valid_extract_json("Acute gout", alternative_names_en=["gout"], supporting_terms_en=["great toe"]),
        json.dumps({"codes": ["FA25.2Z"]}),
    ])
    count = coder_main.run_coder(inp, out_timeout, DEFAULT_MMS_PATH, client=fake_timeout, budget=BudgetTracker(), concurrency=1)
    assert count == 3
    rows = [json.loads(line) for line in out_timeout.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["empty", "n1", "n2"]
    assert len(rows[0]["codes"]) == 1 and catalog.is_leaf(rows[0]["codes"][0])
    assert len(rows[1]["codes"]) == 3 and all(catalog.is_leaf(c) for c in rows[1]["codes"])
    assert rows[2]["codes"][0] == "FA25.2Z"

    # 2. Budget already exhausted -> zero LLM calls, valid retrieval fallback
    out_budget = tmp_path / "out_budget.jsonl"
    exhausted = BudgetTracker(max_budget_usd=1.00, stop_ratio=0.85)
    exhausted.record_usage(1000, 1000, 0.85)
    fake_unused = FakeLLMClient([_valid_extract_json()])
    count_b = coder_main.run_coder(inp, out_budget, DEFAULT_MMS_PATH, client=fake_unused, budget=exhausted, concurrency=8)
    assert count_b == 3
    assert len(fake_unused.calls) == 0
    rows_b = [json.loads(line) for line in out_budget.read_text(encoding="utf-8").splitlines()]
    assert {r["id"] for r in rows_b} == {"empty", "n1", "n2"}
    for r in rows_b:
        assert 1 <= len(r["codes"]) <= 3 and all(catalog.is_leaf(c) for c in r["codes"])

    # 3. No key (client=None) -> valid retrieval fallback for every unique id
    out_nokey = tmp_path / "out_nokey.jsonl"
    count_n = coder_main.run_coder(inp, out_nokey, DEFAULT_MMS_PATH, client=None, concurrency=1)
    assert count_n == 3
    rows_n = [json.loads(line) for line in out_nokey.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows_n] == ["empty", "n1", "n2"]
    for r in rows_n:
        assert 1 <= len(r["codes"]) <= 3 and all(catalog.is_leaf(c) for c in r["codes"])


def test_https_client_openai_and_anthropic_mocked(monkeypatch: pytest.MonkeyPatch):
    # OpenAI: 429 retry then 200 OK
    cfg_oa = LLMConfig(
        provider="openai",
        api_key="sk-fake",
        extract_model="gpt-4.1-nano",
        select_model="gpt-4.1-nano",
        input_price_per_m=0.10,
        output_price_per_m=0.40,
        max_retries=1,
        base_backoff_s=0.0,
    )
    budget_oa = BudgetTracker()
    client_oa = HTTPSLLMClient(cfg_oa, budget_oa)
    calls = {"n": 0}

    class _FakeResp:
        def __init__(self, payload: dict):
            self._data = json.dumps(payload).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def fake_open_oa(req, timeout=30.0):
        calls["n"] += 1
        assert req.full_url == "https://api.openai.com/v1/chat/completions"
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b""))
        return _FakeResp({
            "choices": [{"message": {"content": '{"codes": ["1F40.Z"]}'}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 50},
        })

    monkeypatch.setattr(client_oa._opener, "open", fake_open_oa)
    resp = client_oa.complete("sys", "user", role="select", max_tokens=100)
    assert calls["n"] == 2
    assert json.loads(resp.text) == {"codes": ["1F40.Z"]}
    assert resp.cost_usd == pytest.approx((1000 * 0.10 + 50 * 0.40) / 1_000_000)
    assert budget_oa.calls == 1 and budget_oa.retries == 1

    # Anthropic: 200 OK parsing
    cfg_ant = LLMConfig(
        provider="anthropic",
        api_key="sk-ant-fake",
        extract_model="claude-haiku-5-5",
        select_model="claude-haiku-5-5",
        input_price_per_m=0.10,
        output_price_per_m=0.50,
    )
    budget_ant = BudgetTracker()
    client_ant = HTTPSLLMClient(cfg_ant, budget_ant)

    def fake_open_ant(req, timeout=30.0):
        assert req.full_url == "https://api.anthropic.com/v1/messages"
        assert req.headers["X-api-key"] == "sk-ant-fake"
        return _FakeResp({
            "content": [{"type": "text", "text": '{"ok": true}'}],
            "usage": {"input_tokens": 800, "output_tokens": 40},
        })

    monkeypatch.setattr(client_ant._opener, "open", fake_open_ant)
    resp_ant = client_ant.complete("sys", "user", role="extract")
    assert json.loads(resp_ant.text) == {"ok": True}
    assert resp_ant.cost_usd == pytest.approx((800 * 0.10 + 40 * 0.50) / 1_000_000)

    # Non-retryable 401 raises immediately without retry
    def fake_open_401(req, timeout=30.0):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))

    monkeypatch.setattr(client_ant._opener, "open", fake_open_401)
    with pytest.raises(LLMError) as exc_info:
        client_ant.complete("sys", "user")
    assert exc_info.value.retryable is False
    assert exc_info.value.status_code == 401
