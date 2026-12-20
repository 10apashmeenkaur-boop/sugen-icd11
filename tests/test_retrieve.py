"""Unit tests for coder.retrieve and retrieval fallback in coder.__main__."""
from __future__ import annotations

import json
from pathlib import Path

from coder import __main__ as coder_main
from coder.hierarchy import z_sibling
from coder.retrieve import get_index, search, tokenize
from coder.validate import load_catalog


def test_tokenize_lowercase_punct_stopwords():
    tokens = tokenize("The Patient has acute, severe PAIN! Not a cold; 2/7 hx.")
    assert "the" not in tokens
    assert "has" not in tokens
    assert "not" not in tokens
    assert "a" not in tokens
    assert "patient" in tokens
    assert "acute" in tokens
    assert "severe" in tokens
    assert "pain" in tokens
    assert "cold" in tokens
    assert "hx" in tokens
    assert all(len(t) > 1 for t in tokens)
    assert tokenize("") == []
    assert tokenize(None) == []


def test_index_contains_only_leaves():
    catalog = load_catalog()
    idx = get_index()
    assert len(idx.codes) == 15912
    assert set(idx.codes) == catalog.leaf_codes


def test_search_returns_leaf_tuples_and_respects_k():
    catalog = load_catalog()
    results = search("acute pyelonephritis kidney infection", k=15)
    assert 1 <= len(results) <= 15
    for code, title, score in results:
        assert catalog.is_leaf(code)
        assert isinstance(title, str) and title
        assert isinstance(score, float)
    codes = [c for c, _, _ in results]
    assert "GB51" in codes[:5]


def test_search_relevant_examples():
    malaria_codes = [c for c, _, _ in search("malaria due to Plasmodium falciparum", k=10)]
    assert "1F40.Z" in malaria_codes

    thrush_codes = [c for c, _, _ in search("vulvovaginal candidosis", k=5)]
    assert "1F23.10" in thrush_codes


def test_search_includes_z_sibling_for_top_parents():
    results = search("Plasmodium falciparum malaria with cerebral complications", k=20)
    codes = [c for c, _, _ in results]
    assert "1F40.0" in codes[:5]
    zs = z_sibling("1F40.0")
    assert zs == "1F40.Z"
    assert zs in codes
    assert len(results) <= 20


def test_search_top3_not_displaced_by_z_injection():
    with_z = search("Plasmodium falciparum malaria with cerebral complications", k=3, include_z_siblings=True)
    without_z = search("Plasmodium falciparum malaria with cerebral complications", k=3, include_z_siblings=False)
    assert with_z == without_z


def test_search_empty_and_no_match_queries():
    assert search("") == []
    assert search("   \n\t  ") == []
    assert search("the and of to is") == []
    assert search("!!!") == []
    assert search("zzzzqxjkvbnmnotarealmedicalword") == []
    assert search("malaria", k=0) == []


def test_coder_fallback_handles_edge_cases_and_unique_ids(tmp_path: Path, monkeypatch):
    inp = tmp_path / "notes.jsonl"
    out = tmp_path / "preds.jsonl"
    lines = [
        {"id": "n1", "text": "Acute pyelonephritis with fever and loin pain"},
        {"id": "n2", "text": ""},
        {"id": "n3"},  # missing text
        {"id": "n1", "text": "duplicate id should be skipped"},
        {"id": "n4", "text": "zzzzqxjkvbnm"},
    ]
    inp.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")

    count = coder_main.run_coder(inp, out, coder_main.DEFAULT_MMS_PATH)
    assert count == 4

    catalog = load_catalog()
    preds = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [p["id"] for p in preds] == ["n1", "n2", "n3", "n4"]
    for p in preds:
        codes = p["codes"]
        assert isinstance(codes, list) and 1 <= len(codes) <= 3
        assert all(catalog.is_leaf(c) for c in codes)

    # Simulate retrieval raising an exception -> still emits valid leaf fallback
    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated search failure")

    monkeypatch.setattr(coder_main, "search", boom)
    out2 = tmp_path / "preds_err.jsonl"
    count2 = coder_main.run_coder(inp, out2, coder_main.DEFAULT_MMS_PATH)
    assert count2 == 4
    preds2 = [json.loads(line) for line in out2.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [p["id"] for p in preds2] == ["n1", "n2", "n3", "n4"]
    assert all(len(p["codes"]) == 1 and catalog.is_leaf(p["codes"][0]) for p in preds2)
