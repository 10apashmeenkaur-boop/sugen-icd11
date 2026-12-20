"""Unit tests for coder.validate."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from coder.validate import (
    DEFAULT_MMS_PATH,
    get_leaf_codes,
    get_valid_codes,
    is_leaf,
    is_residual,
    is_valid,
    load_catalog,
    norm,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCORE_PY = REPO_ROOT / "eval" / "score.py"
DEV_NOTES = REPO_ROOT / "eval" / "dev_notes.jsonl"


def _load_score_norm():
    spec = importlib.util.spec_from_file_location("eval_score", SCORE_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.norm


@pytest.mark.parametrize(
    "raw",
    [
        "1F40.Z",
        "1f40.z",
        "  1f23.10  ",
        "\tca07.0\n",
        "NC72.2&XK8G",
        "  nc72.2 & xk8g ",
        "1A07.Z/XA123",
        "1a07.z / xa123",
        "BD71.4&XK8G/XT5R",
        "BD71.4/XT5R&XK8G",
        "&XK8G",
        "/XA123",
        "  &  ",
        "",
        "   ",
        None,
        123,
        ["1F40.Z"],
        {"code": "1F40.Z"},
    ],
)
def test_norm_matches_score_py(raw):
    score_norm = _load_score_norm()
    assert norm(raw) == score_norm(raw)


def test_catalog_is_cached():
    c1 = load_catalog()
    c2 = load_catalog(DEFAULT_MMS_PATH)
    assert c1 is c2


def test_mms_counts_and_flags():
    catalog = load_catalog()
    assert len(catalog.entries) == 18375
    assert len(catalog.valid_codes) == 18375
    assert len(catalog.leaf_codes) == 15912
    assert len(catalog.valid_codes - catalog.leaf_codes) == 2463
    assert len(catalog.residual_codes) == 5334
    assert catalog.residual_codes.issubset(catalog.leaf_codes)
    assert get_valid_codes() == catalog.valid_codes
    assert get_leaf_codes() == catalog.leaf_codes


def test_1f40_z_is_leaf_and_residual():
    assert is_valid("1F40.Z")
    assert is_leaf("1F40.Z")
    assert is_residual("1F40.Z")
    # Also works with lowercase/cluster input via norm()
    assert is_leaf(" 1f40.z&xk8g ")
    assert is_residual("1f40.z/xt5r")


def test_non_leaf_and_invalid_codes():
    assert is_valid("1F23")
    assert not is_leaf("1F23")
    assert is_valid("1F23.1")
    assert not is_leaf("1F23.1")
    assert is_valid("1F23.10")
    assert is_leaf("1F23.10")
    assert not is_residual("1F23.10")

    for bad in ("NOT_A_CODE", "9999.Z", "", "   ", None, 42):
        assert not is_valid(bad)
        assert not is_leaf(bad)
        assert not is_residual(bad)


def test_all_dev_gold_codes_are_valid_leaves():
    with DEV_NOTES.open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    assert len(rows) == 60
    gold_codes = [code for row in rows for code in row["gold"]]
    assert len(gold_codes) == 61
    for code in gold_codes:
        assert is_valid(code), f"gold code not in MMS: {code}"
        assert is_leaf(code), f"gold code is not a leaf: {code}"
