"""Unit tests for scripts/build_index.py and the built data/index/leaves_index.jsonl."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_index import DEFAULT_OUT_PATH, build_index, extract_synonyms  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_extract_synonyms_excludes_exclusions_and_definitions():
    raw = {
        "title": {"@value": "Example disease"},
        "definition": {"@value": "SECRET_DEFINITION_TEXT"},
        "indexTerm": [
            {"label": {"@value": "Example disease"}},  # exact title duplicate
            {"label": {"@value": "First synonym"}},
            {"label": {"@value": "first   synonym"}},  # case/space duplicate
        ],
        "inclusion": [
            {"label": {"@value": "Included alias"}},
            {"label": {"@value": "First synonym"}},  # duplicate across lists
        ],
        "exclusion": [
            {"label": {"@value": "EXCLUDED_CONDITION_NOT_THIS_CODE"}},
        ],
    }
    syns, n_idx, n_incl, empty_idx = extract_synonyms(raw, "Example disease")
    assert syns == ["First synonym", "Included alias"]
    assert n_idx == 1
    assert n_incl == 1
    assert empty_idx is False
    joined = " ".join(syns)
    assert "EXCLUDED_CONDITION_NOT_THIS_CODE" not in joined
    assert "SECRET_DEFINITION_TEXT" not in joined


def test_build_index_deterministic_and_fallbacks(tmp_path: Path):
    mms_path = tmp_path / "mms.json"
    mms_entries = [
        {"code": "AA00", "title": "Parent disease", "chapter": "01", "leaf": False, "residual": False, "depth": 1, "uri": "u0"},
        {"code": "AA00.0", "title": "Child one", "chapter": "01", "leaf": True, "residual": False, "depth": 2, "uri": "u1"},
        {"code": "AA00.1", "title": "Child two", "chapter": "01", "leaf": True, "residual": False, "depth": 2, "uri": "u2"},
        {"code": "AA00.Z", "title": "Child unspec", "chapter": "01", "leaf": True, "residual": True, "depth": 2, "uri": "u3"},
    ]
    mms_path.write_text(json.dumps(mms_entries), encoding="utf-8")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "AA00.0.json").write_text(
        json.dumps(
            {
                "indexTerm": [{"label": {"@value": "alias alpha"}}],
                "exclusion": [{"label": {"@value": "do not index"}}],
                "definition": {"@value": "long definition"},
            }
        ),
        encoding="utf-8",
    )
    # AA00.1 has empty indexTerm list
    (raw_dir / "AA00.1.json").write_text(json.dumps({"indexTerm": []}), encoding="utf-8")
    # AA00.Z has no raw file at all

    out1 = tmp_path / "idx1.jsonl"
    out2 = tmp_path / "idx2.jsonl"
    s1 = build_index(mms_path=mms_path, raw_dir=raw_dir, out_path=out1)
    s2 = build_index(mms_path=mms_path, raw_dir=raw_dir, out_path=out2)

    assert _sha256(out1) == _sha256(out2)
    assert s1["leaves"] == 3
    assert s1["missing_raw"] == ["AA00.Z"]
    assert s1["empty_index_terms"] == ["AA00.1"]
    assert s1["no_synonyms_total"] == 2
    assert s2["total_index_terms_added"] == 1

    rows = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines()]
    assert [r["code"] for r in rows] == ["AA00.0", "AA00.1", "AA00.Z"]
    assert rows[0] == {
        "code": "AA00.0",
        "title": "Child one",
        "parent_title": "Parent disease",
        "synonyms": ["alias alpha"],
    }
    assert rows[1]["synonyms"] == []
    assert rows[2]["synonyms"] == []


def test_committed_index_schema_and_size():
    assert DEFAULT_OUT_PATH.is_file()
    size_mb = DEFAULT_OUT_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 20.0

    lines = DEFAULT_OUT_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 15912
    expected_keys = {"code", "title", "parent_title", "synonyms"}
    codes = set()
    for line in lines:
        row = json.loads(line)
        assert set(row.keys()) == expected_keys
        assert isinstance(row["synonyms"], list)
        codes.add(row["code"])
    assert len(codes) == 15912
