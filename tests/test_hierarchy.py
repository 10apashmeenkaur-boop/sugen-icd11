"""Unit tests for coder.hierarchy."""
from __future__ import annotations

from coder.hierarchy import children, parent, siblings, z_sibling
from coder.validate import load_catalog


def test_parent_basic_chain():
    assert parent("1F23.10") == "1F23.1"
    assert parent("1F23.1") == "1F23"
    assert parent("1F23") is None


def test_parent_normalizes_input():
    assert parent("  1f23.10&xk8g ") == "1F23.1"
    assert parent("1f40.z/xt5r") == "1F40"
    assert parent("UNKNOWN") is None
    assert parent(None) is None


def test_every_non_top_level_code_has_existing_parent():
    catalog = load_catalog()
    non_top = [entry for entry in catalog.entries if entry["depth"] > 1]
    top = [entry for entry in catalog.entries if entry["depth"] == 1]

    assert len(top) == 5458
    assert len(non_top) == 12917

    for entry in non_top:
        code = entry["code"]
        p = parent(code)
        assert p is not None, f"missing parent for depth-{entry['depth']} code {code}"
        assert p in catalog.valid_codes, f"parent {p} of {code} not in MMS catalog"

    for entry in top:
        assert parent(entry["code"]) is None


def test_children():
    assert children("1F40") == ["1F40.0", "1F40.Y", "1F40.Z"]
    assert "1F23.10" in children("1F23.1")
    assert "1F23.1Z" in children("1F23.1")
    # Leaves have no children
    assert children("1F40.Z") == []
    assert children("1F23.10") == []
    assert children("UNKNOWN") == []


def test_siblings():
    assert siblings("1F40.0") == ["1F40.Y", "1F40.Z"]
    assert "1F40.0" not in siblings("1F40.0")
    assert siblings("1A36.00") == ["1A36.01", "1A36.0Y", "1A36.0Z"]
    assert siblings("1A00") == []
    assert siblings("UNKNOWN") == []


def test_z_sibling():
    # Depth-2 '.Z' unspecified sibling
    assert z_sibling("1F40.0") == "1F40.Z"
    assert z_sibling("1F40.Y") == "1F40.Z"
    # Depth-3 'Z' unspecified sibling (no extra dot before Z)
    assert z_sibling("1A36.00") == "1A36.0Z"
    assert z_sibling("FA25.20") == "FA25.2Z"
    assert z_sibling("1F23.10") == "1F23.1Z"
    # Lowercase / cluster normalization
    assert z_sibling("1f40.0&xk8g") == "1F40.Z"
    # Already the unspecified code -> None (sibling excludes self)
    assert z_sibling("1F40.Z") is None
    assert z_sibling("1A36.0Z") is None
    # Top-level (no dot-parent) or unknown -> None
    assert z_sibling("1A00") is None
    assert z_sibling("UNKNOWN") is None
    assert z_sibling(None) is None


def test_all_z_codes_are_unspecified_and_unique_per_parent():
    catalog = load_catalog()
    z_codes = [c for c in catalog.valid_codes if c.endswith("Z")]
    assert len(z_codes) == 2822
    for code in z_codes:
        entry = catalog.by_code[code]
        assert entry["leaf"] is True
        assert entry["residual"] is True
        assert entry["uri"].endswith("/unspecified")
