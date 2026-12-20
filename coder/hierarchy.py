"""ICD-11 MMS dot-hierarchy navigation helpers.

Built on top of coder.validate.load_catalog(), which loads the MMS release once
and indexes parent/children relationships.
"""
from __future__ import annotations

from pathlib import Path

from coder.validate import load_catalog, norm


def parent(code: object, mms_path: str | Path | None = None) -> str | None:
    """Return the immediate parent code in the MMS catalog, or None.

    Strips the last character after the dot (e.g. '1F23.10' -> '1F23.1' -> '1F23').
    Top-level (depth 1) codes and unknown codes return None.
    """
    c = norm(code)
    if c is None:
        return None
    return load_catalog(mms_path).parent_map.get(c)


def children(code: object, mms_path: str | Path | None = None) -> list[str]:
    """Return sorted direct child codes in the MMS catalog."""
    c = norm(code)
    if c is None:
        return []
    return list(load_catalog(mms_path).children_map.get(c, ()))


def siblings(code: object, mms_path: str | Path | None = None) -> list[str]:
    """Return sorted other direct children under the same parent (excluding code)."""
    c = norm(code)
    if c is None:
        return []
    catalog = load_catalog(mms_path)
    p = catalog.parent_map.get(c)
    if p is None:
        return []
    return [kid for kid in catalog.children_map.get(p, ()) if kid != c]


def z_sibling(code: object, mms_path: str | Path | None = None) -> str | None:
    """Return the unspecified 'Z' sibling under the same parent, if one exists.

    Handles both depth-2 ('.Z', e.g. '1F40.0' -> '1F40.Z') and depth-3
    ('...Z', e.g. '1A36.00' -> '1A36.0Z') unspecified siblings. Returns None
    if the code is top-level, unknown, has no unspecified sibling, or is itself
    the unspecified 'Z' code.
    """
    c = norm(code)
    if c is None:
        return None
    catalog = load_catalog(mms_path)
    p = catalog.parent_map.get(c)
    if p is None:
        return None
    candidate = f"{p}Z" if "." in p else f"{p}.Z"
    if candidate == c or candidate not in catalog.valid_codes:
        return None
    return candidate
