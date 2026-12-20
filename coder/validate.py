"""MMS catalog loading, normalization, and validation helpers.

Loads data/mms-2026-01.json once (cached per resolved path) and exposes the
valid-code set, leaf-code set, residual-code set, parent map, and children map.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_MMS_PATH = Path(__file__).resolve().parent.parent / "data" / "mms-2026-01.json"

_STEM = re.compile(r"[&/]")


def norm(code: object) -> str | None:
    """Normalize an ICD-11 code identically to eval/score.py's norm().

    Strips whitespace, drops postcoordination suffixes from the first '&' or '/',
    strips again, and uppercases. Returns None for non-strings or empty stems.
    """
    if not isinstance(code, str):
        return None
    return _STEM.split(code.strip())[0].strip().upper() or None


def derive_parent_code(code: str) -> str | None:
    """Derive the immediate dot-hierarchy parent code by trimming the tail.

    Examples:
        '1F23.10' -> '1F23.1'
        '1F23.1'  -> '1F23'
        '1F23'    -> None
    """
    if "." not in code:
        return None
    head, tail = code.split(".", 1)
    if not tail:
        return None
    if len(tail) == 1:
        return head
    return f"{head}.{tail[:-1]}"


@dataclass(frozen=True)
class MMSCatalog:
    """Indexed, immutable view over an ICD-11 MMS JSON release."""

    entries: tuple[dict[str, Any], ...]
    by_code: dict[str, dict[str, Any]]
    valid_codes: frozenset[str]
    leaf_codes: frozenset[str]
    residual_codes: frozenset[str]
    parent_map: dict[str, str]
    children_map: dict[str, tuple[str, ...]]

    def get(self, code: object) -> dict[str, Any] | None:
        c = norm(code)
        return self.by_code.get(c) if c is not None else None

    def is_valid(self, code: object) -> bool:
        c = norm(code)
        return c is not None and c in self.valid_codes

    def is_leaf(self, code: object) -> bool:
        c = norm(code)
        return c is not None and c in self.leaf_codes

    def is_residual(self, code: object) -> bool:
        c = norm(code)
        return c is not None and c in self.residual_codes


@lru_cache(maxsize=4)
def _load_catalog_cached(resolved_path: str) -> MMSCatalog:
    with open(resolved_path, encoding="utf-8") as fh:
        raw_entries: list[dict[str, Any]] = json.load(fh)

    by_code: dict[str, dict[str, Any]] = {}
    leaf_set: set[str] = set()
    residual_set: set[str] = set()

    for entry in raw_entries:
        code = norm(entry.get("code"))
        if code is None:
            continue
        by_code[code] = entry
        if entry.get("leaf") is True:
            leaf_set.add(code)
        if entry.get("residual") is True:
            residual_set.add(code)

    valid_codes = frozenset(by_code)
    parent_map: dict[str, str] = {}
    children_acc: dict[str, list[str]] = {}

    for code in valid_codes:
        p = derive_parent_code(code)
        if p is not None and p in valid_codes:
            parent_map[code] = p
            children_acc.setdefault(p, []).append(code)

    children_map = {p: tuple(sorted(kids)) for p, kids in children_acc.items()}

    return MMSCatalog(
        entries=tuple(raw_entries),
        by_code=by_code,
        valid_codes=valid_codes,
        leaf_codes=frozenset(leaf_set),
        residual_codes=frozenset(residual_set),
        parent_map=parent_map,
        children_map=children_map,
    )


def load_catalog(mms_path: str | Path | None = None) -> MMSCatalog:
    """Return the cached MMSCatalog for the given path (default: data/mms-2026-01.json)."""
    path = Path(mms_path) if mms_path is not None else DEFAULT_MMS_PATH
    return _load_catalog_cached(str(path.resolve()))


def get_valid_codes(mms_path: str | Path | None = None) -> frozenset[str]:
    return load_catalog(mms_path).valid_codes


def get_leaf_codes(mms_path: str | Path | None = None) -> frozenset[str]:
    return load_catalog(mms_path).leaf_codes


def is_valid(code: object, mms_path: str | Path | None = None) -> bool:
    return load_catalog(mms_path).is_valid(code)


def is_leaf(code: object, mms_path: str | Path | None = None) -> bool:
    return load_catalog(mms_path).is_leaf(code)


def is_residual(code: object, mms_path: str | Path | None = None) -> bool:
    return load_catalog(mms_path).is_residual(code)
