"""Candidate ICD-11 leaf selection (Call 2 of the two-call LLM pipeline)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from coder.budget import BudgetExceededError, TimeLimitExceededError
from coder.llm import LLMClient, LLMError, parse_json_object
from coder.retrieve import DEFAULT_INDEX_PATH
from coder.validate import DEFAULT_MMS_PATH, MMSCatalog, load_catalog, norm

SELECT_SYSTEM_PROMPT = """You are an expert ICD-11 MMS outpatient medical coder.
Given a consult note, its extracted visit-diagnosis JSON, and a numbered list of candidate LEAF ICD-11 codes, choose up to 3 codes ordered best first.

STRICT RULES:
- Return ONLY codes that appear verbatim in the provided candidate list. Never invent codes.
- Code the primary diagnosis of THIS visit. Ignore negated, excluded, previously-wrong, comorbid, and pending conditions.
- Choose the MOST SPECIFIC code the note supports.
- Choose the unspecified (.Z / ...Z) code when the note does NOT provide the specific detail (organism, site, subtype, severity, or cause).
- Put the single best code first; put plausible alternatives or the unspecified .Z sibling in slots 2 and 3.

Return STRICT JSON ONLY:
{"codes": ["CODE1", "CODE2", "CODE3"]}"""

_RETRY_SUFFIX = (
    "\n\nYour previous reply was invalid or contained no allowed candidate codes. "
    "Return ONLY valid JSON: {\"codes\": [...]} using up to 3 codes copied verbatim from the candidate list."
)


@lru_cache(maxsize=4)
def _load_meta_cached(resolved_index_path: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    meta: dict[str, tuple[str, tuple[str, ...]]] = {}
    with open(resolved_index_path, encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            code = str(row["code"])
            parent_title = str(row.get("parent_title") or "")
            syns = tuple(str(s) for s in (row.get("synonyms") or [])[:4])
            meta[code] = (parent_title, syns)
    return meta


def format_candidates(
    candidates: list[tuple[str, str, float]],
    index_path: Path = DEFAULT_INDEX_PATH,
    max_synonyms: int = 4,
) -> str:
    """Format candidate leaves with code, title, parent title, and a few synonyms."""
    meta = _load_meta_cached(str(index_path.resolve())) if index_path.is_file() else {}
    lines: list[str] = []
    for idx, (code, title, _score) in enumerate(candidates, 1):
        parent_title, syns = meta.get(code, ("", ()))
        parts = [f"{idx}. {code} | {title}"]
        if parent_title:
            parts.append(f"parent: {parent_title}")
        if syns and max_synonyms > 0:
            shown = ", ".join(syns[:max_synonyms])
            parts.append(f"syn: {shown}")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def validate_selection(
    obj: Any,
    allowed_codes: set[str],
    catalog: MMSCatalog,
) -> list[str]:
    """Validate Call 2 output JSON and keep only deduped allowed leaf codes (max 3)."""
    if not isinstance(obj, dict):
        raise ValueError("Selection payload must be a JSON object")
    raw_codes = obj.get("codes")
    if not isinstance(raw_codes, list):
        raise ValueError("Selection payload missing 'codes' list")

    valid: list[str] = []
    seen: set[str] = set()
    for raw in raw_codes:
        c = norm(raw)
        if c is None or c in seen:
            continue
        if c in allowed_codes and catalog.is_leaf(c):
            seen.add(c)
            valid.append(c)
            if len(valid) >= 3:
                break
    return valid


def select_codes(
    note_text: str,
    extracted: dict[str, Any] | None,
    candidates: list[tuple[str, str, float]],
    client: LLMClient,
    mms_path: Path = DEFAULT_MMS_PATH,
    index_path: Path = DEFAULT_INDEX_PATH,
    error_sink: list[tuple[str, str]] | None = None,
) -> list[str] | None:
    """Run Call 2 selection with JSON/code validation and one retry.

    Re-raises BudgetExceededError / TimeLimitExceededError so callers switch to
    fallback immediately. Returns None on parse/API/empty-valid-code failure,
    recording (reason, message) in error_sink.
    """
    if not candidates:
        return None
    catalog = load_catalog(mms_path)
    allowed = {c for c, _t, _s in candidates if catalog.is_leaf(c)}
    if not allowed:
        return None

    extracted_block = json.dumps(extracted, ensure_ascii=False) if extracted else "{}"
    cand_block = format_candidates(candidates, index_path=index_path)
    user_prompt = (
        f"Consult note:\n{note_text.strip()}\n\n"
        f"Extracted visit diagnosis JSON:\n{extracted_block}\n\n"
        f"Candidates (choose up to 3, ONLY from this list):\n{cand_block}"
    )

    for attempt in range(2):
        prompt = user_prompt if attempt == 0 else user_prompt + _RETRY_SUFFIX
        try:
            resp = client.complete(
                system_prompt=SELECT_SYSTEM_PROMPT,
                user_prompt=prompt,
                role="select",
                max_tokens=120,
                json_mode=True,
            )
            parsed = parse_json_object(resp.text)
            valid = validate_selection(parsed, allowed, catalog)
            if valid:
                return valid
            if attempt == 0:
                continue
            if error_sink is not None:
                error_sink.append(("bad_json", "select returned no valid candidate codes"))
            return None
        except (BudgetExceededError, TimeLimitExceededError):
            raise
        except LLMError as exc:
            if error_sink is not None:
                reason = "timeout" if exc.is_timeout else "llm_error"
                error_sink.append((reason, str(exc)))
            return None
        except (ValueError, TypeError) as exc:
            if attempt == 0:
                continue
            if error_sink is not None:
                error_sink.append(("bad_json", f"select schema/JSON error: {exc}"))
            return None
    return None
