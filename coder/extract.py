"""Clinical visit-diagnosis extraction (Call 1 of the two-call LLM pipeline)."""
from __future__ import annotations

from typing import Any

from coder.budget import BudgetExceededError, TimeLimitExceededError
from coder.llm import LLMClient, LLMError, parse_json_object

EXTRACT_SYSTEM_PROMPT = """You are a clinical coding assistant preparing a search query for ICD-11 MMS.
Read the outpatient consult note (which may be in English or another language, typed, short, or a doctor-patient transcript).

Identify ONLY the primary diagnosis treated or assessed during THIS visit, translated into English.
STRICT RULES:
- IGNORE negated or excluded diagnoses (e.g., "mRDT neg, malaria excluded", "no pneumonia").
- IGNORE previously wrong diagnoses that were superseded (e.g., "prior malaria misdiagnosis").
- IGNORE chronic comorbidities that are merely continued on background meds and are NOT the reason for today's visit.
- IGNORE pending/unconfirmed tests or ruled-out differentials.
- Preserve clinically important specificity present in the note (organism, site, acute vs chronic, exacerbation, pregnancy, confirmed vs unspecified).
- Do NOT invent detail that is missing from the note.

Return STRICT JSON ONLY with exactly these keys:
{
  "language": "<detected language code or name, e.g. en, fr, sw>",
  "primary_diagnosis_en": "<concise primary visit diagnosis in English>",
  "alternative_names_en": ["<3 to 5 likely official ICD-11 style names or clinical synonyms>"],
  "supporting_terms_en": ["<key positive findings, organism, site, or severity terms>"],
  "negated_or_excluded": ["<conditions explicitly ruled out or negated>"],
  "history_only": ["<comorbidities, prior wrong diagnoses, or past history not the visit dx>"]
}"""

_RETRY_SUFFIX = (
    "\n\nYour previous reply was not valid JSON matching the required schema. "
    "Return ONLY a single valid JSON object with all 6 required keys and a non-empty primary_diagnosis_en."
)


def _clean_str_list(val: Any, max_items: int = 8) -> list[str]:
    if not isinstance(val, list):
        raise ValueError("Expected list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        if not isinstance(item, str):
            continue
        cleaned = " ".join(item.split())
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
            if len(out) >= max_items:
                break
    return out


def validate_extraction(obj: Any) -> dict[str, Any]:
    """Validate and normalize the Call 1 extraction JSON payload."""
    if not isinstance(obj, dict):
        raise ValueError("Extraction payload must be a JSON object")

    language = obj.get("language")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("Missing or invalid 'language'")

    primary = obj.get("primary_diagnosis_en")
    if not isinstance(primary, str) or not primary.strip():
        raise ValueError("Missing or empty 'primary_diagnosis_en'")

    alt_names = _clean_str_list(obj.get("alternative_names_en"), max_items=6)
    supporting = _clean_str_list(obj.get("supporting_terms_en"), max_items=10)
    negated = _clean_str_list(obj.get("negated_or_excluded"), max_items=10)
    history = _clean_str_list(obj.get("history_only"), max_items=10)

    return {
        "language": " ".join(language.split()),
        "primary_diagnosis_en": " ".join(primary.split()),
        "alternative_names_en": alt_names,
        "supporting_terms_en": supporting,
        "negated_or_excluded": negated,
        "history_only": history,
    }


def extract_diagnosis(
    note_text: str,
    client: LLMClient,
    error_sink: list[tuple[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Run Call 1 extraction with JSON/schema validation and one retry.

    Re-raises BudgetExceededError / TimeLimitExceededError so callers stop LLM
    calls immediately. Returns None on parse/schema/API failure so the caller
    falls back to raw-note retrieval, recording (reason, message) in error_sink.
    """
    if not isinstance(note_text, str) or not note_text.strip():
        return None

    user_prompt = f"Consult note:\n{note_text.strip()}"
    for attempt in range(2):
        prompt = user_prompt if attempt == 0 else user_prompt + _RETRY_SUFFIX
        try:
            resp = client.complete(
                system_prompt=EXTRACT_SYSTEM_PROMPT,
                user_prompt=prompt,
                role="extract",
                max_tokens=300,
                json_mode=True,
            )
            parsed = parse_json_object(resp.text)
            return validate_extraction(parsed)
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
                error_sink.append(("bad_json", f"extract schema/JSON error: {exc}"))
            return None
    return None


def build_retrieval_query(extracted: dict[str, Any] | None, raw_note: str) -> str:
    """Build BM25 retrieval query from extracted English terms (fallback: raw note)."""
    if extracted:
        parts: list[str] = []
        primary = extracted.get("primary_diagnosis_en")
        if isinstance(primary, str) and primary.strip():
            parts.append(primary.strip())
        for key in ("alternative_names_en", "supporting_terms_en"):
            vals = extracted.get(key) or []
            if isinstance(vals, list):
                parts.extend(str(v).strip() for v in vals if isinstance(v, str) and v.strip())
        query = " ; ".join(parts)
        if query:
            return query
    return raw_note if isinstance(raw_note, str) else ""
