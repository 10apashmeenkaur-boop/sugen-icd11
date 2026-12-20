# Raw Reference Sources

## WHO ICD-11 API (Release 2026-01 MMS)

- **Source URL:** `https://id.who.int/icd/release/11/2026-01/mms/{entityId}` (per-entity URIs taken from `data/mms-2026-01.json`, upgraded to `https://` and pinned to release `2026-01`; token endpoint: `https://icdaccessmanagement.who.int/connect/token`).
- **Documentation URL:** https://icd.who.int/docs/icd-api/APIDoc-Version2/
- **Release:** `2026-01` (ICD-11 MMS, English `Accept-Language: en`, `API-Version: v2`).
- **Fetch date:** `2026-12-20` (20-code sample only; full 15,912-leaf fetch pending approval).
- **Local storage:** `data/raw_sources/who_api/` (gitignored; fetched via `scripts/fetch_who.py` using local `ICD_CLIENT_ID` / `ICD_CLIENT_SECRET` credentials).
- **Licence:** Creative Commons Attribution-NoDerivs 3.0 IGO (`CC BY-ND 3.0 IGO`)
  - Licence summary link: https://creativecommons.org/licenses/by-nd/3.0/igo/
  - WHO ICD-API licence page: https://icd.who.int/docs/icd-api/license
  - WHO ICD-11 Terms of Use and License Agreement (PDF): https://icd.who.int/en/docs/ICD11-license.pdf
  - *(Quoted from `https://icd.who.int/docs/icd-api/license`: "ICD-11 is licensed under the Creative Commons Attribution-NoDerivs 3.0 IGO license (CC BY-ND 3.0 IGO)." Full legal text of the PDF has not yet been reviewed in this repo.)*

## Committed Derived Index (`data/index/leaves_index.jsonl`)

- **Contents:** One JSON line per ICD-11 MMS `2026-01` leaf code (`15,912` lines, `5,433,656` bytes / `5.18 MB`), containing:
  - `code` (MMS leaf stem code)
  - `title` (official MMS title from `data/mms-2026-01.json`)
  - `parent_title` (immediate dot-hierarchy parent title from `data/mms-2026-01.json`)
  - `synonyms` (case-insensitively deduplicated `indexTerm` labels plus `inclusion` labels where present, excluding exact matches to `title`; **82,102** `indexTerm` strings added; `0` additional `inclusion` strings; `4,590` leaves had no extra synonym beyond their title).
- **Explicitly excluded:** `exclusion` labels and `definition` / `longDefinition` text.
- **Built by:** `scripts/build_index.py` (deterministic SHA-256 `5915E9AB736C95D454F352A2E2652BC613BF153FF7BD8614056BAC4567B30645`) from local `data/raw_sources/who_api/` (15,912 fetched files, gitignored).
- **Attribution & licence:** Derived from WHO ICD-11 MMS `2026-01` via the WHO ICD-API (`CC BY-ND 3.0 IGO`, https://creativecommons.org/licenses/by-nd/3.0/igo/). Attribution to the World Health Organization (WHO).
