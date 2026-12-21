# Decisions Log

Entries are appended as decisions are made and committed together with the
corresponding code. Each entry records date/time, commit subject, options
considered, evidence, and what to revisit.

---

## D01 — Repository location
- **Date/Time:** 2026-12-20T00:37+05:30
- **Commit:** `chore: init repo with gitignore and LF gitattributes` (`9a20019`)
- **Decision:** Create the git repository at `C:\Users\LENOVO\Documents\sugen-icd11`.
- **Options considered:** (a) Default scratch directory under `.gemini\antigravity\scratch`; (b) persistent directory under `C:\Users\LENOVO\Documents\sugen-icd11`.
- **Evidence:** The scratch directory may be cleaned up, whereas the deliverable requires a persistent repository submitted as a git bundle with intact commit history.
- **Revisit:** None needed; confirm clean clone from a fresh directory/bundle before submission (Phase 7).

## D02 — Python 3.12-slim base image and minimal Phase 0 dependencies
- **Date/Time:** 2026-12-20T00:37+05:30
- **Commit:** `feat(phase0): add docker skeleton and streaming dummy coder`
- **Decision:** Pin `Dockerfile` to `python:3.12-slim` and keep Phase 0 `requirements.txt` free of third-party packages (stdlib only).
- **Options considered:** (a) `python:3.14-slim` matching local machine; (b) `python:3.12-slim` stable LTS-like target; (c) pre-install heavy ML/API libraries in Phase 0.
- **Evidence:** Local Python is `3.14.5rc1`, a release candidate where many packages lack prebuilt wheels. Using `3.12-slim` and avoiding premature dependencies ensures reliable builds on the Linux grading host (8 CPU, 16 GB RAM, no GPU).
- **Revisit:** When adding retrieval and LLM packages in Phases 1–3, pin exact versions compatible with Python 3.12 (and verify local compatibility if testing outside Docker).

## D03 — Force LF line endings via `.gitattributes`
- **Date/Time:** 2026-12-20T00:37+05:30
- **Commit:** `chore: init repo with gitignore and LF gitattributes` (`9a20019`)
- **Decision:** Add `.gitattributes` enforcing `eol=lf` for all text/source/data/Docker files.
- **Options considered:** (a) Default Windows CRLF handling; (b) enforce LF via `.gitattributes`.
- **Evidence:** Development is on Windows while the grading container is Linux; CRLF endings break shell scripts/shebangs and create noisy diffs.
- **Revisit:** Verify no CRLF files enter the repo before creating the final git bundle.

## D04 — Docker Desktop daemon unavailable; Docker run deferred
- **Date/Time:** 2026-12-20T00:37+05:30
- **Commit:** `feat(phase0): add docker skeleton and streaming dummy coder`
- **Decision:** Complete Phase 0 skeleton and verify the coder locally with Python now; defer Phase 0 step 6 (`docker compose run coder /in/notes.jsonl /out/predictions.jsonl` with dummy `HTTPS_PROXY`) until Docker Desktop is running.
- **Options considered:** (a) Block all Phase 0 work until WSL2 + Docker Desktop are installed and started; (b) complete repo/skeleton/dummy coder and local verification now, log Docker check as pending.
- **Evidence:** Checked environment: `git version 2.53.0.windows.2`, `Docker version 29.7.2`, `Docker Compose version v5.4.0` are installed, but `docker info` fails (`npipe:////./pipe/dockerDesktopLinuxEngine` not found) and `wsl --status` reports WSL is not installed.
- **Revisit:** Install WSL (`wsl --install` + reboot) and start Docker Desktop (or enable Hyper-V backend), then run the exact Phase 0 step 6 command with a dummy `HTTPS_PROXY` before moving on to container-dependent checks.

## D05 — Streaming dummy coder selects a valid leaf dynamically from MMS
- **Date/Time:** 2026-12-20T00:37+05:30
- **Commit:** `feat(phase0): add docker skeleton and streaming dummy coder`
- **Decision:** Implement `python -m coder <input> <output>` to load `data/mms-2026-01.json`, pick the first sorted stem-normalized `leaf == True` code (`1A00`), and flush each JSONL output line immediately.
- **Options considered:** (a) Hardcode a single leaf code string; (b) resolve a real leaf code from `data/mms-2026-01.json` at startup; (c) batch writes at the end.
- **Evidence:** The hard constraints require every output code to be a valid MMS leaf stem and every line flushed immediately so mid-run termination preserves partial output. Resolving from `mms-2026-01.json` verifies the data-loading path inside the container from day one.
- **Revisit:** Replace dummy code selection with `coder/validate.py` + hierarchy module (Phase 1) and retrieval baseline (Phase 2).

## D06 — `z_sibling()` handles depth-2 `.Z` and depth-3 `Z` unspecified siblings and excludes self
- **Date/Time:** 2026-12-20T16:43+05:30
- **Commit:** `feat(phase1): add MMS validation, hierarchy helpers, and tests`
- **Decision:** Compute `z_sibling(code)` using `f"{parent}Z"` when `parent` contains a dot (depth-3) and `f"{parent}.Z"` otherwise (depth-2), returning `None` if `code` itself is that unspecified code.
- **Options considered:** (a) Check only `f"{parent}.Z"`; (b) handle both `.Z` and depth-3 `...Z`, returning self when already unspecified; (c) handle both `.Z` and depth-3 `...Z`, excluding self.
- **Evidence:** In `mms-2026-01.json`, all 2,822 `Z`-ending codes are leaves, residuals, and have URIs ending in `/unspecified`; 877 of them are depth-3 codes without a dot before `Z` (including 3 dev gold codes: `FA25.2Z`, `BC81.3Z`, `5A00.2Z`), and no parent has more than one `Z` child. Option (a) would miss all depth-3 unspecified siblings; option (c) matches the standard tree definition of `siblings()` (excluding self).
- **Revisit:** In Phase 3 (selector slot 2–3 / post-processing), decide explicitly whether to also check depth-1 block residuals (e.g. `1F4Z`) when a depth-2 parent has no `Z` sibling.

## D07 — Keep `pytest` in `requirements-dev.txt`, outside the Docker image
- **Date/Time:** 2026-12-20T16:43+05:30
- **Commit:** `feat(phase1): add MMS validation, hierarchy helpers, and tests`
- **Decision:** Pin `pytest==9.2.0` in `requirements-dev.txt` while keeping runtime `requirements.txt` unchanged.
- **Options considered:** (a) Put `pytest` in `requirements.txt`; (b) split dev/test dependencies into `requirements-dev.txt`.
- **Evidence:** `pytest` is not needed to run `python -m coder` inside the grading container; keeping it out keeps the Docker build smaller and faster and satisfies the minimal-runtime-dependency rule. `pytest 9.2.0` declares `Requires-Python: >=3.10`.
- **Revisit:** Add any future test-only tooling (e.g., mocks, linters) to `requirements-dev.txt` with exact pins.

## D08 — Pure-stdlib BM25 leaf-only titles baseline (Phase 2b-A)
- **Date/Time:** 2026-12-20T17:10+05:30
- **Commit:** `feat(phase2b-A): add stdlib BM25 leaf retriever, recall eval, and tests`
- **Decision:** Implement Okapi BM25 (`k1=1.5`, `b=0.75`, inverted index) in pure Python stdlib over all 15,912 MMS leaf codes using `title + parent title`, inject up to `min(8, k // 4)` unique `z_sibling` codes for top parents when `k > 3` (leaving ranks 1–3 untouched), and use top-3 as the no-key fallback in `coder/__main__.py`.
- **Options considered:** (a) `rank-bm25` third-party dependency; (b) pure-stdlib inverted-index Okapi BM25; (c) always keep pure BM25 order vs. inject `z_sibling`s for top parents.
- **Evidence:** Zero added runtime dependencies (Docker image remains stdlib-only and Python 3.12/3.14 clean). On the 60 dev notes (`eval/recall.py`, full note text as query, 4.12s index build, 8.5 ms/note):
  - `z_siblings=True`: top-1 `7/60 (0.117)`, recall@3 `10/60 (0.167)`, recall@10 `20/60 (0.333)`, recall@20 `25/60 (0.417)`, recall@40 `33/60 (0.550)` (`ambient_transcript` r@40=`0.800`, `typed_consult` r@40=`0.517`, `short_consult` r@40=`0.375`).
  - `z_siblings=False`: identical through recall@20, recall@40 `34/60 (0.567)` (`typed_consult` `0.552`) — injecting up to 8 `z_sibling`s displaced 1 gold code from ranks 33–40.
  - `eval/score.py`: `notes 60  missing predictions 0  invalid codes 0  duplicate ids 0` → **`SCORE 10.0 / 75`** (up from `0.0 / 75`).
- **Revisit:** (1) Titles-only misses synonyms/abbreviations heavily, especially on `short_consult` (`r@40=0.375`) — address in Phase 2b-B via WHO ICD-API `2026-01` `indexTerm`/`inclusion`/`definition` enrichment and dense embeddings. (2) Keep `z_sibling` injection conservative (or append beyond 40 / let the Phase 3 selector see both) once recall@40 is stronger. (3) Passing the already-loaded `catalog` into `parent()`/`z_sibling()` will cut `z_sibling` overhead from `8.5 ms/note` to `~1.5 ms/note`.

## D09 — Keep-alive, polite concurrency, and adaptive throttling in `scripts/fetch_who.py`
- **Date/Time:** 2026-12-20T17:34+05:30
- **Commit:** `feat(phase2b-B): add keep-alive, adaptive concurrency, and rate limiting to fetch_who.py`
- **Decision:** Add thread-local HTTPS keep-alive (`http.client.HTTPSConnection`), `--workers` (default `4`, max `8`), shared rate limiter (`--rate`, default `6.0 req/s`), thread-safe OAuth token refresh with generation counter, `Retry-After` + backoff on 429/5xx, automatic worker/rate scale-down on sustained errors, resume + atomic writes, and end-of-run summary listing failed codes.
- **Options considered:** (a) Keep sequential `urllib.request` (`0.91 req/s`, ~4.9h for 15,912 leaves); (b) add `requests`/`httpx` third-party dependency; (c) pure-stdlib `http.client` keep-alive + `ThreadPoolExecutor` + adaptive throttling.
- **Evidence:** Zero added dependencies. Tested on 200 new leaf codes (`--workers 4 --rate 6.0 --limit-pending 200`): `fetched=200 skipped=20 failed=0 elapsed=33.7s avg_rate=5.94 req/s` (~44 min remaining for 15,692 unsaved leaves, ~45 min for all 15,912; 6.5x faster than sequential).
- **Revisit:** Re-evaluate `--rate` / `--workers` only if WHO returns 429s during the full run; keep raw JSON gitignored and build the committed compact index offline in Phase 2b-B-2.

## D10 — Enriched WHO ICD-API leaf index and uniform BM25 weights (Phase 2b-B-2)
- **Date/Time:** 2026-12-20T23:28+05:30
- **Commit:** `feat(phase2b-B-2): build compact WHO-enriched index and update BM25 retriever`
- **Decision:** Build `data/index/leaves_index.jsonl` (5.18 MB, 15,912 leaves, 82,102 deduped `indexTerm` synonyms, excluding `exclusion` and `definition` text) offline from `data/raw_sources/who_api/`. Update `coder/retrieve.py` to load only `data/index/leaves_index.jsonl` (plus `mms-2026-01.json` for leaf/`z_sibling` validation) with pure-stdlib field-weighted Okapi BM25, defaulting to uniform weights `(title=1.0, synonyms=1.0, parent_title=1.0)`.
- **Options considered:** Compared four simple weightings on the 60 dev notes (full note text as query, `z_siblings=True`):
  - Titles-only baseline (Phase 2b-A): top-1 `0.117`, r@3 `0.167`, r@10 `0.333`, r@20 `0.417`, r@40 `0.550`, `SCORE 10.0 / 75`.
  - `(1.0, 1.0, 1.0)` (chosen): top-1 `0.200`, r@3 `0.317`, r@10 `0.550`, r@20 `0.617`, r@40 **`0.750`** (`0.733` w/o z), **`SCORE 17.9 / 75`**.
  - `(2.0, 1.0, 0.5)`: top-1 `0.183`, r@3 `0.333`, r@10 `0.567`, r@20 `0.617`, r@40 `0.717`, `SCORE 17.5 / 75`.
  - `(2.0, 1.5, 0.5)`: top-1 `0.167`, r@3 `0.300`, r@10 `0.583`, r@20 `0.617`, r@40 `0.683` (`0.717` w/o z), `SCORE 15.8 / 75`.
  - `(3.0, 2.0, 0.5)`: top-1 `0.200`, r@3 `0.300`, r@10 `0.567`, r@20 `0.617`, r@40 `0.700`, `SCORE 17.5 / 75`.
- **Evidence:** Adding WHO synonyms lifted recall@40 from `0.550` to **`0.750`** (+20.0 pp) and `SCORE` from `10.0/75` to **`17.9/75`** (+7.9 pts), while cutting index load time from `4.12s` to `0.35s`. Down-weighting `parent_title` hurt recall@40 because short/unspecified leaf titles rely on parent nouns; uniform `(1.0, 1.0, 1.0)` is simplest, avoids tuning to 60 dev notes, and gives the best recall@40 and score. With enriched synonyms, `z_siblings=True` also improved recall@40 (`45/60` vs `44/60`).
- **Revisit:** Re-test field weights and synonym deduplication/length normalization in Phase 5 after Phase 3's extractor replaces noisy full-note queries with concise clinical diagnoses. Note: `0` additional `inclusion` strings were added beyond `indexTerm` across all 15,912 leaves.

## D11 — Add `.dockerignore` and narrow `Dockerfile` `COPY` paths
- **Date/Time:** 2026-12-20T23:31+05:30
- **Commit:** `chore: add .dockerignore and copy only runtime files in Dockerfile`
- **Decision:** Add `.dockerignore` excluding `data/raw_sources/who_api/`, `data/raw_sources/`, `.env`, `out/`, `in/`, `.git`, `__pycache__`, `.pytest_cache`, and dev/eval directories; replace `COPY data/ ./data/` in `Dockerfile` with explicit copies of `data/mms-2026-01.json` and `data/index/`.
- **Options considered:** (a) Keep `COPY data/ ./data/`; (b) add `.dockerignore` and copy only `coder/`, `data/mms-2026-01.json`, and `data/index/`.
- **Evidence:** Raw WHO JSON files (`15,912` files) and `.env` secrets live locally under the repo tree and must never leak into the Docker build context or image.
- **Revisit:** Confirm final image contents and size once Docker Desktop is running (Phase 6/7).

## D12 — Two-call stdlib LLM pipeline, verified cheap model defaults, and guards (Phase 3)
- **Date/Time:** 2026-12-20T23:34+05:30
- **Commit:** `feat(phase3): add two-call LLM pipeline, budget/time guards, and fake-client tests`
- **Decision:** Implement the two-call pipeline (`extract` -> `retrieve(40)` -> `select`) over plain-HTTPS stdlib `urllib.request` (with `ProxyHandler()` honoring `HTTPS_PROXY`), zero new runtime dependencies. Default models and prices (all overridable via env vars):
  - OpenAI: `gpt-4.1-nano` (`$0.10` / 1M input, `$0.40` / 1M output; projected `~$0.12` per 300 notes at ~2,900 in + 260 out tokens/note).
  - Anthropic: `claude-haiku-5-5` (`$0.10` / 1M input, `$0.50` / 1M output for prompts <=100K tokens; projected `~$0.13` per 300 notes).
  - Guards: hard budget stop at `85%` of `$1.00` (`$0.85`), wall-clock guard at `50` minutes, concurrency `8`, per-call timeout `30s`, HTTP retry with exponential backoff, JSON/schema validation with one retry, leaf-only dedupe + pad to 3 from retrieval, and full fallback to retrieval top-3 on any error or missing key.
- **Options considered:** (a) Install `openai` / `anthropic` SDKs; (b) pure-stdlib `urllib.request` with `ProxyHandler`; (c) stronger selector like `gpt-4.1-mini` (`$0.40`/`$1.60` per 1M, `~$0.34`/300 notes) vs cheap default `gpt-4.1-nano` / `claude-haiku-5-5`.
- **Evidence:** Pure stdlib keeps Docker build minimal and avoids SDK version drift. Verified pricing sources on 2026-12-20 (`openai.com` / `microsoft.com` pricing and `anthropic.com` / `claude.com` docs). Both cheap defaults leave >6x headroom below the `$0.85` hard stop, while `OPENAI_SELECT_MODEL` / `ANTHROPIC_SELECT_MODEL` allow upgrading Call 2 without code changes. All tests pass offline using a fake LLM client (zero real API calls).
- **Revisit:** Measure real dev accuracy, latency, and cost/note once API keys are enabled; evaluate `gpt-4.1-mini` as selector (`OPENAI_SELECT_MODEL`) against `gpt-4.1-nano` in Phase 4/5 if selection errors dominate.

## D13 — DEV-ONLY `OPENAI_BASE_URL` option, `--limit`, `--debug-dir`, and `eval/run_dev.py` (Phase 3b)
- **Date/Time:** 2026-12-21T00:40+05:30
- **Commit:** `feat(phase3b): add dev-only OPENAI_BASE_URL, debug logging, --limit, and eval/run_dev.py`
- **Decision:** Add optional `OPENAI_BASE_URL` support in `coder/llm.py` for free OpenAI-compatible dev endpoints (such as Groq), printing `"DEV MODE: non-OpenAI endpoint, not for submission"` on stderr and defaulting token prices to `$0.00` unless explicitly overridden. Keep `api.openai.com` unchanged when unset. Parse float `Retry-After` headers (up to `60s`) on `429` retries, add `--limit` and `--debug-dir` (gitignored/dockerignored under `debug/`) with exact per-note token/cost accounting via `_NoteCountingClient`, and add `eval/run_dev.py` to split errors into selector misses vs retrieval misses.
- **Options considered:** (a) Create a separate Groq script; (b) add minimal `OPENAI_BASE_URL` dev flag to existing `HTTPSLLMClient` so the exact same pipeline code is tested end-to-end.
- **Evidence:** Reusing `HTTPSLLMClient` validates the real extraction/retrieval/selection/retry/JSON logic with zero duplicated code while warning loudly so non-OpenAI endpoints cannot be mistaken for submission config. Web check on 2026-12-21 confirmed Groq decommissioned `llama-3.3-70b-versatile` / `llama-3.1-8b-instant` for free tier in Aug 2026; current free-tier models (e.g. `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`) enforce ~30 RPM and ~8K TPM / 200K TPD.
- **Revisit:** Inspect real Groq dev run debug logs (selector vs retrieval misses) before switching to paid OpenAI/Anthropic evaluation in Phase 4/5.

## D14 — Stop swallowing LLM errors; add secret redaction, fallback reasons, and `--check-llm`
- **Date/Time:** 2026-12-21T00:58+05:30
- **Commit:** `fix(llm): surface redacted HTTP errors, log fallback reasons, and add --check-llm`
- **Decision:** (1) Capture and redact HTTP error response bodies in `HTTPSLLMClient` (`redact_secrets()` + `_extract_http_error_detail()`), (2) pass `error_sink` into `extract_diagnosis()` and `select_codes()` so `LLMError`/timeouts/schema failures are never swallowed, (3) record `fallback_reason` and redacted `error` per note in debug JSON and print a `fallback reasons: ...` + `first error: ...` stderr line at the end of every run with fallbacks/errors, and (4) add `python -m coder --check-llm` for a single-call connectivity check.
- **Options considered:** (a) Only add logging to `HTTPSLLMClient`; (b) surface exact redacted errors through per-note debug JSON, end-of-run summary, and `--check-llm`.
- **Evidence:** User ran `limit=5` against Groq with `OPENAI_MODEL=llama-3.3-70b-versatile` and saw `calls=0 ... elapsed=2.4s` with no error. Inspecting `debug/dev_5/_run_summary.json` proved the env client WAS selected (`provider=openai`, `is_dev_endpoint=true`, `stopped_reason=null`, `elapsed_s=2.38`), meaning HTTP requests were sent and failed, then silently caught by `except LLMError: return None` in `extract.py`/`select.py` while `record_usage()` only ran on HTTP 200. (Likely cause: Groq deprecated `llama-3.3-70b-versatile` on free/developer tiers in Aug 2026; `--check-llm` will confirm the exact HTTP status and message.)
- **Revisit:** Re-run `python -m coder --check-llm` with a current Groq model to confirm live connectivity before the 5-note and 60-note dev runs.

## D15 — Safe `--resume`/`--force`, per-note progress logs, 429 wait budget, and `CODER_TPM_LIMIT`
- **Date/Time:** 2026-12-21T17:39+05:30
- **Commit:** `feat(cli): add --resume/--force, progress logs, 429 wait budget, and CODER_TPM_LIMIT`
- **Decision:** (1) Refuse to overwrite an existing non-empty output file unless `--resume` (skips existing IDs and appends) or `--force` is given; (2) print one flushed progress line per note on stderr (`[12/60] dev-012 ok` or `fallback: <reason>`); (3) parse 429 wait time from either `Retry-After` or body text (`"try again in Xs"`), log `HTTP 429, sleeping Xs`, and raise dev-mode defaults to `max_retries=6`, `max_wait_s=90.0` (submission defaults unchanged at `2` / `30.0s`); (4) add optional dev-only sliding-window `InputTokenPacer` driven by `CODER_TPM_LIMIT` (default unset).
- **Options considered:** (a) Leave default overwrite mode and short 429 retries; (b) add safe resume, progress logs, wait budget, and optional TPM pacing without changing submission defaults.
- **Evidence:** On the first partial Groq `qwen/qwen3.8-27b` run (`debug/dev_60/`), 17/18 completed notes hit top-1 (18/18 top-3, 0 retrieval misses), and all 4 fallbacks were Groq's `7,000 ITPM` HTTP 429 (`"Please try again in 22.7s"`), sleeping silently. Re-running accidentally overwrote the 18 completed lines.
- **Revisit:** Re-run all 60 dev notes with `--resume`, `CODER_CONCURRENCY=1`, and `CODER_TPM_LIMIT=6500` (or switch to OpenAI `gpt-4.1-nano`) to collect full 60-note baseline stats.

## D16 — Add `--redo-fallbacks` for targeted retry of fallback or null-extract notes
- **Date/Time:** 2026-12-21T17:44+05:30
- **Commit:** `feat(cli): add --redo-fallbacks with backup copy and summary`
- **Decision:** Add `--redo-fallbacks` to `coder/__main__.py`. Given an existing output file and `--debug-dir`, find all IDs whose debug JSON has `used_fallback=true` or `extracted=null`, write `<output>.bak` via `shutil.copy2`, atomically remove only those IDs from the output file, re-run only those IDs through the normal LLM path (appending and updating debug JSONs), print per-note progress, and emit `redo-fallbacks summary: redone=..., still_fallback=...` (with reason breakdown).
- **Options considered:** (a) Re-run all 60 notes with `--force` (slow on rate-limited free tiers); (b) targeted `--redo-fallbacks` that backs up first and preserves all good predictions verbatim.
- **Evidence:** Avoids re-spending 20+ minutes/tokens on notes that already succeeded while safely keeping a `.bak` rollback copy. No-op when zero fallback IDs exist (does not touch the output file or create `.bak`).
- **Revisit:** Use after the current `dev_60` run finishes to cleanly retry only any remaining 429/fallback notes before Phase 4 analysis.
