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
