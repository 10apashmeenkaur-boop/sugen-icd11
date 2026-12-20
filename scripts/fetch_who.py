"""Fetch ICD-11 MMS 2026-01 leaf entity JSON from the official WHO ICD-API.

Reads ICD_CLIENT_ID and ICD_CLIENT_SECRET from the environment or a local .env
file (never prints or logs credentials). Saves one JSON file per leaf code
under data/raw_sources/who_api/ (gitignored) with resume support.

Usage:
    python scripts/fetch_who.py --limit 20
    python scripts/fetch_who.py --codes 1A07.Z 1F40.Z BC81.3Z DA61
    python scripts/fetch_who.py  # full fetch of all leaf codes
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coder.validate import DEFAULT_MMS_PATH, load_catalog, norm  # noqa: E402

TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
DEFAULT_RELEASE = "2026-01"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "raw_sources" / "who_api"
DEFAULT_ENV_PATH = REPO_ROOT / ".env"
RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})


def load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE lines from .env into os.environ without overwriting."""
    if not env_path.is_file():
        return
    with env_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def get_credentials(env_path: Path) -> tuple[str, str]:
    """Return (client_id, client_secret) from env or .env without leaking values."""
    load_dotenv(env_path)
    client_id = os.environ.get("ICD_CLIENT_ID", "").strip()
    client_secret = os.environ.get("ICD_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise SystemExit(
            "Missing ICD_CLIENT_ID or ICD_CLIENT_SECRET in environment or .env"
        )
    return client_id, client_secret


def to_release_api_url(raw_uri: str, release: str) -> str:
    """Convert an MMS linearization URI to the versioned HTTPS ICD-API URL."""
    uri = raw_uri.strip()
    if uri.startswith("http://"):
        uri = "https://" + uri[len("http://"):]
    marker = "/icd/release/11/mms/"
    if marker in uri:
        return uri.replace(marker, f"/icd/release/11/{release}/mms/", 1)
    return uri


def safe_filename(code: str) -> str:
    """Map a normalized MMS stem code to a safe JSON filename."""
    cleaned = code.strip().upper().replace("/", "_").replace("&", "_")
    return f"{cleaned}.json"


class WhoTokenManager:
    """Caches an OAuth 2.0 client_credentials token and refreshes before expiry."""

    def __init__(self, client_id: str, client_secret: str, timeout: float = 30.0) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._timeout = timeout
        self._token: str | None = None
        self._expires_at: float = 0.0

    def get_token(self, force_refresh: bool = False) -> str:
        now = time.monotonic()
        if not force_refresh and self._token and now < self._expires_at:
            return self._token
        body = urllib.parse.urlencode(
            {
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": "icdapi_access",
                "grant_type": "client_credentials",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            TOKEN_URL,
            data=body,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        last_exc: Exception | None = None
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                token = payload.get("access_token")
                if not token:
                    raise RuntimeError("Token response did not contain access_token")
                expires_in = float(payload.get("expires_in", 3600))
                # Refresh 2 minutes early (or 10% early for short tokens).
                margin = min(120.0, expires_in * 0.1)
                self._token = str(token)
                self._expires_at = time.monotonic() + max(10.0, expires_in - margin)
                return self._token
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in RETRYABLE_HTTP_CODES or attempt == 4:
                    raise RuntimeError(f"Token request failed with HTTP {exc.code}") from None
            except Exception as exc:
                last_exc = exc
                if attempt == 4:
                    raise RuntimeError(f"Token request failed: {type(exc).__name__}") from None
            sleep_s = (2 ** attempt) + random.uniform(0.0, 0.5)
            print(f"token retry {attempt + 1} in {sleep_s:.1f}s", file=sys.stderr, flush=True)
            time.sleep(sleep_s)
        raise RuntimeError(f"Token request failed: {type(last_exc).__name__}")


def fetch_entity(
    url: str,
    token_mgr: WhoTokenManager,
    language: str = "en",
    timeout: float = 30.0,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Fetch a single entity JSON with retry/backoff and 401 token refresh."""
    refreshed_on_401 = False
    for attempt in range(max_retries):
        token = token_mgr.get_token(force_refresh=refreshed_on_401)
        req = urllib.request.Request(
            url,
            method="GET",
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "Accept-Language": language,
                "API-Version": "v2",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 401 and not refreshed_on_401:
                refreshed_on_401 = True
                print(f"401 received for {url}; refreshing token once", file=sys.stderr, flush=True)
                continue
            if exc.code in RETRYABLE_HTTP_CODES and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    sleep_s = min(60.0, float(retry_after))
                else:
                    sleep_s = min(60.0, (2 ** attempt) + random.uniform(0.0, 0.5))
                print(f"HTTP {exc.code} for {url}; retry {attempt + 1} in {sleep_s:.1f}s", file=sys.stderr, flush=True)
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"HTTP {exc.code} ({exc.reason}) fetching {url}") from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt < max_retries - 1:
                sleep_s = min(60.0, (2 ** attempt) + random.uniform(0.0, 0.5))
                print(f"{type(exc).__name__} for {url}; retry {attempt + 1} in {sleep_s:.1f}s", file=sys.stderr, flush=True)
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"{type(exc).__name__} fetching {url}: {exc}") from None
    raise RuntimeError(f"Exhausted retries fetching {url}")


def select_codes(
    catalog_leaf_codes: frozenset[str],
    requested_codes: list[str] | None,
    limit: int | None,
) -> list[str]:
    if requested_codes:
        out: list[str] = []
        seen: set[str] = set()
        for raw in requested_codes:
            c = norm(raw)
            if c is None or c not in catalog_leaf_codes:
                raise SystemExit(f"Requested code is not a valid MMS leaf: {raw!r}")
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out[:limit] if limit is not None else out
    codes = sorted(catalog_leaf_codes)
    return codes[:limit] if limit is not None else codes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch WHO ICD-11 MMS leaf entities via ICD-API")
    ap.add_argument("--mms", type=Path, default=DEFAULT_MMS_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    ap.add_argument("--release", default=DEFAULT_RELEASE)
    ap.add_argument("--language", default="en")
    ap.add_argument("--delay", type=float, default=0.15, help="Seconds to wait between API requests")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=None, help="Maximum number of codes to process")
    ap.add_argument("--codes", nargs="*", default=None, help="Specific MMS leaf codes to fetch")
    args = ap.parse_args(argv)

    catalog = load_catalog(args.mms)
    target_codes = select_codes(catalog.leaf_codes, args.codes, args.limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Check if any work remains before requesting a token.
    pending: list[str] = []
    skipped = 0
    for code in target_codes:
        out_path = args.out_dir / safe_filename(code)
        if out_path.is_file() and out_path.stat().st_size > 0:
            skipped += 1
        else:
            pending.append(code)

    print(
        f"release={args.release} lang={args.language} target={len(target_codes)} "
        f"skipped={skipped} pending={len(pending)} out_dir={args.out_dir}",
        flush=True,
    )
    if not pending:
        print("nothing to fetch", flush=True)
        return 0

    client_id, client_secret = get_credentials(args.env_file)
    token_mgr = WhoTokenManager(client_id, client_secret, timeout=args.timeout)

    fetched = 0
    failed: list[tuple[str, str]] = []
    t0 = time.perf_counter()

    for idx, code in enumerate(pending, 1):
        entry = catalog.by_code[code]
        raw_uri = str(entry.get("uri") or "")
        url = to_release_api_url(raw_uri, args.release)
        out_path = args.out_dir / safe_filename(code)
        tmp_path = out_path.with_suffix(".json.tmp")
        try:
            data = fetch_entity(
                url,
                token_mgr,
                language=args.language,
                timeout=args.timeout,
            )
            tmp_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
                newline="\n",
            )
            tmp_path.replace(out_path)
            fetched += 1
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            failed.append((code, str(exc)))
            print(f"[{idx}/{len(pending)}] FAIL {code}: {exc}", file=sys.stderr, flush=True)

        if idx == 1 or idx % 10 == 0 or idx == len(pending):
            elapsed = time.perf_counter() - t0
            rate = idx / elapsed if elapsed > 0 else 0.0
            print(
                f"[{idx}/{len(pending)}] fetched={fetched} failed={len(failed)} "
                f"elapsed={elapsed:.1f}s ({rate:.2f} req/s)",
                flush=True,
            )

        if idx < len(pending) and args.delay > 0:
            time.sleep(args.delay)

    if failed:
        print(f"completed with {len(failed)} failures", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
