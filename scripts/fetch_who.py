"""Fetch ICD-11 MMS 2026-01 leaf entity JSON from the official WHO ICD-API.

Reads ICD_CLIENT_ID and ICD_CLIENT_SECRET from the environment or a local .env
file (never prints or logs credentials). Saves one JSON file per leaf code
under data/raw_sources/who_api/ (gitignored) with resume support, per-worker
HTTPS keep-alive connections, thread-safe OAuth token refresh, a shared rate
limiter, and automatic throttling when the server returns many errors.

Usage:
    python scripts/fetch_who.py --limit-pending 200 --workers 4
    python scripts/fetch_who.py --codes 1A07.Z 1F40.Z BC81.3Z DA61
    python scripts/fetch_who.py --workers 4   # full fetch / resume / retry failed
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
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
MAX_WORKERS = 8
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


class AdaptiveThrottle:
    """Shared thread-safe rate limiter and dynamic worker cap.

    Automatically reduces effective concurrency and request rate when recent
    error rates spike (e.g. repeated 429/5xx or connection errors).
    """

    def __init__(self, max_workers: int, max_rps: float, min_rps: float = 0.5) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._max_workers = max(1, min(max_workers, MAX_WORKERS))
        self._effective_workers = self._max_workers
        self._in_flight = 0
        self._max_rps = max(min_rps, max_rps)
        self._current_rps = self._max_rps
        self._min_rps = min_rps
        self._next_slot = 0.0
        self._pause_until = 0.0
        self._recent_outcomes: deque[bool] = deque(maxlen=25)  # True = ok, False = err
        self._last_scale_down = 0.0

    @property
    def effective_workers(self) -> int:
        with self._lock:
            return self._effective_workers

    @property
    def current_rps(self) -> float:
        with self._lock:
            return self._current_rps

    def acquire(self) -> None:
        """Wait for both an active worker slot and a shared rate-limit slot."""
        with self._cond:
            while self._in_flight >= self._effective_workers:
                self._cond.wait(timeout=0.5)
            self._in_flight += 1

        while True:
            with self._lock:
                now = time.monotonic()
                wait_until = max(self._next_slot, self._pause_until)
                if now >= wait_until:
                    interval = 1.0 / self._current_rps
                    self._next_slot = now + interval
                    return
                sleep_s = min(1.0, wait_until - now)
            time.sleep(sleep_s)

    def release(self) -> None:
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self._cond.notify_all()

    def pause_all(self, seconds: float) -> None:
        """Push back the shared rate limit window (e.g. on 429 Retry-After)."""
        if seconds <= 0:
            return
        with self._lock:
            target = time.monotonic() + min(seconds, 60.0)
            if target > self._pause_until:
                self._pause_until = target

    def record_success(self) -> None:
        with self._lock:
            self._recent_outcomes.append(True)

    def record_error(self, is_rate_limit: bool = False) -> None:
        """Record a retryable server/network error and scale down if sustained."""
        msg = None
        with self._cond:
            self._recent_outcomes.append(False)
            now = time.monotonic()
            errors = sum(1 for ok in self._recent_outcomes if not ok)
            cooldown_elapsed = (now - self._last_scale_down) >= 5.0
            should_scale = (
                cooldown_elapsed
                and (
                    (is_rate_limit and errors >= 2)
                    or (len(self._recent_outcomes) >= 10 and errors >= 5)
                )
            )
            if should_scale:
                self._last_scale_down = now
                self._recent_outcomes.clear()
                old_w = self._effective_workers
                old_r = self._current_rps
                if self._effective_workers > 1:
                    self._effective_workers -= 1
                self._current_rps = max(self._min_rps, self._current_rps * 0.65)
                if self._effective_workers != old_w or abs(self._current_rps - old_r) > 0.05:
                    msg = (
                        f"throttle: reducing workers {old_w}->{self._effective_workers}, "
                        f"rate {old_r:.2f}->{self._current_rps:.2f} req/s"
                    )
        if msg:
            print(msg, file=sys.stderr, flush=True)


class WhoTokenManager:
    """Thread-safe OAuth 2.0 client_credentials token cache with early refresh."""

    def __init__(self, client_id: str, client_secret: str, timeout: float = 30.0) -> None:
        self._client_id = client_id
        self._client_secret = client_secret
        self._timeout = timeout
        self._lock = threading.Lock()
        self._token: str | None = None
        self._expires_at: float = 0.0
        self._generation: int = 0

    def get_token(self, stale_generation: int | None = None) -> tuple[str, int]:
        """Return (token, generation). Refreshes if expired or if stale_generation matches."""
        with self._lock:
            now = time.monotonic()
            needs_refresh = (
                self._token is None
                or now >= self._expires_at
                or (stale_generation is not None and stale_generation == self._generation)
            )
            if not needs_refresh:
                return self._token, self._generation  # type: ignore[return-value]
            token, ttl = self._fetch_new_token()
            margin = min(120.0, ttl * 0.1)
            self._token = token
            self._expires_at = time.monotonic() + max(10.0, ttl - margin)
            self._generation += 1
            return self._token, self._generation

    def _fetch_new_token(self) -> tuple[str, float]:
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
                return str(token), expires_in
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


class KeepAliveClient:
    """Thread-local reusable HTTPS keep-alive client for WHO ICD-API."""

    def __init__(self, timeout: float = 30.0) -> None:
        self._timeout = timeout
        self._local = threading.local()

    def _get_conn(self, netloc: str, scheme: str) -> http.client.HTTPConnection:
        conns: dict[tuple[str, str], http.client.HTTPConnection] = getattr(self._local, "conns", None)
        if conns is None:
            conns = {}
            self._local.conns = conns
        key = (scheme, netloc)
        conn = conns.get(key)
        if conn is None:
            if scheme == "https":
                conn = http.client.HTTPSConnection(netloc, timeout=self._timeout)
            else:
                conn = http.client.HTTPConnection(netloc, timeout=self._timeout)
            conns[key] = conn
        return conn

    def _drop_conn(self, netloc: str, scheme: str) -> None:
        conns: dict[tuple[str, str], http.client.HTTPConnection] = getattr(self._local, "conns", {})
        conn = conns.pop((scheme, netloc), None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def get(self, url: str, headers: dict[str, str], max_redirects: int = 3) -> tuple[int, str, dict[str, str], bytes]:
        """Perform a GET using a persistent connection, returning (status, reason, headers_lower, body)."""
        current_url = url
        for _ in range(max_redirects + 1):
            parsed = urllib.parse.urlsplit(current_url)
            scheme = parsed.scheme or "https"
            netloc = parsed.netloc
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"
            conn = self._get_conn(netloc, scheme)
            try:
                conn.request("GET", path, headers={**headers, "Connection": "keep-alive"})
                resp = conn.getresponse()
                body = resp.read()
                resp_headers = {k.lower(): v for k, v in resp.getheaders()}
                status = resp.status
                reason = resp.reason
            except (http.client.HTTPException, OSError):
                self._drop_conn(netloc, scheme)
                raise

            if resp_headers.get("connection", "").lower() == "close":
                self._drop_conn(netloc, scheme)

            if status in (301, 302, 303, 307, 308) and "location" in resp_headers:
                current_url = urllib.parse.urljoin(current_url, resp_headers["location"])
                continue
            return status, reason, resp_headers, body
        raise RuntimeError(f"Too many redirects fetching {url}")


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    s = value.strip()
    try:
        return max(0.0, float(s))
    except ValueError:
        return None


def fetch_entity(
    url: str,
    client: KeepAliveClient,
    token_mgr: WhoTokenManager,
    throttle: AdaptiveThrottle,
    language: str = "en",
    max_retries: int = 5,
) -> dict[str, Any]:
    """Fetch a single entity JSON with keep-alive, throttle, backoff, and 401 refresh."""
    stale_gen: int | None = None
    refreshed_on_401 = False

    for attempt in range(max_retries):
        throttle.acquire()
        try:
            token, gen = token_mgr.get_token(stale_generation=stale_gen)
            stale_gen = None
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
                "Accept-Language": language,
                "API-Version": "v2",
            }
            status, reason, resp_headers, body = client.get(url, headers)
        except (http.client.HTTPException, OSError, RuntimeError) as exc:
            throttle.record_error(is_rate_limit=False)
            if attempt < max_retries - 1:
                sleep_s = min(60.0, (2 ** attempt) + random.uniform(0.0, 0.5))
                print(
                    f"{type(exc).__name__} for {url}; retry {attempt + 1} in {sleep_s:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"{type(exc).__name__} fetching {url}: {exc}") from None
        finally:
            throttle.release()

        if status == 200:
            try:
                data = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                throttle.record_error(is_rate_limit=False)
                if attempt < max_retries - 1:
                    sleep_s = min(60.0, (2 ** attempt) + random.uniform(0.0, 0.5))
                    time.sleep(sleep_s)
                    continue
                raise RuntimeError(f"Invalid JSON for {url}: {exc}") from None
            throttle.record_success()
            return data

        if status == 401 and not refreshed_on_401:
            refreshed_on_401 = True
            stale_gen = gen
            print(f"401 received for {url}; refreshing token", file=sys.stderr, flush=True)
            continue

        if status in RETRYABLE_HTTP_CODES:
            is_rl = status == 429
            throttle.record_error(is_rate_limit=is_rl)
            if attempt < max_retries - 1:
                ra = _parse_retry_after(resp_headers.get("retry-after"))
                sleep_s = min(60.0, ra if ra is not None else (2 ** attempt) + random.uniform(0.0, 0.5))
                if is_rl:
                    throttle.pause_all(sleep_s)
                print(
                    f"HTTP {status} for {url}; retry {attempt + 1} in {sleep_s:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_s)
                continue
            raise RuntimeError(f"HTTP {status} ({reason}) fetching {url}")

        raise RuntimeError(f"HTTP {status} ({reason}) fetching {url}")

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


def _fetch_one(
    code: str,
    url: str,
    out_dir: Path,
    client: KeepAliveClient,
    token_mgr: WhoTokenManager,
    throttle: AdaptiveThrottle,
    language: str,
    max_retries: int,
) -> tuple[str, str | None]:
    out_path = out_dir / safe_filename(code)
    tmp_path = out_path.with_suffix(".json.tmp")
    try:
        data = fetch_entity(
            url,
            client=client,
            token_mgr=token_mgr,
            throttle=throttle,
            language=language,
            max_retries=max_retries,
        )
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
            newline="\n",
        )
        tmp_path.replace(out_path)
        return code, None
    except Exception as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return code, str(exc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch WHO ICD-11 MMS leaf entities via ICD-API")
    ap.add_argument("--mms", type=Path, default=DEFAULT_MMS_PATH)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH)
    ap.add_argument("--release", default=DEFAULT_RELEASE)
    ap.add_argument("--language", default="en")
    ap.add_argument("--workers", type=int, default=4, help=f"Concurrent workers (1-{MAX_WORKERS}, default 4)")
    ap.add_argument("--rate", type=float, default=6.0, help="Max shared requests per second (default 6.0)")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="Maximum total codes to inspect (including already saved)")
    ap.add_argument("--limit-pending", type=int, default=None, help="Maximum unsaved codes to fetch in this run")
    ap.add_argument("--codes", nargs="*", default=None, help="Specific MMS leaf codes to fetch")
    args = ap.parse_args(argv)

    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise SystemExit(f"--workers must be between 1 and {MAX_WORKERS}")
    if args.rate <= 0:
        raise SystemExit("--rate must be > 0")

    catalog = load_catalog(args.mms)
    target_codes = select_codes(catalog.leaf_codes, args.codes, args.limit)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pending: list[str] = []
    skipped = 0
    for code in target_codes:
        out_path = args.out_dir / safe_filename(code)
        if out_path.is_file() and out_path.stat().st_size > 0:
            skipped += 1
        else:
            pending.append(code)

    if args.limit_pending is not None:
        pending = pending[: max(0, args.limit_pending)]

    print(
        f"release={args.release} lang={args.language} workers={args.workers} "
        f"rate={args.rate:.2f}/s target={len(target_codes)} skipped={skipped} "
        f"pending={len(pending)} out_dir={args.out_dir}",
        flush=True,
    )
    if not pending:
        print(f"SUMMARY fetched=0 skipped={skipped} failed=0", flush=True)
        return 0

    client_id, client_secret = get_credentials(args.env_file)
    token_mgr = WhoTokenManager(client_id, client_secret, timeout=args.timeout)
    client = KeepAliveClient(timeout=args.timeout)
    throttle = AdaptiveThrottle(max_workers=args.workers, max_rps=args.rate)

    # Warm token once before fanning out workers.
    token_mgr.get_token()

    fetched = 0
    failed: list[tuple[str, str]] = []
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                _fetch_one,
                code,
                to_release_api_url(str(catalog.by_code[code].get("uri") or ""), args.release),
                args.out_dir,
                client,
                token_mgr,
                throttle,
                args.language,
                args.max_retries,
            )
            for code in pending
        ]
        for idx, fut in enumerate(as_completed(futures), 1):
            code, err = fut.result()
            if err is None:
                fetched += 1
            else:
                failed.append((code, err))
                print(f"[{idx}/{len(pending)}] FAIL {code}: {err}", file=sys.stderr, flush=True)

            if idx == 1 or idx % 25 == 0 or idx == len(pending):
                elapsed = time.perf_counter() - t0
                rate = idx / elapsed if elapsed > 0 else 0.0
                print(
                    f"[{idx}/{len(pending)}] fetched={fetched} failed={len(failed)} "
                    f"workers={throttle.effective_workers} target_rps={throttle.current_rps:.2f} "
                    f"elapsed={elapsed:.1f}s ({rate:.2f} req/s)",
                    flush=True,
                )

    elapsed_total = time.perf_counter() - t0
    avg_rate = len(pending) / elapsed_total if elapsed_total > 0 else 0.0
    print(
        f"SUMMARY fetched={fetched} skipped={skipped} failed={len(failed)} "
        f"elapsed={elapsed_total:.1f}s avg_rate={avg_rate:.2f} req/s",
        flush=True,
    )
    if failed:
        failed_codes = ", ".join(c for c, _ in sorted(failed))
        print(f"FAILED CODES ({len(failed)}): {failed_codes}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
