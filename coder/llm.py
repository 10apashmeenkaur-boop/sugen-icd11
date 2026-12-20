"""Minimal HTTPS client wrapper for OpenAI and Anthropic APIs (stdlib only).

Reads API keys strictly from OPENAI_API_KEY and ANTHROPIC_API_KEY environment
variables, honors HTTPS_PROXY via urllib's ProxyHandler, enforces timeouts,
retries transient failures with exponential backoff, and tracks token cost via
BudgetTracker. Never logs or prints API keys.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from coder.budget import BudgetTracker, compute_cost_usd

OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

# Verified 2026-12-20 defaults (per 1M tokens):
#   OpenAI gpt-4.1-nano:      $0.10 input / $0.40 output
#   Anthropic claude-haiku-5-5: $0.10 input / $0.50 output (<=100K prompt tokens)
DEFAULT_OPENAI_MODEL = "gpt-4.1-nano"
DEFAULT_OPENAI_INPUT_PRICE_PER_M = 0.10
DEFAULT_OPENAI_OUTPUT_PRICE_PER_M = 0.40

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
DEFAULT_ANTHROPIC_INPUT_PRICE_PER_M = 0.10
DEFAULT_ANTHROPIC_OUTPUT_PRICE_PER_M = 0.50

RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_SECRET_TOKEN_RE = re.compile(r"\b(?:sk|gsk|xai)-[A-Za-z0-9_\-]{8,}\b")
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.IGNORECASE)


def redact_secrets(text: object, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact API keys and Bearer tokens from error/log messages."""
    s = str(text)
    candidates = [
        os.environ.get("OPENAI_API_KEY", "").strip(),
        os.environ.get("ANTHROPIC_API_KEY", "").strip(),
        *extra_secrets,
    ]
    for secret in candidates:
        if secret and len(secret) >= 6 and secret in s:
            s = s.replace(secret, "[REDACTED]")
    s = _BEARER_RE.sub(r"\1[REDACTED]", s)
    s = _SECRET_TOKEN_RE.sub("[REDACTED]", s)
    return s


def _extract_http_error_detail(exc: urllib.error.HTTPError, api_key: str) -> str:
    """Safely read a short redacted error snippet from an HTTPError body."""
    try:
        raw = exc.read(600)
    except Exception:
        return ""
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                text = str(err["message"])
            elif isinstance(err, str) and err:
                text = err
            elif data.get("message"):
                text = str(data["message"])
    except json.JSONDecodeError:
        pass
    text = " ".join(text.split())[:240]
    return redact_secrets(text, (api_key,))


class LLMError(RuntimeError):
    """Error raised for failed LLM requests."""

    def __init__(
        self,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
        is_timeout: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.is_timeout = is_timeout


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    provider: str
    model: str


@dataclass(frozen=True)
class LLMConfig:
    provider: str  # "openai" | "anthropic"
    api_key: str
    extract_model: str
    select_model: str
    input_price_per_m: float
    output_price_per_m: float
    timeout_s: float = 30.0
    max_retries: int = 2
    base_backoff_s: float = 1.0
    openai_url: str = OPENAI_URL
    is_dev_endpoint: bool = False


class LLMClient(Protocol):
    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        role: str = "extract",
        max_tokens: int = 300,
        json_mode: bool = True,
    ) -> LLMResponse: ...


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _normalize_openai_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    s = value.strip()
    try:
        return max(0.0, min(60.0, float(s)))
    except ValueError:
        return None


def load_config_from_env() -> LLMConfig | None:
    """Build LLMConfig from environment variables only, or None if no key is set."""
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    preferred = os.environ.get("CODER_PROVIDER", "").strip().lower()

    provider: str | None = None
    if preferred == "openai" and openai_key:
        provider = "openai"
    elif preferred == "anthropic" and anthropic_key:
        provider = "anthropic"
    elif openai_key:
        provider = "openai"
    elif anthropic_key:
        provider = "anthropic"

    if provider is None:
        return None

    timeout_s = _env_float("LLM_TIMEOUT_S", 30.0)
    max_retries = _env_int("LLM_MAX_RETRIES", 2)

    if provider == "openai":
        raw_base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
        is_dev = bool(raw_base_url)
        if is_dev:
            openai_url = _normalize_openai_url(raw_base_url)
            default_in_price = 0.0
            default_out_price = 0.0
            print("DEV MODE: non-OpenAI endpoint, not for submission", file=sys.stderr, flush=True)
        else:
            openai_url = OPENAI_URL
            default_in_price = DEFAULT_OPENAI_INPUT_PRICE_PER_M
            default_out_price = DEFAULT_OPENAI_OUTPUT_PRICE_PER_M

        base_model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
        return LLMConfig(
            provider="openai",
            api_key=openai_key,
            extract_model=os.environ.get("OPENAI_EXTRACT_MODEL", base_model).strip() or base_model,
            select_model=os.environ.get("OPENAI_SELECT_MODEL", base_model).strip() or base_model,
            input_price_per_m=_env_float("OPENAI_INPUT_PRICE_PER_M", default_in_price),
            output_price_per_m=_env_float("OPENAI_OUTPUT_PRICE_PER_M", default_out_price),
            timeout_s=timeout_s,
            max_retries=max_retries,
            openai_url=openai_url,
            is_dev_endpoint=is_dev,
        )

    base_model = os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL).strip() or DEFAULT_ANTHROPIC_MODEL
    return LLMConfig(
        provider="anthropic",
        api_key=anthropic_key,
        extract_model=os.environ.get("ANTHROPIC_EXTRACT_MODEL", base_model).strip() or base_model,
        select_model=os.environ.get("ANTHROPIC_SELECT_MODEL", base_model).strip() or base_model,
        input_price_per_m=_env_float("ANTHROPIC_INPUT_PRICE_PER_M", DEFAULT_ANTHROPIC_INPUT_PRICE_PER_M),
        output_price_per_m=_env_float("ANTHROPIC_OUTPUT_PRICE_PER_M", DEFAULT_ANTHROPIC_OUTPUT_PRICE_PER_M),
        timeout_s=timeout_s,
        max_retries=max_retries,
    )


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a strict JSON object from model output (strips optional markdown fence)."""
    if not isinstance(raw_text, str):
        raise ValueError("LLM response text is not a string")
    text = raw_text.strip()
    if not text:
        raise ValueError("LLM response text is empty")
    match = _FENCE_RE.match(text)
    if match:
        text = match.group(1).strip()
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


class HTTPSLLMClient:
    """Plain-HTTPS OpenAI / Anthropic client honoring HTTPS_PROXY."""

    def __init__(self, config: LLMConfig, budget: BudgetTracker) -> None:
        self.config = config
        self.budget = budget
        # urllib.request.ProxyHandler() automatically reads HTTP_PROXY / HTTPS_PROXY / NO_PROXY.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler())

    def _model_for_role(self, role: str) -> str:
        return self.config.select_model if role == "select" else self.config.extract_model

    def _build_request(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        json_mode: bool,
    ) -> urllib.request.Request:
        if self.config.provider == "openai":
            payload: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0,
                "max_tokens": max_tokens,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            headers = {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "sugen-icd11-coder/1.0",
            }
            return urllib.request.Request(
                self.config.openai_url,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers=headers,
            )

        payload = {
            "model": model,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
            "User-Agent": "sugen-icd11-coder/1.0",
        }
        return urllib.request.Request(
            ANTHROPIC_URL,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )

    def _parse_response(self, raw_body: bytes, model: str) -> LLMResponse:
        data = json.loads(raw_body.decode("utf-8"))
        if self.config.provider == "openai":
            choices = data.get("choices") or []
            if not choices:
                raise LLMError("OpenAI response contained no choices", retryable=False)
            text = str((choices[0].get("message") or {}).get("content") or "")
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
        else:
            blocks = data.get("content") or []
            text_parts = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
            text = "".join(text_parts)
            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)

        cost = compute_cost_usd(
            in_tok,
            out_tok,
            self.config.input_price_per_m,
            self.config.output_price_per_m,
        )
        return LLMResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
            provider=self.config.provider,
            model=model,
        )

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        role: str = "extract",
        max_tokens: int = 300,
        json_mode: bool = True,
    ) -> LLMResponse:
        model = self._model_for_role(role)
        # Rough conservative pre-call estimate (~4 chars/token) to guard before sending.
        est_in_tokens = max(50, (len(system_prompt) + len(user_prompt)) // 4)
        est_cost = compute_cost_usd(
            est_in_tokens,
            max_tokens // 2,
            self.config.input_price_per_m,
            self.config.output_price_per_m,
        )

        last_err: Exception | None = None
        attempts = max(1, self.config.max_retries + 1)
        for attempt in range(attempts):
            self.budget.ensure_can_call(est_cost)
            req = self._build_request(model, system_prompt, user_prompt, max_tokens, json_mode)
            try:
                with self._opener.open(req, timeout=self.config.timeout_s) as resp:
                    body = resp.read()
                parsed = self._parse_response(body, model)
                self.budget.record_usage(
                    parsed.input_tokens,
                    parsed.output_tokens,
                    parsed.cost_usd,
                    is_retry=(attempt > 0),
                )
                return parsed
            except urllib.error.HTTPError as exc:
                retryable = exc.code in RETRYABLE_HTTP_CODES
                detail = _extract_http_error_detail(exc, self.config.api_key)
                msg = f"{self.config.provider} HTTP {exc.code} ({exc.reason})"
                if detail:
                    msg = f"{msg}: {detail}"
                last_err = LLMError(
                    redact_secrets(msg, (self.config.api_key,)),
                    retryable=retryable,
                    status_code=exc.code,
                    is_timeout=(exc.code == 408),
                )
                if not retryable or attempt == attempts - 1:
                    raise last_err from None
                retry_after = _parse_retry_after(exc.headers.get("Retry-After") if exc.headers else None)
                if retry_after is not None:
                    sleep_s = retry_after
                else:
                    sleep_s = min(60.0, self.config.base_backoff_s * (2 ** attempt) + random.uniform(0.0, 0.3))
                time.sleep(sleep_s)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                is_to = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
                msg = redact_secrets(f"{self.config.provider} {type(exc).__name__}: {exc}", (self.config.api_key,))
                last_err = LLMError(msg, retryable=True, is_timeout=is_to)
                if attempt == attempts - 1:
                    raise last_err from None
                sleep_s = min(15.0, self.config.base_backoff_s * (2 ** attempt) + random.uniform(0.0, 0.3))
                time.sleep(sleep_s)

        raise LLMError(redact_secrets(f"{self.config.provider} request failed: {last_err}", (self.config.api_key,)), retryable=True)


def endpoint_host(config: LLMConfig) -> str:
    """Return the hostname of the configured LLM endpoint."""
    url = config.openai_url if config.provider == "openai" else ANTHROPIC_URL
    return urllib.parse.urlsplit(url).netloc or url


def check_llm_connection(client: LLMClient) -> tuple[bool, str]:
    """Make one tiny diagnostic call and return (ok, redacted_status_message)."""
    try:
        resp = client.complete(
            system_prompt='Reply with strict JSON only: {"ok": true}',
            user_prompt="ping",
            role="extract",
            max_tokens=32,
            json_mode=True,
        )
        preview = " ".join(resp.text.split())[:80]
        return True, f"ok (in_tok={resp.input_tokens}, out_tok={resp.output_tokens}, reply={preview!r})"
    except Exception as exc:
        cfg = getattr(client, "config", None)
        extra = (cfg.api_key,) if cfg is not None else ()
        return False, redact_secrets(f"{type(exc).__name__}: {exc}", extra)


def build_default_client(budget: BudgetTracker) -> LLMClient | None:
    """Return an HTTPSLLMClient if an API key is configured in env, else None."""
    config = load_config_from_env()
    if config is None:
        return None
    return HTTPSLLMClient(config, budget)
