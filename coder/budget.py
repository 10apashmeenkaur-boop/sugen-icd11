"""Thread-safe token, cost, and wall-clock guards for LLM coding runs."""
from __future__ import annotations

import threading
import time
from typing import Any

DEFAULT_BUDGET_USD = 1.00
DEFAULT_STOP_RATIO = 0.85
DEFAULT_WALL_CLOCK_S = 50.0 * 60.0
DEFAULT_CONCURRENCY = 8


class BudgetExceededError(RuntimeError):
    """Raised when the hard cost guard trips and calls must switch to fallback."""


class TimeLimitExceededError(RuntimeError):
    """Raised when the wall-clock guard trips and calls must switch to fallback."""


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_price_per_m: float,
    output_price_per_m: float,
) -> float:
    """Compute USD cost given token counts and per-million-token prices."""
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    return (in_tok * input_price_per_m + out_tok * output_price_per_m) / 1_000_000.0


class BudgetTracker:
    """Tracks cumulative LLM usage, enforces hard budget and wall-clock caps."""

    def __init__(
        self,
        max_budget_usd: float = DEFAULT_BUDGET_USD,
        stop_ratio: float = DEFAULT_STOP_RATIO,
        wall_clock_limit_s: float = DEFAULT_WALL_CLOCK_S,
        start_time: float | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self.max_budget_usd = float(max_budget_usd)
        self.stop_ratio = float(stop_ratio)
        self.hard_limit_usd = self.max_budget_usd * self.stop_ratio
        self.wall_clock_limit_s = float(wall_clock_limit_s)
        self._start_time = time.monotonic() if start_time is None else float(start_time)

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost_usd = 0.0
        self.calls = 0
        self.retries = 0
        self.stopped_reason: str | None = None

    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._start_time)

    def check_can_call(self, estimated_cost_usd: float = 0.0) -> tuple[bool, str | None]:
        """Return (allowed, reason) without raising."""
        with self._lock:
            if self.stopped_reason is not None:
                return False, self.stopped_reason
            if self.elapsed_s() >= self.wall_clock_limit_s:
                self.stopped_reason = "wall_clock"
                return False, "wall_clock"
            if self.total_cost_usd + max(0.0, estimated_cost_usd) >= self.hard_limit_usd:
                self.stopped_reason = "budget"
                return False, "budget"
            return True, None

    def ensure_can_call(self, estimated_cost_usd: float = 0.0) -> None:
        """Raise BudgetExceededError or TimeLimitExceededError if guarded."""
        allowed, reason = self.check_can_call(estimated_cost_usd)
        if not allowed:
            if reason == "wall_clock":
                raise TimeLimitExceededError(
                    f"Wall-clock guard reached ({self.elapsed_s():.1f}s >= {self.wall_clock_limit_s:.1f}s)"
                )
            raise BudgetExceededError(
                f"Budget guard reached (${self.total_cost_usd:.4f} >= ${self.hard_limit_usd:.4f})"
            )

    def record_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        is_retry: bool = False,
    ) -> None:
        """Record actual usage for one completed API call."""
        with self._lock:
            self.total_input_tokens += max(0, int(input_tokens))
            self.total_output_tokens += max(0, int(output_tokens))
            self.total_cost_usd += max(0.0, float(cost_usd))
            self.calls += 1
            if is_retry:
                self.retries += 1
            if self.stopped_reason is None and self.total_cost_usd >= self.hard_limit_usd:
                self.stopped_reason = "budget"

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "calls": self.calls,
                "retries": self.retries,
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "cost_usd": self.total_cost_usd,
                "hard_limit_usd": self.hard_limit_usd,
                "elapsed_s": self.elapsed_s(),
                "wall_clock_limit_s": self.wall_clock_limit_s,
                "stopped_reason": self.stopped_reason,
            }
