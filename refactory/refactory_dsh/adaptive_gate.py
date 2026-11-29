"""AIMD-adaptive item concurrency gate.

Replaces a fixed ``BoundedSemaphore`` for the run-wide item limit.  Additive
increase while items complete normally, multiplicative decrease on throttling
signals (rate-limit/overloaded errors from the model backend, or sustained
per-item latency rise above historical norms).  The effective limit is clamped
to [floor, ceiling] so it can never exceed the configured
``max_items_in_flight``.
"""

from __future__ import annotations

import re
import statistics
import threading
import time
from typing import Any, Callable

_THROTTLE_TEXT_MARKERS = ("overloaded", "rate limit", "rate_limit")
_STATUS_CODE_RE = re.compile(
    r'(?:^|(?:status|code|error|http)\s*[:= ]?\s*)(429|529)\b',
    re.IGNORECASE,
)


def is_throttle_error(record: dict[str, Any] | None) -> bool:
    """Whether an item record's error names a rate-limit or overloaded backend.

    Status codes 429/529 are matched only when preceded by a status-code
    context word (status, code, error, http) or at the start of the text,
    so task output like "got 429 items" does not trigger a backoff.
    """
    if not isinstance(record, dict):
        return False
    for field in ("error_text", "fail_reason"):
        text = record.get(field)
        if not text:
            continue
        text_str = str(text)
        if any(m in text_str.lower() for m in _THROTTLE_TEXT_MARKERS):
            return True
        if _STATUS_CODE_RE.search(text_str):
            return True
    return False


class AdaptiveGate:
    """Item concurrency gate with AIMD-adaptive limits.

    ``acquire`` blocks until a slot is available; ``release`` frees one.
    ``report_item`` adjusts the limit after each item: additive increase on
    normal completions, multiplicative decrease on throttle signals or
    sustained per-item latency rise.

    The latency signal is per-item normalized: each item's current duration
    is compared with that same item's historical duration from earlier
    evaluations in the run.  A backoff fires only when the median ratio
    over a window of items with history exceeds ``latency_ratio`` (default
    2.0).  Items without history do not contribute.  This avoids false
    backoffs from naturally heterogeneous item durations.

    The ``on_change`` callback fires (outside the gate's lock) whenever the
    effective integer limit changes.
    """

    def __init__(
        self,
        ceiling: int,
        *,
        floor: int = 1,
        decrease_factor: float = 0.5,
        cooldown_s: float = 10.0,
        latency_window: int = 20,
        latency_ratio: float = 2.0,
        on_change: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self._limit = float(ceiling)
        self._ceiling = ceiling
        self._floor = max(floor, 1)
        self._active = 0
        self._cond = threading.Condition(threading.Lock())
        self._decrease_factor = decrease_factor
        self._cooldown_s = cooldown_s
        self._last_decrease = 0.0
        self._latency_window = latency_window
        self._latency_ratio = latency_ratio
        self._on_change = on_change
        self._ratios: list[float] = []
        self.item_history: dict[str, float] = {}
        self._history_lock = threading.Lock()

    @property
    def effective_limit(self) -> int:
        return max(self._floor, min(int(self._limit), self._ceiling))

    def get_item_duration(self, item_id: str) -> float:
        """Return the last known duration for *item_id*, or 0.0."""
        with self._history_lock:
            return self.item_history.get(item_id, 0.0)

    def record_item_duration(self, item_id: str, duration_s: float) -> None:
        """Record *duration_s* for *item_id* (thread-safe)."""
        with self._history_lock:
            self.item_history[item_id] = duration_s

    def acquire(self, *_args: Any, **_kwargs: Any) -> bool:
        with self._cond:
            while self._active >= self.effective_limit:
                self._cond.wait()
            self._active += 1
        return True

    def release(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()

    def report_item(
        self,
        duration_s: float,
        *,
        throttled: bool = False,
        item_id: str = "",
    ) -> None:
        """Report an item completion.  Adjusts the limit via AIMD."""
        reason = ""
        with self._cond:
            old = self.effective_limit
            if throttled:
                self._do_decrease()
                reason = "throttle"
            else:
                if item_id:
                    with self._history_lock:
                        prev = self.item_history.get(item_id)
                    if prev is not None and prev > 0:
                        self._ratios.append(duration_s / prev)
                        if len(self._ratios) > self._latency_window:
                            self._ratios = self._ratios[-self._latency_window:]
                if self._latency_rising():
                    self._do_decrease()
                    reason = "latency_rise"
                else:
                    self._do_increase()
                    reason = "recovery"
            new = self.effective_limit
            self._cond.notify_all()
        if new != old and self._on_change:
            self._on_change(old, new, reason)

    def _do_increase(self) -> None:
        self._limit = min(
            self._limit + 1.0 / max(self._limit, 1.0),
            float(self._ceiling),
        )

    def _do_decrease(self) -> None:
        now = time.monotonic()
        if now - self._last_decrease < self._cooldown_s:
            return
        self._limit = max(self._limit * self._decrease_factor, float(self._floor))
        self._last_decrease = now

    def _latency_rising(self) -> bool:
        if len(self._ratios) < 10:
            return False
        return statistics.median(self._ratios[-self._latency_window:]) > self._latency_ratio
