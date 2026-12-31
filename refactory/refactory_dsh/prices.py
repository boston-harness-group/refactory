"""What a model call costs: list prices per provider route and model, and the dollars
a worker receipt's measured tokens come to.

The receipt (``workers.begin``, filled by ``worker_observer.mjs``) counts four kinds of
token: ``input_tokens`` (the uncached prompt), ``output_tokens`` (thinking included),
``cache_write_tokens`` and ``cache_read_tokens``. Each kind has its own price.

Where the numbers come from, checked 2026-12-30 (``CHECKED``):

- ``anthropic``: Anthropic's list prices, https://platform.claude.com/docs/en/about-claude/pricing
  (base input, 1-hour cache write, cache hit, output). Global routing, standard speed:
  refactory sends no ``inference_geo`` and no ``speed``. Every cache write is priced at
  the 1-hour rate (2x input), not the 5-minute one (1.25x): the receipt counts cache
  writes without their TTL (DSH passes pi-ai's total on, not its 1-hour share), and
  which TTL a call used is not refactory's alone to say (the worker patch defaults
  pi-ai's ``cacheRetention`` to ``short``, ``workers.provider_rows``, but a provider or
  profile set to ``long``, or ``PI_CACHE_RETENTION=long``, writes 1-hour entries). So a
  cap never under-counts a write, and a run on 5-minute writes is over-counted by the
  difference.
- ``google-vertex``: Google sets these. Google's page
  (https://cloud.google.com/vertex-ai/generative-ai/pricing) lists Claude Opus 5.5 at
  $4/$20 and Sonnet 5.5 at $2/$10 per million input/output tokens, Anthropic's list
  prices; the cache rates are Anthropic's multipliers, which that page does not list.
  Multi-region and regional endpoints cost 10% more than the global one (Anthropic's
  pricing page, "Cloud platform pricing"). The receipt does not say which location
  answered (``GOOGLE_CLOUD_LOCATION`` is machine config), so every Vertex call is
  charged the 10% premium: a cap never under-counts, and a run on the global endpoint
  is over-counted by 1/11. Only the two models checked there are priced.

Anything else (another provider, a model not listed, the codex or claude_code worker
backends, which bill through their own products) has no price. An unpriced call's cost
is unknown, never $0: a cost-capped run refuses it (``budgets.RunBudget``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

#: When the prices below were last checked against their sources.
CHECKED = "2026-12-30"

#: The token kinds a receipt's usage counts, as ``worker_observer.mjs`` names them.
KINDS = ("input_tokens", "output_tokens", "cache_write_tokens", "cache_read_tokens")


@dataclass(frozen=True)
class Rates:
    """US dollars per million tokens of each kind; ``cache_write`` is the 1-hour rate."""

    input: float
    output: float
    cache_write: float
    cache_read: float

    def cost(self, tokens: Mapping[str, int]) -> float:
        return (tokens["input_tokens"] * self.input + tokens["output_tokens"] * self.output
                + tokens["cache_write_tokens"] * self.cache_write
                + tokens["cache_read_tokens"] * self.cache_read) / 1_000_000

    def scaled(self, factor: float) -> Rates:
        return Rates(self.input * factor, self.output * factor, self.cache_write * factor,
                     self.cache_read * factor)


_OPUS_5 = Rates(5.00, 25.00, 10.00, 0.50)

#: Anthropic's first-party list prices, cache writes at the 1-hour rate.
ANTHROPIC: dict[str, Rates] = {
    "claude-fable-5-2": Rates(8.00, 40.00, 16.00, 0.20),
    "claude-fable-5-1": Rates(10.00, 50.00, 20.00, 0.25),
    "claude-fable-5": Rates(10.00, 50.00, 20.00, 1.00),
    "claude-opus-5-6": Rates(4.00, 20.00, 8.00, 0.20),
    "claude-opus-5-5": Rates(4.00, 20.00, 8.00, 0.20),
    "claude-opus-5": _OPUS_5,
    "claude-opus-4-8": _OPUS_5,
    "claude-opus-4-7": _OPUS_5,
    "claude-opus-4-6": _OPUS_5,
    "claude-sonnet-5-6": Rates(2.00, 10.00, 4.00, 0.10),
    "claude-sonnet-5-5": Rates(2.00, 10.00, 4.00, 0.10),
    "claude-sonnet-5": Rates(2.00, 10.00, 4.00, 0.20),
    "claude-sonnet-4-6": Rates(3.00, 15.00, 6.00, 0.30),
    "claude-haiku-4-5": Rates(1.00, 5.00, 2.00, 0.10),
}

#: Claude Haiku 5.5 is priced per request by prompt length (input, cache writes and cache
#: reads): up to ``HAIKU_LONG_PROMPT`` tokens at the first rates, over it at the second.
#: A receipt sums its requests, so it is priced short only when its whole prompt fits
#: under the line, which bounds every request in it; otherwise long, an upper bound.
HAIKU_5_5 = (Rates(0.10, 0.50, 0.20, 0.01), Rates(0.50, 2.50, 1.00, 0.05))
HAIKU_LONG_PROMPT = 100_000

#: The multi-region and regional premium a Vertex call is charged (see above).
VERTEX_PREMIUM = 1.10
#: The Claude models Google's pricing page was checked for.
VERTEX: dict[str, Rates] = {model: ANTHROPIC[model].scaled(VERTEX_PREMIUM)
                            for model in ("claude-opus-5-5", "claude-sonnet-5-5")}


def rates(provider: str, model: str, prompt_tokens: int = 0) -> Rates | None:
    """The rates a DSH call on ``provider``/``model`` is billed at, or ``None`` when
    unknown. ``prompt_tokens`` (the largest prompt a request could have had) only
    matters for a model priced by prompt length."""
    if provider == "anthropic":
        if model == "claude-haiku-5-5":
            return HAIKU_5_5[prompt_tokens > HAIKU_LONG_PROMPT]
        return ANTHROPIC.get(model)
    if provider == "google-vertex":
        return VERTEX.get(model)
    return None


def unpriced(route: Mapping[str, Any] | None) -> str:
    """Why a call on ``route`` cannot be priced; empty when it can. ``None`` is a model
    client that keeps no worker receipt, so nothing it spends can be priced."""
    if route is None:
        return "the model client keeps no worker receipts, so its calls cannot be priced"
    backend = route.get("worker_backend") or "dsh"
    if backend != "dsh":
        return (f"the {backend} worker backend bills through its own product, so its calls "
                "cannot be priced")
    provider, model = route.get("provider") or "", route.get("model") or ""
    if not provider or not model:
        return "the route names no provider and model, so its price is unknown"
    if rates(provider, model) is None:
        return f"{provider}/{model} has no price (refactory_dsh/prices.py, checked {CHECKED})"
    return ""


def _breakdown(usage: Mapping[str, Any] | None) -> dict[str, int] | None:
    """One session's tokens by kind; ``None`` when a kind is missing or not a count."""
    if not usage:
        return dict.fromkeys(KINDS, 0)  # a session that reported nothing spent nothing
    counts = {kind: usage.get(kind) for kind in KINDS}
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts.values()):
        return None
    return counts  # type: ignore[return-value]


def receipt_cost(receipt: Mapping[str, Any]) -> float | None:
    """The dollars a worker receipt's measured tokens come to, or ``None`` when they
    cannot be priced: usage not measured or incomplete, a route with no price, sessions
    on different models (the receipt sums their tokens, so they cannot be split), or a
    breakdown that does not add up to the receipt's token total.

    A client retry runs a new session under the same receipt: the earlier sessions'
    usage is in ``earlier_sessions``, this one's in ``session_usage`` (``usage`` holds the
    total across sessions, with only this session's breakdown)."""
    usage = receipt.get("usage") or {}
    total = usage.get("tokens")
    if usage.get("status") != "measured" or usage.get("incomplete_nested_usage") \
            or isinstance(total, bool) or not isinstance(total, int):
        return None
    if total == 0:
        return 0.0
    route = receipt.get("actual_route")
    if not route or unpriced(route):
        return None
    key = (route.get("provider"), route.get("model"))
    sessions = receipt.get("sessions") or {}
    if any((s.get("provider"), s.get("model")) != key for s in sessions.values() if isinstance(s, dict)):
        return None
    parts = [session.get("usage") for session in receipt.get("earlier_sessions") or ()
             if isinstance(session, dict)]
    parts.append(receipt["session_usage"] if "session_usage" in receipt else usage)
    counts = dict.fromkeys(KINDS, 0)
    for part in parts:
        breakdown = _breakdown(part)
        if breakdown is None:
            return None
        for kind in KINDS:
            counts[kind] += breakdown[kind]
    if sum(counts.values()) != total:
        return None
    prompt = counts["input_tokens"] + counts["cache_write_tokens"] + counts["cache_read_tokens"]
    price = rates(str(key[0]), str(key[1]), prompt)
    return price.cost(counts) if price is not None else None
