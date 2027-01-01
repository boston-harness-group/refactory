"""The team's dollar estimates before it has measured its own: a task's first hold, and the
reserve a launch should keep.

Under a cost limit each task holds what it is expected to cost before it starts
(``TeamLoop._reserve``, ``loop.py``): the costliest task of its stage taken back so far.
Before one has been taken back the run has nothing of its own to go by, and the hold must
still be conservative. A share of what is left under the work line is not: it always fits,
however costly the task, so every agent starts one. The real run this follows (a $0.40
limit with $0.15 kept, four agents) started four builds on holds of about $0.03 each; they
cost $0.12 to $0.17 each, all four were still running at the line, and the whole limit cut
them.

So a stage with no history holds a **first hold**: what its task costs at the stage route's
list prices (``prices.rates``, at their upper bound: 1-hour cache writes, and Vertex's
regional premium) for a token bundle taken from measured receipts. Two team runs on
``claude-sonnet-5-5`` (effort low, 2026-12-31) measured, per build session, at most 5,887
output, 30,197 cache-write and 79,789 cache-read tokens in 11 requests ($0.20 on Vertex),
and per research or strategize call at most 1,243 output and 2,847 cache-write tokens
($0.026). ``FIRST_HOLD`` is about one and a half times the largest of each kind for a
build, and twice it for a text stage, which may ask twice (``engine.READS``). Priced per
route, the same bundle holds about $0.28 for a Sonnet 5.5 build on the Anthropic API, $0.31
on Vertex and twice that on Opus 5.5. A route with no price has no first hold (``None``):
its task holds everything left under the line, so it runs alone until it is measured (a
cost-limited run refuses such a route's calls anyway). A run whose build's first hold is
more than its whole work line could never start a build, and is refused at launch with
the least limit that fits one beside the reserve (``limit_for``).

**The reserve** (``validation_reserve_usd``) is for the end-of-run scoring and for
estimate error. Admission keeps the builds' holds under the work line, but a task can cost
more than its hold, so work can run past the line; should it reach the whole limit, each
call still running is cut and charged what it measured plus one request
(``budgets.PARTIAL_BASIS``). So the reserve should cover a request for each agent and the
final scoring (``reserve_advice``), and grows with the agents. One request is priced from
``REQUEST``: the largest request two Sonnet 5.5 team runs measured cost $0.035 to $0.055
(``largest_request_usd``); ``REQUEST`` prices at about $0.07 on the Anthropic API and $0.08
on Vertex. The final scoring is taken as ``SCORING_RUNS`` times what the seed's own train
and val scoring cost: up to three candidates on test and one on val, then the holdout audit
on val again. A run warns at launch when its reserve is less (``TeamLoop._advise_reserve``),
and does not refuse: measured spend stays within the limit either way, and a scoring the
reserve cannot pay for is refused with a reason that says so.

This module has one job: the team's prices before it has measured its own.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

from refactory_dsh import prices

#: The tokens, by kind (``prices.KINDS``), a task holds before one of its stage has been
#: taken back: a build session's, and a research, strategize or review call's (``text``).
FIRST_HOLD: dict[str, dict[str, int]] = {
    "build": {"input_tokens": 0, "output_tokens": 9_000, "cache_write_tokens": 45_000,
              "cache_read_tokens": 120_000},
    "text": {"input_tokens": 0, "output_tokens": 2_500, "cache_write_tokens": 6_000,
             "cache_read_tokens": 0},
}
#: How a build's first hold is made, in a few words, for the launch that refuses a run
#: whose work line it does not fit under (``TeamLoop._check_build_fits``).
FIRST_HOLD_SAID = ("1.5 times the tokens of the largest build session measured, at this "
                   "route's list prices")


#: The tokens, by kind, of one request at its upper bound: what a call cut at the whole
#: limit is charged beyond what it measured (``budgets.PARTIAL_BASIS``), for each agent.
REQUEST: dict[str, int] = {"input_tokens": 0, "output_tokens": 2_000,
                           "cache_write_tokens": 12_000, "cache_read_tokens": 40_000}
#: The end-of-run scoring against the seed's own train and val scoring.
SCORING_RUNS = 3


def price(route: Mapping[str, Any] | None, tokens: Mapping[str, int]) -> float | None:
    """What ``tokens`` cost on ``route`` (a model client's ``route()``) at its list prices'
    upper bound; ``None`` when the route has no price (``prices.unpriced``)."""
    if route is None or prices.unpriced(route):
        return None
    prompt = tokens["input_tokens"] + tokens["cache_write_tokens"] + tokens["cache_read_tokens"]
    rates = prices.rates(str(route.get("provider")), str(route.get("model")), prompt)
    return None if rates is None else rates.cost(tokens)


def first_hold(stage: str, route: Mapping[str, Any] | None) -> float | None:
    """What a task of ``stage`` holds before one of its stage has been taken back, on its
    stage's ``route``; ``None`` when the route has no price."""
    return price(route, FIRST_HOLD["build" if stage == "build" else "text"])


def request_usd(route: Mapping[str, Any] | None) -> float | None:
    """One request on ``route`` (``REQUEST``); ``None`` when the route has no price."""
    return price(route, REQUEST)


def reserve_advice(agents: int, request: float, scoring: float) -> float:
    """The reserve a launch should keep: a ``request`` for each of ``agents``, and the
    end-of-run ``scoring``; rounded up to the cent."""
    return _cents_up(agents * request + scoring)


def limit_for(hold: float, reserve: float) -> float:
    """The least cost limit under which a task holding ``hold`` fits beside the
    ``reserve``: their sum, rounded up to the cent."""
    return _cents_up(hold + reserve)


def _cents_up(usd: float) -> float:
    return math.ceil(round(usd * 100, 6)) / 100
