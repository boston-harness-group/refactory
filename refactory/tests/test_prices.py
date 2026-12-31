"""The price table and what a worker receipt's tokens cost (``refactory_dsh.prices``)."""
from __future__ import annotations

import pytest

from refactory_dsh import prices

ROUTE = {"worker_backend": "dsh", "provider": "anthropic", "model": "claude-sonnet-5-5"}


def _usage(input_tokens=0, output_tokens=0, cache_write_tokens=0, cache_read_tokens=0, **extra):
    counts = {"input_tokens": input_tokens, "output_tokens": output_tokens,
              "cache_write_tokens": cache_write_tokens, "cache_read_tokens": cache_read_tokens}
    return {"status": "measured", "tokens": sum(counts.values()), "calls": 1, **counts, **extra}


def _receipt(usage, route=ROUTE, **extra):
    return {"worker_id": "worker-1", "actual_route": route, "usage": usage,
            "session_usage": usage, **extra}


def test_each_kind_of_token_has_its_own_price():
    # Sonnet 5.5: $2 input, $10 output, $4 cache write (1 hour), $0.10 cache read per million.
    receipt = _receipt(_usage(1_000_000, 100_000, 200_000, 3_000_000))
    assert prices.receipt_cost(receipt) == pytest.approx(2.00 + 1.00 + 0.80 + 0.30)


@pytest.mark.parametrize("model, expected", [
    ("claude-opus-5-5", (4.00, 20.00, 8.00, 0.20)),
    ("claude-opus-5-6", (4.00, 20.00, 8.00, 0.20)),
    ("claude-sonnet-5", (2.00, 10.00, 4.00, 0.20)),
    ("claude-opus-4-8", (5.00, 25.00, 10.00, 0.50)),
    ("claude-sonnet-4-6", (3.00, 15.00, 6.00, 0.30)),
    ("claude-fable-5-2", (8.00, 40.00, 16.00, 0.20)),
])
def test_the_table_holds_the_list_prices(model, expected):
    assert prices.rates("anthropic", model) == prices.Rates(*expected)


def test_a_cache_write_costs_the_1_hour_rate_and_a_read_its_listed_share():
    """Every write is charged the 1-hour rate, 2x the input price, since the receipt
    does not say a write's TTL (the 5-minute rate, 1.25x, would under-count 1-hour
    writes); a hit is 0.05x on the 5.5 and 5.6 Opus and Sonnet, 0.025x on Fable 5.1
    and 5.2, 0.1x elsewhere."""
    for model, rate in prices.ANTHROPIC.items():
        assert rate.cache_write == pytest.approx(rate.input * 2), model
        share = (0.025 if model in ("claude-fable-5-2", "claude-fable-5-1") else
                 0.05 if model in ("claude-opus-5-6", "claude-opus-5-5", "claude-sonnet-5-6",
                                   "claude-sonnet-5-5") else 0.1)
        assert rate.cache_read == pytest.approx(rate.input * share), model


def test_vertex_is_charged_the_regional_premium_because_the_receipt_names_no_location():
    route = {**ROUTE, "provider": "google-vertex"}
    usage = _usage(1_000_000, 100_000)
    first_party = prices.receipt_cost(_receipt(usage))
    assert prices.receipt_cost(_receipt(usage, route)) == pytest.approx(first_party * 1.10)


def test_a_vertex_model_google_was_not_checked_for_has_no_price():
    route = {**ROUTE, "provider": "google-vertex", "model": "claude-opus-4-8"}
    assert prices.rates("google-vertex", "claude-opus-4-8") is None
    assert prices.receipt_cost(_receipt(_usage(10, 10), route)) is None
    assert "google-vertex/claude-opus-4-8 has no price" in prices.unpriced(route)


def test_haiku_5_5_is_priced_short_only_when_every_request_must_have_been():
    route = {**ROUTE, "model": "claude-haiku-5-5"}
    short = _usage(60_000, 1_000, 20_000, 20_000)  # the whole receipt's prompt: 100,000
    assert prices.receipt_cost(_receipt(short, route)) == pytest.approx(
        (60_000 * 0.10 + 1_000 * 0.50 + 20_000 * 0.20 + 20_000 * 0.01) / 1e6)
    long = _usage(60_001, 1_000, 20_000, 20_000)
    assert prices.receipt_cost(_receipt(long, route)) == pytest.approx(
        (60_001 * 0.50 + 1_000 * 2.50 + 20_000 * 1.00 + 20_000 * 0.05) / 1e6)


@pytest.mark.parametrize("route, why", [
    (None, "keeps no worker receipts"),
    ({"worker_backend": "claude_code", "provider": "anthropic", "model": "claude-sonnet-5-5"},
     "claude_code worker backend bills through its own product"),
    ({"worker_backend": "dsh", "provider": "", "model": ""}, "names no provider and model"),
    ({"worker_backend": "dsh", "provider": "deepseek-official", "model": "deepseek-v4-pro"},
     "deepseek-official/deepseek-v4-pro has no price"),
    ({"worker_backend": "dsh", "provider": "anthropic", "model": "claude-sonnet-5-5-20990101"},
     "has no price"),
])
def test_an_unknown_price_is_named_not_zero(route, why):
    assert why in prices.unpriced(route)
    if route is not None:
        assert prices.receipt_cost(_receipt(_usage(10, 10), route)) is None


def test_a_priced_route_has_no_reason():
    assert prices.unpriced(ROUTE) == ""
    assert prices.unpriced({"provider": "google-vertex", "model": "claude-opus-5-5"}) == ""


def test_unmeasured_or_incomplete_usage_has_no_cost():
    assert prices.receipt_cost(_receipt({"status": "unavailable", "tokens": None})) is None
    incomplete = {"status": "unavailable", "tokens": None, "known_tokens": 20,
                  "incomplete_nested_usage": True, **_usage(10, 10)}
    incomplete["status"], incomplete["tokens"] = "unavailable", None
    assert prices.receipt_cost(_receipt(incomplete)) is None


def test_no_tokens_spent_costs_nothing_whatever_the_route():
    assert prices.receipt_cost(_receipt(_usage(), route=None)) == 0.0


def test_a_breakdown_that_does_not_add_up_is_not_priced():
    usage = _usage(10, 10)
    usage["tokens"] = 25  # five tokens of no known kind
    assert prices.receipt_cost(_receipt(usage)) is None
    missing = _usage(10, 10)
    del missing["cache_read_tokens"]
    assert prices.receipt_cost(_receipt(missing)) is None


def test_sessions_on_different_models_cannot_be_split():
    sessions = {"root": ROUTE, "child": {**ROUTE, "model": "claude-opus-5-5"}}
    assert prices.receipt_cost(_receipt(_usage(10, 10), sessions=sessions)) is None
    same = {"root": ROUTE, "child": dict(ROUTE)}
    assert prices.receipt_cost(_receipt(_usage(10, 10), sessions=same)) is not None


def test_a_retried_call_counts_every_session_once():
    """``usage`` holds the total across sessions with only this session's breakdown; the
    earlier sessions' own usage is in ``earlier_sessions``."""
    first, second = _usage(1_000_000, 0), _usage(0, 100_000)
    combined = {**second, "tokens": first["tokens"] + second["tokens"],
                "earlier_sessions_tokens": first["tokens"], "sessions": 2}
    receipt = _receipt(combined, earlier_sessions=[{"usage": first}], session_usage=second)
    assert prices.receipt_cost(receipt) == pytest.approx(2.00 + 1.00)
    # A new session that has reported nothing yet: the receipt's total is the earlier one's.
    starting = _receipt(first, earlier_sessions=[{"usage": first}], session_usage=None)
    assert prices.receipt_cost(starting) == pytest.approx(2.00)


def test_a_receipt_written_before_session_usage_existed_prices_its_usage():
    receipt = _receipt(_usage(1_000_000))
    del receipt["session_usage"]
    assert prices.receipt_cost(receipt) == pytest.approx(2.00)
