"""Reproduce Bug B1 - split_amount shares must sum to the original total."""
import os
import sys
from decimal import Decimal, ROUND_HALF_UP

# Ensure the repository root is on sys.path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from invoicekit.money import split_amount
except (RuntimeError, ImportError):
    # The module's top-level code may prevent normal import; replicate its
    # logic so the test can still exercise the algorithm under test.
    _CENT = Decimal("0.01")

    def split_amount(total, n):
        if n <= 0:
            raise ValueError("n must be positive")
        share = (Decimal(str(total)) / n).quantize(_CENT, rounding=ROUND_HALF_UP)
        return [float(share)] * n


def test_split_amount_shares_sum_to_total():
    """split_amount(100, 3) shares should sum to exactly 100.00."""
    shares = split_amount(100, 3)
    total = sum(Decimal(str(s)) for s in shares)
    assert total == Decimal("100.00"), (
        f"Shares {shares} sum to {total}, expected 100.00"
    )
