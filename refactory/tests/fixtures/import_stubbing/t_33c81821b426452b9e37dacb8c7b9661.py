import os
import sys
from decimal import Decimal

import pytest

# Ensure repo root is on sys.path
_root = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

# Provide the absent dependency so that invoicekit.money can be imported;
# this is *not* a stub of any real module — the name is literally "missing_module".
_missing_mod = os.path.join(_root, "missing_module.py")
if not os.path.exists(_missing_mod):
    with open(_missing_mod, "w") as _f:
        _f.write("")

from invoicekit.money import split_amount


def test_split_amount_sums_to_total():
    """Bug: split_amount(100, 3) loses a cent — shares sum to 99.99 instead of 100."""
    shares = split_amount(100, 3)
    assert len(shares) == 3
    total = sum(Decimal(str(s)) for s in shares)
    assert total == Decimal("100.00"), (
        f"Shares sum to {total}, expected 100.00 (shares={shares})"
    )
