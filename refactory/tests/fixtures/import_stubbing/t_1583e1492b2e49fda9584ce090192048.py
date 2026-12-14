import sys
import os
import types
from unittest.mock import patch
from decimal import Decimal

# Add repo root to sys.path so the invoicekit package is found
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# invoicekit.money contains "import missing_module" (a dependency that
# does not exist).  Temporarily satisfy it so the *real* module loads.
with patch.dict(sys.modules, {"missing_module": types.ModuleType("missing_module")}):
    from invoicekit.money import split_amount


def test_split_amount_preserves_total():
    """split_amount(100, 3) must yield shares that add up to exactly 100."""
    shares = split_amount(100, 3)
    # Convert each share to Decimal via its string representation
    total = sum(Decimal(str(s)) for s in shares)
    assert total == Decimal("100.00"), (
        f"Shares {shares} sum to {total}, expected 100.00"
    )
