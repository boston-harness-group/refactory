"""Node callables for ``test_strict_wiring``'s proposals, in a module of their own so the
spine's own processes can load them."""
from __future__ import annotations

from typing import Any


def silent(ctx: Any) -> dict[str, Any]:
    """An op that declares a fact and sets none."""
    return {}


def spoken(ctx: Any) -> dict[str, Any]:
    """The same op, setting the fact it declares."""
    return {"hint": "a hint"}
