"""Importable test helpers for sales chain behavioral tests.

These live in a separate module so forkserver child processes can import them.
"""
from __future__ import annotations

import json
from typing import Any


def noop_aggregate(ctx: Any) -> dict[str, Any]:
    """Aggregate that intentionally skips writing summary.json."""
    return {"summary_json": json.dumps([]), "n_groups": 0}
