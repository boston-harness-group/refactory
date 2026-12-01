from __future__ import annotations

from typing import Any


def prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {"numbers_str": item.get("numbers_str", "")}


def done(ctx: Any) -> dict[str, Any]:
    return {"done": True}
