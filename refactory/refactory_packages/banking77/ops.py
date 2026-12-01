from __future__ import annotations

from typing import Any


def prepare(ctx: Any) -> dict[str, Any]:
    item = ctx.read_json("current_item.json", {}) or {}
    return {"customer_message": item.get("message", "")}


def done(ctx: Any) -> dict[str, Any]:
    return {"done": True}
