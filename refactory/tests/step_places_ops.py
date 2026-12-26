"""Node callables of ``step_places_mode``."""
from __future__ import annotations

from typing import Any


def work(ctx: Any) -> dict[str, Any]:
    """Counts its visits, in a fact and a file."""
    n = int(ctx.facts.get("n", 0)) + 1
    ctx.write_text("loop.txt", f"v{n}")
    return {"n": n}


def late(ctx: Any) -> None:
    ctx.write_text("g.txt", f"g{ctx.facts.get('n')}")


def twice(ctx: Any) -> str:
    return "reloop" if int(ctx.facts.get("n", 0)) < 2 else "proceed"


def _odd(ctx: Any) -> bool:
    return bool(int(str(ctx.facts.get("question"))[1:]) % 2)


def left(ctx: Any) -> None:
    """Writes a file for every item, and one more for odd items only."""
    ctx.write_text("left.txt", f"left:{ctx.facts.get('question')}")
    if _odd(ctx):
        ctx.write_text("odd.txt", "odd")


def right(ctx: Any) -> dict[str, Any]:
    return {"r": f"right:{ctx.facts.get('question')}"}


def route(ctx: Any) -> str:
    return "odd" if _odd(ctx) else "even"


def mid(ctx: Any) -> None:
    """Writes a file of its own from the answer it reads."""
    ctx.write_text("mid.txt", f"mid of {ctx.read_text('answer.txt')}")
