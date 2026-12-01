"""Exact solver for the Game of 24.

Enumerates all bracketings, operator choices and permutations over four
numbers, using ``fractions.Fraction`` for exact arithmetic.  Used at import
time to build the puzzle set deterministically — no data files required.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import combinations_with_replacement, permutations, product

_OPS = [
    lambda a, b: a + b,
    lambda a, b: a - b,
    lambda a, b: a * b,
    lambda a, b: a / b if b != 0 else None,
]
_OP_SYM = ["+", "-", "*", "/"]


def _fmt(nums: tuple[int, ...], ops: tuple[int, ...], structure: int) -> str:
    a, b, c, d = (str(n) for n in nums)
    o1, o2, o3 = (_OP_SYM[i] for i in ops)
    if structure == 0:
        return f"(({a} {o1} {b}) {o2} {c}) {o3} {d}"
    if structure == 1:
        return f"({a} {o1} ({b} {o2} {c})) {o3} {d}"
    if structure == 2:
        return f"({a} {o1} {b}) {o2} ({c} {o3} {d})"
    if structure == 3:
        return f"{a} {o1} (({b} {o2} {c}) {o3} {d})"
    return f"{a} {o1} ({b} {o2} ({c} {o3} {d}))"


def _eval(
    nums: tuple[Fraction, ...], ops: tuple[int, ...], structure: int,
) -> Fraction | None:
    a, b, c, d = nums
    op = [_OPS[i] for i in ops]
    try:
        if structure == 0:
            r = op[0](a, b)
            if r is None:
                return None
            r = op[1](r, c)
            if r is None:
                return None
            return op[2](r, d)
        if structure == 1:
            r = op[1](b, c)
            if r is None:
                return None
            r = op[0](a, r)
            if r is None:
                return None
            return op[2](r, d)
        if structure == 2:
            r1 = op[0](a, b)
            r2 = op[2](c, d)
            if r1 is None or r2 is None:
                return None
            return op[1](r1, r2)
        if structure == 3:
            r = op[1](b, c)
            if r is None:
                return None
            r = op[2](r, d)
            if r is None:
                return None
            return op[0](a, r)
        # structure == 4
        r = op[2](c, d)
        if r is None:
            return None
        r = op[1](b, r)
        if r is None:
            return None
        return op[0](a, r)
    except ZeroDivisionError:
        return None


def solve(combo: tuple[int, ...]) -> tuple[str | None, int]:
    """Return ``(canonical_solution, num_distinct_solutions)`` for a multiset."""
    solutions: set[str] = set()
    first: str | None = None
    fracs = tuple(Fraction(n) for n in combo)
    for perm in permutations(range(len(combo))):
        perm_fracs = tuple(fracs[i] for i in perm)
        perm_nums = tuple(combo[i] for i in perm)
        for ops in product(range(4), repeat=3):
            for s in range(5):
                val = _eval(perm_fracs, ops, s)
                if val is not None and val == 24:
                    expr = _fmt(perm_nums, ops, s)
                    solutions.add(expr)
                    if first is None:
                        first = expr
    return first, len(solutions)


def all_multisets() -> list[tuple[int, ...]]:
    """Every multiset of 4 numbers from 1..13 (1820 total)."""
    return list(combinations_with_replacement(range(1, 14), 4))
