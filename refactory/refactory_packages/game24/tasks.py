"""Game of 24: Dataset, Scorer and Task.

Puzzles are generated deterministically from all multisets of 4 numbers in
1..13.  The hard subset is chosen by selecting solvable puzzles with few
distinct solutions (≤ 4), seeded and shuffled for a fixed split.
"""
from __future__ import annotations

import ast
import operator
import random
import re
from fractions import Fraction
from typing import Any

from refactory_dsh.tasks import Dataset, Metric, ScorerOutput, Task, Verdict

from .solver import all_multisets, solve

# ── puzzle generation (run once at import) ─────────────────────────────

_SOLVED: list[tuple[tuple[int, ...], str, int]] | None = None


def _ensure_solved() -> list[tuple[tuple[int, ...], str, int]]:
    global _SOLVED
    if _SOLVED is not None:
        return _SOLVED
    result = []
    for combo in all_multisets():
        sol, n = solve(combo)
        if sol is not None:
            result.append((combo, sol, n))
    _SOLVED = result
    return result


MAX_SOLUTIONS = 4
TOTAL_ITEMS = 120
SEED = 2024


def _select_hard(
    max_solutions: int = MAX_SOLUTIONS,
    total: int = TOTAL_ITEMS,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    solved = _ensure_solved()
    hard = [(combo, sol, n) for combo, sol, n in solved if n <= max_solutions]
    rng = random.Random(seed)
    rng.shuffle(hard)
    selected = hard[:total]
    items = []
    for i, (combo, sol, n) in enumerate(selected):
        items.append({
            "id": f"g24_{i:03d}",
            "numbers": list(combo),
            "numbers_str": " ".join(str(x) for x in combo),
            "solution": sol,
            "num_solutions": n,
        })
    return items


# ── Dataset ────────────────────────────────────────────────────────────

class Game24Dataset(Dataset):
    inputs = ("numbers", "numbers_str")
    answer = "solution"
    split = {"val": 0.25, "test": 0.5, "seed": 42}

    def __init__(self) -> None:
        self._items = _select_hard()

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._items[index]

    def reference_output(self, item: dict[str, Any]) -> str | None:
        return item.get("solution")


# ── safe parser ────────────────────────────────────────────────────────

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_INFIX_X = re.compile(r"(?<=[\d)])(\s*)[x×](\s*)(?=[\d(])")


def _normalize(expr: str) -> str:
    s = _INFIX_X.sub(r"\1*\2", expr)
    return s.replace("÷", "/")


def _safe_eval(expr: str) -> tuple[Fraction | None, str]:
    """Parse and evaluate an arithmetic expression safely with ast.

    Returns ``(value, error)``.  On success error is empty; on failure
    value is None and error describes the problem.
    """
    normalized = _normalize(expr)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return None, "syntax error"

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                raise ValueError("non-integer literal")
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
                return -_walk(node.operand)
            raise ValueError("disallowed unary operator")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_OPS:
                raise ValueError(f"disallowed operator: {op_type.__name__}")
            left = _walk(node.left)
            right = _walk(node.right)
            if op_type is ast.Div and right == 0:
                raise ZeroDivisionError
            return _ALLOWED_OPS[op_type](left, right)
        raise ValueError(f"disallowed node: {type(node).__name__}")

    try:
        value = _walk(tree)
        return value, ""
    except ZeroDivisionError:
        return None, "division by zero"
    except ValueError as exc:
        return None, str(exc)


def _extract_numbers(expr: str) -> list[int]:
    """Extract the integer literals from a parsed expression."""
    normalized = _normalize(expr)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError:
        return []
    nums: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            nums.append(node.value)
    return nums


# ── extraction ─────────────────────────────────────────────────────────

_ANSWER_PREFIX = re.compile(
    r"^(?:the\s+answer\s+is|answer\s*:)\s*",
    re.IGNORECASE,
)
_EQ24_SUFFIX = re.compile(r"\s*=\s*24\.?\s*$")


def _clean_line(line: str) -> str:
    """Strip prose wrappers from a candidate expression line."""
    s = line.strip()
    s = s.strip("`").strip("'").strip('"').strip("$").strip()
    s = _ANSWER_PREFIX.sub("", s)
    s = _EQ24_SUFFIX.sub("", s)
    s = s.rstrip(".")
    s = s.strip()
    return s


_SKIP_ERRORS = {"syntax error", "disallowed", "non-integer literal"}


def _is_skip_error(error: str) -> bool:
    return any(tag in error for tag in _SKIP_ERRORS)


def _try_extract(text: str) -> tuple[str, Fraction | None, str]:
    """Find the last line that parses as a safe expression.

    Returns ``(cleaned_expr, value, error)``.  Scans lines bottom-up,
    skipping fences, blanks, and lines that aren't arithmetic.
    Evaluation errors (division by zero) are returned immediately.
    """
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped or stripped in ("```",):
            continue
        cleaned = _clean_line(stripped)
        if not cleaned:
            continue
        value, error = _safe_eval(cleaned)
        if not error:
            return cleaned, value, ""
        if not _is_skip_error(error):
            return cleaned, None, error
    return "", None, "no expression found"


# ── scorer ─────────────────────────────────────────────────────────────

def game24_scorer(item: dict[str, Any], output: ScorerOutput) -> Verdict:
    text = output.reply.strip()
    if not text:
        return Verdict(score=0.0, passed=False, prediction="empty")

    expr, value, error = _try_extract(text)
    if error:
        return Verdict(score=0.0, passed=False, prediction=error)

    used = sorted(_extract_numbers(expr))
    expected = sorted(item["numbers"])
    if used != expected:
        return Verdict(
            score=0.0,
            passed=False,
            prediction=f"numbers {used} != expected {expected}",
        )

    if value == 24:
        nums_str = ",".join(str(n) for n in item["numbers"])
        return Verdict(score=1.0, passed=True, prediction=f"uses {nums_str} → 24 ✓")
    return Verdict(
        score=0.0,
        passed=False,
        prediction=f"= {float(value):.6g}",
    )


# ── Task ───────────────────────────────────────────────────────────────

class Game24Task(Task):
    name = "game24"
    # As graded by `game24_scorer`: 1.0 when the last line of the reply that parses as an
    # arithmetic expression (`_try_extract`) uses exactly the item's four numbers and
    # equals 24; else 0.0.
    metrics = {"solved": Metric(
        "1 when the last arithmetic expression in the reply uses exactly the four given "
        "numbers and evaluates to 24, else 0 (an empty reply or one with no expression "
        "that evaluates is 0)", "maximize")}
    item_fields = ("numbers", "numbers_str")
    graded_files = ("answer.txt",)

    def __init__(self) -> None:
        super().__init__(Game24Dataset(), scorer=game24_scorer)
