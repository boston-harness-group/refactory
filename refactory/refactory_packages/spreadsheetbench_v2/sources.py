"""The grader's mismatches of one output by where they start: a wrong cell whose formula in
the output reads no other wrong cell is a source (so is a typed or blank one)."""

from __future__ import annotations

import re
from typing import Any

import openpyxl
from openpyxl.utils import column_index_from_string as column, get_column_letter as letter

#: `evaluation_port.compare`'s mismatch message: label, sheet, cell, the two values.
LINE = re.compile(r"(Regression|Modification) error at (.*)!([A-Z]{1,3})(\d+): (answer=.*)\Z", re.S)
#: A reference in a formula: a cell or range, whole columns, or whole rows, with its sheet.
REF = re.compile(r"(?<![\w.])(?:('(?:[^']|'')+'|[A-Za-z_][\w.]*)!)?(?:\$?([A-Z]{1,3})\$?(\d+)"
                 r"(?::\$?([A-Z]{1,3})\$?(\d+))?|\$?([A-Z]{1,3}):\$?([A-Z]{1,3})|\$?(\d+):\$?(\d+))"
                 r"(?![\w(])")
#: A column a reference does not pin; a string; a function that computes its references.
MOVES = re.compile(r"(?<![\w.$])([A-Z]{1,3})(?=\$?\d+(?![\w(]))")
STRING = re.compile(r'"[^"]*"')
COMPUTED = re.compile(r"\b(INDIRECT|OFFSET)\s*\(", re.I)
#: More wrong cells, or more steps following them (cells looked at: a count, never a clock,
#: so one output reads the same on a busy machine), and the mismatches are shown as before.
MOST, STEPS, FORMULA_CHARS, END = 5000, 10 ** 7, 120, 10 ** 7


def _reads(formula: str, sheet: str, wrong: dict[str, set[Any]], left: list[int]) -> set[Any]:
    """The wrong cells a formula's references cover; ``left`` loses a step per cell looked at."""
    found: set[Any] = set()
    for m in REF.finditer(STRING.sub('""', formula)):
        name = m[1].strip("'").replace("''", "'") if m[1] else sheet
        cols = sorted((column(m[2] or m[6]) if m[2] or m[6] else 1,
                       column(m[4] or m[7] or m[2]) if m[4] or m[7] or m[2] else END))
        rows = sorted((int(m[3] or m[8] or 1), int(m[5] or m[9] or m[3] or END)))
        one = cols[0] == cols[1] and rows[0] == rows[1]
        left[0] -= 1 if one else len(wrong.get(name, ()))
        found.update((name, c, r) for c, r in ({(cols[0], rows[0])} & wrong.get(name, set())
                                               if one else wrong.get(name, ()))
                     if cols[0] <= c <= cols[1] and rows[0] <= r <= rows[1])
    return found


def by_source(errors: list[str], workbook: Any, limit: int) -> list[str] | None:
    """The mismatch lines by source (at most ``limit``), then how many wrong cells follow.
    None, and they are shown as before, when nothing follows or it cannot be read."""
    try:
        return _by_source(errors, workbook, limit, [STEPS])
    except Exception:  # noqa: BLE001
        return None


def _by_source(errors: list[str], workbook: Any, limit: int, left: list[int]) -> list[str] | None:
    parsed = [LINE.match(text) for text in errors]
    if None in parsed or not 1 < len(parsed) <= MOST:
        return None
    said = {(m[2], column(m[3]), int(m[4])): (m[1], m[5]) for m in parsed}
    wrong: dict[str, set[tuple[int, int]]] = {}
    for sheet, col, row in said:
        wrong.setdefault(sheet, set()).add((col, row))
    book = openpyxl.load_workbook(workbook)
    formulas, readers, groups = {}, {}, {}
    for key in said:
        value = book[key[0]].cell(key[2], key[1]).value
        value = getattr(value, "text", value)
        formula = formulas[key] = value if isinstance(value, str) and value.startswith("=") else None
        if left[0] < 0 or (formula and COMPUTED.search(formula)):
            return None
        reads = _reads(formula, key[0], wrong, left) - {key} if formula else set()
        for read in reads:
            readers.setdefault(read, set()).add(key)
        if not reads:  # a source; with the cells of its row that hold the same formula
            pattern = formula and MOVES.sub(lambda m: f"[{column(m[1]) - key[1]}]", formula)
            groups.setdefault((key[0], key[2], pattern), []).append(key)
    lines, reached = [], set()
    for cells in groups.values():
        seen, todo = set(cells), list(cells)
        while todo and left[0] >= 0:
            left[0] -= 1
            new = readers.get(todo.pop(), set()) - seen
            seen |= new
            todo += new
        reached |= seen
        cells.sort()
        (sheet, col, row), last = cells[0], cells[-1][1]
        where = (f"{letter(col)}{row}:{letter(last)}{row}" if 1 < len(cells) == last - col + 1
                 else ", ".join(f"{letter(c)}{row}" for _s, c, _r in cells))
        (label, values), formula, more = said[cells[0]], formulas[cells[0]], len(seen) - len(cells)
        lines.append((-more, f"{label} error at {sheet}!{where} ("
                      + (f"`{formula[:FORMULA_CHARS]}`" if formula else "no formula") + f"): {values}"
                      + (f"; {more} further wrong cells depend on it" if more else "")))
    follow = len(said) - sum(len(cells) for cells in groups.values())
    if not follow or len(reached) != len(said) or left[0] < 0:
        return None
    return ([text for _n, text in sorted(lines, key=lambda line: line[0])[:limit]]
            + ([f"... {len(lines) - limit} more sources"] if len(lines) > limit else [])
            + [f"{follow} further wrong cells follow from these"])
