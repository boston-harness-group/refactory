"""The grader's mismatches of one output by where they start: a wrong cell whose formula in
the output reads no other wrong cell is a source (so is a typed or blank one)."""

import re
from typing import Any

import openpyxl
from openpyxl.utils import column_index_from_string as column, get_column_letter as letter

#: `evaluation_port.compare`'s mismatch message: label, sheet, cell, the two values.
LINE = re.compile(r"(Regression|Modification) error at (.*)!([A-Z]{1,3})(\d+): (answer=.*)\Z", re.S)
#: A reference in a formula: a cell or range, whole columns, or whole rows, with its sheet.
REF = re.compile(r"(?<![\w.])(?:('(?:[^']|'')+'|[A-Z_][\w.]*)!)?(?:\$?([A-Z]{1,3})\$?(\d+)"
                 r"(?::\$?([A-Z]{1,3})\$?(\d+))?|\$?([A-Z]{1,3}):\$?([A-Z]{1,3})|\$?(\d+):\$?(\d+))"
                 r"(?![\w(])")
#: A column a reference does not pin; a string; beside a formula's references, what cannot
#: be followed: a function that computes them, a name, a table.
MOVES = re.compile(r"(?<![\w.$])([A-Z]{1,3})(?=\$?\d+(?![\w(]))")
STRING = re.compile(r'"[^"]*"')
UNFOLLOWED = re.compile(r"(?<![\w.#/])(?:(?:INDIRECT|OFFSET)\s*\(|(?!(?:TRUE|FALSE)\b)[A-Z_][\w.]*(?![\w.(]))")
#: More wrong cells, or more steps following them (a count, never a clock: one output reads
#: the same on a busy machine; a few seconds at most), and the mismatches are shown as before.
MOST, STEPS, FORMULA_CHARS, END = 5000, 3_000_000, 120, 10 ** 7


def _reads(formula: str, sheet: str, wrong: dict[str, set[Any]], left: list[int]) -> set[Any] | None:
    """The wrong cells a formula reads, or None when it holds what cannot be followed."""
    found: set[Any] = set()
    text = STRING.sub('""', formula).upper()
    if UNFOLLOWED.search(REF.sub("", text)):
        return None
    for m in REF.finditer(text):
        name = m[1].strip("'").replace("''", "'") if m[1] else sheet
        cells = wrong.get(name, set())
        cols = sorted((column(m[2] or m[6]) if m[2] or m[6] else 1,
                       column(m[4] or m[7] or m[2]) if m[4] or m[7] or m[2] else END))
        rows = sorted((int(m[3] or m[8] or 1), int(m[5] or m[9] or m[3] or END)))
        area = (cols[1] - cols[0] + 1) * (rows[1] - rows[0] + 1)
        near = ({(c, r) for c in range(cols[0], cols[1] + 1) for r in range(rows[0], rows[1] + 1)}
                & cells if area < len(cells) else
                {(c, r) for c, r in cells if cols[0] <= c <= cols[1] and rows[0] <= r <= rows[1]})
        left[0] -= min(area, len(cells)) + len(near) + 1
        found.update((name, c, r) for c, r in near)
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
    said = {(m[2].upper(), column(m[3]), int(m[4])): (m[1], m[5], m[2]) for m in parsed}
    wrong: dict[str, set[Any]] = {}
    for sheet, col, row in said:
        wrong.setdefault(sheet, set()).add((col, row))
    book = openpyxl.load_workbook(workbook)
    formulas, readers, groups, lines, reached = {}, {}, {}, [], set()
    for key in said:
        value = getattr(v := book[said[key][2]].cell(key[2], key[1]).value, "text", v)
        formula = formulas[key] = value if isinstance(value, str) and value.startswith("=") else None
        reads = _reads(formula, key[0], wrong, left) if formula else set()
        if reads is None or left[0] < 0:
            return None
        for read in reads - {key}:
            readers.setdefault(read, set()).add(key)
        if not reads - {key}:  # a source; with the cells of its row that hold the same formula
            pattern = formula and MOVES.sub(lambda m: f"[{column(m[1]) - key[1]}]", formula.upper())
            groups.setdefault((key[0], key[2], pattern or key[1], said[key][0]), []).append(key)
    for cells in groups.values():
        seen, todo = set(cells), list(cells)
        while todo and left[0] >= 0:
            new = readers.get(todo.pop(), set())
            left[0] -= 1 + len(new)
            todo += new - seen
            seen |= new
        reached |= seen
        (_sheet, col, row), last = min(cells), max(cells)[1]
        where = (f"{letter(col)}{row}:{letter(last)}{row}" if 1 < len(cells) == last - col + 1
                 else ", ".join(f"{letter(c)}{row}" for _s, c, _r in sorted(cells)))
        (label, values, sheet), formula, more = said[min(cells)], formulas[min(cells)], len(seen) - len(cells)
        lines.append((-more, f"{label} error at {sheet}!{where} ("
                      + (f"`{formula[:FORMULA_CHARS]}`" if formula else "no formula") + f"): {values}"
                      + (f"; {more} further wrong cells depend on it" if more else "")))
    follow = len(said) - sum(len(cells) for cells in groups.values())
    if not follow or len(reached) != len(said) or left[0] < 0:
        return None
    return [*(text for _n, text in sorted(lines, key=lambda line: line[0])[:limit]),
            *([f"... {len(lines) - limit} more sources"] if len(lines) > limit else []),
            f"{follow} further wrong cells follow from these"]
