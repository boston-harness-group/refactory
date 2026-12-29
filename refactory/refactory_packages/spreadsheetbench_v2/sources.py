"""The grader's mismatches of one output by source: the wrong cells that read no other wrong cell."""

import re

import openpyxl
from openpyxl.formula import Tokenizer
from openpyxl.utils import column_index_from_string as column, get_column_letter as letter

#: `evaluation_port.compare`'s mismatch message: label, sheet, cell, the two values.
LINE = re.compile(r"(Regression|Modification) error at (.*)!([A-Z]{1,3})(\d+): (answer=.*)\Z", re.S)
#: The references followed (a cell, a range, whole columns or rows) and the other parts known.
RANGE = re.compile(r"(?:('(?:[^']|'')+'|[A-Z_][A-Z0-9_.]*)!)?(?:\$?([A-Z]{1,3})\$?(\d+)"
                   r"(?::\$?([A-Z]{1,3})\$?(\d+))?|\$?([A-Z]{1,3}):\$?([A-Z]{1,3})|\$?(\d+):\$?(\d+))")
PARTS = {"OPERAND", "FUNC", "PAREN", "ARRAY", "SEP", "WHITE-SPACE", "OPERATOR-PREFIX", "OPERATOR-POSTFIX"}
#: A plain function name (or none: a bracket), but none that computes a reference or names one unread.
FUNC = re.compile(r"(?!(?:.*\.)?(?:INDIRECT|OFFSET|ROWS?|COLUMNS?|ISFORMULA|FORMULATEXT|CELL|SHEETS?"
                  r"|AREAS|ISREF)\()[A-Z0-9_.]*\(")
INFIX = {"+", "-", "*", "/", "^", "&", "=", "<>", "<", ">", "<=", ">="}
MOVES = re.compile(r"(?<![\w.$])([A-Z]{1,3})(?=\$?\d+(?![\w(]))")  # a column a reference does not pin
MEET = re.compile(r"[vc] +[vo]")  # a blank between two values intersects them
#: More wrong cells or steps (a count, no clock: a busy machine reads an output the same): no.
MOST, STEPS, FORMULA_CHARS, END = 5000, 3_000_000, 120, 10 ** 7


def _reads(formula: str, sheet: str, wrong: dict, left: list) -> set | None:
    """The wrong cells a formula reads (None: a part is not understood); its work comes off ``left``."""
    found, shape = set(), ""
    left[0] -= len(formula)
    for token in Tokenizer(formula).items if left[0] >= 0 else ():
        text, kind = token.value.upper(), token.subtype
        m = RANGE.fullmatch(text) if kind == "RANGE" else None
        if not (m or (text in INFIX if token.type == "OPERATOR-INFIX" else FUNC.fullmatch(text)
                      if text.endswith("(") else kind != "RANGE" and token.type in PARTS)):
            return None
        shape += " " if text.isspace() else "v" if token.type == "OPERAND" else kind[:1].lower() or "x"
        if m:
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
    return None if MEET.search(shape) else found


def by_source(errors: list[str], workbook: object, limit: int) -> list[str] | None:
    """The mismatch lines by source, at most ``limit``; None (shown as before) when unsure."""
    left = [STEPS]
    try:
        parsed = [LINE.match(text) for text in errors]
        if None in parsed or not 1 < len(parsed) <= MOST:
            return None
        said = {(m[2].upper(), column(m[3]), int(m[4])): (m[1], m[5], m[2]) for m in parsed}
        wrong = {name: {key[1:] for key in said if key[0] == name} for name in {key[0] for key in said}}
        book = openpyxl.load_workbook(workbook)
        sheets = {key[0]: book[value[2]] for key, value in said.items()}
        if any(hasattr(c.value, "ref") for s in sheets.values() for c in s._cells.values()):
            return None  # an array or data-table formula on the sheet may cover a wrong cell
        held, readers, groups, lines, reached = {}, {}, {}, [], set()
        for key in said:
            cell = sheets[key[0]].cell(key[2], key[1])
            formula = held[key] = cell.value if cell.data_type == "f" else None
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
            (label, vals, sheet), formula, more = said[min(cells)], held[min(cells)], len(seen) - len(cells)
            lines.append((-more, f"{label} error at {sheet}!{where} ("
                          + (f"`{formula[:FORMULA_CHARS]}`" if formula else "no formula") + f"): {vals}"
                          + (f"; {more} further wrong cells depend on it" if more else "")))
        follow = len(said) - sum(len(cells) for cells in groups.values())
        if not follow or len(reached) != len(said) or left[0] < 0:
            return None
        return [*(text for _n, text in sorted(lines, key=lambda line: line[0])[:limit]),
                *([f"... {len(lines) - limit} more sources"] if len(lines) > limit else []),
                f"{follow} further wrong cells follow from these"]
    except Exception:  # noqa: BLE001
        return None
