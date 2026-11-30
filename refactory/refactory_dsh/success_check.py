"""What a package produces, and when it has succeeded: its success check (C57, C55).

The one source of truth is the approved design's ``## Success check`` section: the
person approves the design and corrects it at the gate, and `apply_corrections`
rewrites ``design.md``, so the section read after the corrections is what they agreed
to. Before a design exists, or when it has no such section, the plan's ``output``
(``strategy.json``: ``kind`` and ``success``) stands in.

This is a thin stand-in for builder T's `create/success-check` (C55), which owns the
section's parser; it keeps that module's name and entry point, `read`, and its
fallback, so C57's callers need not change when C55 lands. Here the section's kind is
the first of `verification.OUTPUT_KINDS` it names, and the condition is the rest of its
text, a ``Kind:`` line left out.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

#: The design's section that holds the success check.
SECTION = "## Success check"


def _section(text: str) -> str | None:
    """The body of the design's `SECTION`, or None when it has none."""
    found = re.search(rf"^{re.escape(SECTION)}[ \t]*$(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    return found.group(1).strip() if found else None


def read(run: Path | str) -> dict[str, Any] | None:
    """The run's success check: ``{"kind", "condition", "source"}``, or None.

    ``kind`` is one of `verification.OUTPUT_KINDS` (empty when neither the design nor the
    plan names one); ``source`` is ``design.md`` or ``strategy.json``. The design's
    section wins, read as it stands after the person's corrections; a kind it does not
    name is taken from the plan.
    """
    from refactory_dsh.verification import OUTPUT_KINDS

    run = Path(run)
    planned: dict[str, str] = {}
    try:
        strategy = json.loads((run / "strategy.json").read_text())
    except (OSError, ValueError):
        strategy = {}
    output = strategy.get("output") if isinstance(strategy, dict) else None
    if isinstance(output, dict):
        planned = {"kind": str(output.get("kind") or "").strip(),
                   "condition": str(output.get("success") or "").strip()}
        if planned["kind"] not in OUTPUT_KINDS:
            planned["kind"] = ""
    try:
        section = _section((run / "design.md").read_text())
    except OSError:
        section = None
    if section:
        named = re.search(r"\b(" + "|".join(OUTPUT_KINDS) + r")\b", section)
        condition = "\n".join(line for line in section.splitlines()
                              if not re.match(r"\s*[-*]?\s*(output\s+)?kind\s*:", line, re.IGNORECASE)).strip()
        return {"kind": named.group(1) if named else planned.get("kind", ""),
                "condition": condition or planned.get("condition", ""), "source": "design.md"}
    if planned and (planned["kind"] or planned["condition"]):
        return {**planned, "source": "strategy.json"}
    return None
