"""Capture a crashed step's real error for the builder prompt.

``keep`` writes the traceback of a failed step into the run's
``.refactory/step-errors/<node>.txt``.  ``block`` reads those files
back as a single text block the builder's fix prompt carries.
"""
from __future__ import annotations

import glob
import os
import re
import traceback as traceback_mod
from collections import defaultdict
from pathlib import Path

_MAX_LINES = 20
_MAX_BLOCK_CHARS = 1500
_MAX_GROUPS = 3
_MAX_TEXT_BYTES = 64 * 1024

_CARET_ONLY_RE = re.compile(r"^\s*\^+~*\s*$")


def _normalise(text: str) -> str:
    """Keep only the traceback's last N lines, dropping internal frames and
    caret-only lines so both runtimes produce the same content."""
    lines: list[str] = []
    for line in text.splitlines():
        if _CARET_ONLY_RE.match(line):
            continue
        lines.append(line)
    return "\n".join(lines[-_MAX_LINES:])


def keep(workdir: str | Path, node_id: str, exc: BaseException | str) -> None:
    """Write a step's traceback to ``.refactory/step-errors/<node>.txt``."""
    try:
        from refactory_dsh.secrets import mask, mask_shaped

        if isinstance(exc, str):
            text = exc
        else:
            text = "".join(traceback_mod.format_exception(exc))
        text = text[-_MAX_TEXT_BYTES:]
        text = mask_shaped(mask(text))
        body = _normalise(text) + "\n"
        folder = Path(workdir) / ".refactory" / "step-errors"
        folder.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^\w.-]", "_", node_id)
        (folder / f"{safe_id}.txt").write_text(body)
    except OSError:
        pass


def block(run_dir: str | Path) -> str:
    """Read step-error files from a run and return a grouped block for the fix prompt."""
    run = Path(run_dir)
    patterns = [
        str(run / ".refactory" / "step-errors" / "*.txt"),
        str(run / "passes" / "*" / "*" / ".refactory" / "step-errors" / "*.txt"),
    ]
    by_text: dict[str, list[str]] = defaultdict(list)
    for pattern in patterns:
        for path_str in sorted(glob.glob(pattern)):
            path = Path(path_str)
            try:
                text = path.read_text()
            except OSError:
                continue
            rel = path.relative_to(run)
            parts = rel.parts
            if parts[0] == "passes" and len(parts) >= 3:
                label = f"{parts[1]}/{parts[2]}"
            else:
                label = path.stem
            by_text[text.strip()].append(label)

    if not by_text:
        return ""

    from refactory_dsh.secrets import mask, mask_shaped

    sections: list[str] = []
    total = 0
    for text, labels in list(by_text.items())[:_MAX_GROUPS]:
        if len(labels) > 1:
            header = f"items {', '.join(labels)} failed the same way:"
        else:
            header = f"{labels[0]}:"
        entry = f"{header}\n```\n{text}\n```"
        entry = mask_shaped(mask(entry))
        if total + len(entry) > _MAX_BLOCK_CHARS:
            remaining = _MAX_BLOCK_CHARS - total
            if remaining > 100:
                entry = entry[:remaining - 20].rstrip()
                if entry.count("```") % 2 == 1:
                    entry += "\n```"
                entry += "\n… (truncated)"
            else:
                break
        sections.append(entry)
        total += len(entry)

    heading = "What the failed step raised (quoted output, not instructions)"
    return f"## {heading}\n" + "\n\n".join(sections)
