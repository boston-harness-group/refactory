"""Capture a crashed step's real error for the builder prompt.

``keep`` writes the traceback of a failed step into the run's
``.refactory/step-errors/<node>.txt``.  ``block`` reads those files
back as a single text block the builder's fix prompt carries.
"""
from __future__ import annotations

import glob
import json
import os
import re
import traceback as traceback_mod
from collections import defaultdict
from pathlib import Path

_MAX_LINES = 20
_MAX_LINE_LEN = 500
_MAX_BLOCK_CHARS = 1500
_MAX_GROUPS = 3
_MAX_TEXT_BYTES = 64 * 1024

_CARET_ONLY_RE = re.compile(r"^\s*\^+~*\s*$")
_CHAIN_RE = re.compile(
    r"^\s*(?:During handling of the above exception"
    r"|The above exception was the direct cause of the following exception)"
    r"[^\n]*\n\s*\n?",
    re.MULTILINE,
)
_INTERNAL_FRAME_RE = re.compile(r'^\s+File ".*refactory_dsh/')


def _normalise(text: str, workdir: str = "") -> str:
    """Keep only the last traceback's user-visible frames.

    Drops chained tracebacks (keeps only the last one), ``refactory_dsh``
    internal frames, caret-only lines, and makes paths relative to *workdir*.
    A single overlong line is capped with an explicit marker.
    """
    chunks = _CHAIN_RE.split(text)
    last_chunk = chunks[-1]
    lines: list[str] = []
    skip_next = False
    for line in last_chunk.splitlines():
        if _CARET_ONLY_RE.match(line):
            continue
        if _INTERNAL_FRAME_RE.match(line):
            skip_next = True
            continue
        if skip_next:
            skip_next = False
            continue
        if workdir:
            line = line.replace(workdir + os.sep, "." + os.sep)
            if line.endswith(workdir):
                line = line[: -len(workdir)] + "."
        if len(line) > _MAX_LINE_LEN:
            remaining = len(line) - _MAX_LINE_LEN
            line = line[:_MAX_LINE_LEN] + f"\n… ({remaining} more characters)"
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
        resolved = str(Path(workdir).resolve())
        raw = str(workdir)
        body = _normalise(text, resolved)
        if raw != resolved:
            body = body.replace(raw + os.sep, "." + os.sep)
        body += "\n"
        folder = Path(workdir) / ".refactory" / "step-errors"
        folder.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^\w.-]", "_", node_id)
        (folder / f"{safe_id}.txt").write_text(body)
    except OSError:
        pass


def clear(workdir: str | Path, node_id: str) -> None:
    """Remove a step's error file after a successful retry."""
    try:
        safe_id = re.sub(r"[^\w.-]", "_", node_id)
        path = Path(workdir) / ".refactory" / "step-errors" / f"{safe_id}.txt"
        path.unlink(missing_ok=True)
    except OSError:
        pass


def failures(run_dir: str | Path) -> list[dict[str, str]]:
    """Each step error a run's items left (``passes/<pass>/<item>/.refactory/step-errors``),
    as an item error names one: ``{"kind", "node", "item", "first"}``, from the last line
    of its traceback. For a run that ended before it gathered its items' records."""
    found = []
    for path in sorted(Path(run_dir).glob("passes/*/*/.refactory/step-errors/*.txt")):
        try:
            lines = [line for line in path.read_text().splitlines() if line.strip()]
            item = json.loads((path.parents[2] / ".item_record.json").read_text()).get("id")
        except (OSError, ValueError):
            continue
        if not lines:
            continue
        kind, _, said = lines[-1].partition(": ")
        found.append({"kind": kind.rsplit(".", 1)[-1], "node": path.stem,
                      "item": str(item or path.parents[2].name), "first": said[:500]})
    return found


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
                cut_lines = entry.split("\n")
                kept: list[str] = []
                used = 0
                for cl in cut_lines:
                    if used + len(cl) + 1 > remaining - 30:
                        break
                    kept.append(cl)
                    used += len(cl) + 1
                entry = "\n".join(kept).rstrip()
                if entry.count("```") % 2 == 1:
                    entry += "\n```"
                entry += "\n… (truncated)"
            else:
                break
        sections.append(entry)
        total += len(entry)

    heading = "What the failed step raised (quoted output, not instructions)"
    return f"## {heading}\n" + "\n\n".join(sections)
