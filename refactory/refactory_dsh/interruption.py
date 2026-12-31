"""A step the person's pause stopped mid-work, and what it is told when it starts again.

"Pause" stops the steps that are running and keeps everything (`reply`): the spine
aborts their commands at once (its ``pause-now`` control) and the walker is stopped
between its own checks (`console.stop`). Either way each stopped step is recorded here
(`mark`), is not counted as failed, and is run again when the run carries on. Its work is
kept: a step in a workspace keeps the clone it was editing (`clones.prepare` keeps an
attempt's clone until something is materialised), and a step's files in the run stay
where it wrote them.

When it starts again it is told so, with what it had already changed (`notice`): the
workspace's changes against its starting point, or the files it had written, so it
carries on from them rather than doing the work again or undoing it. The notice is
given once; the record goes when it is read (`take`).
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from refactory_dsh import clone_git

#: Where a run records the steps a pause stopped, one file per step.
DIR = Path(".refactory") / "interrupted"

#: The marker a walked run's pause leaves before it is stopped, so its walker knows the
#: interrupt was the person's pause and not a crash (`reply._pause`).
PAUSE_REQUESTED = Path(".refactory") / "pause-requested.json"

#: The most lines of changes the notice lists.
MAX_LINES = 40


def _path(workdir: Path, node: str) -> Path:
    from refactory_dsh.workspace import _slug

    return Path(workdir) / DIR / f"{_slug(node)}.json"


def mark(workdir: Path, node: str, *, by: str = "pause") -> Path:
    """Record that ``node`` was stopped mid-work by the person's pause."""
    path = _path(workdir, node)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"node": node, "by": by,
                                "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}))
    return path


def marked(workdir: Path) -> set[str]:
    """The steps recorded as stopped by a pause, not yet run again."""
    found: set[str] = set()
    directory = Path(workdir) / DIR
    if not directory.is_dir():
        return found
    for path in directory.glob("*.json"):
        try:
            found.add(str(json.loads(path.read_text())["node"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def take(workdir: Path, node: str) -> dict[str, Any] | None:
    """The record that ``node`` was stopped by a pause, removed as it is read."""
    path = _path(workdir, node)
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    path.unlink(missing_ok=True)
    return record if isinstance(record, dict) else None


def _git(place: clone_git.Held, *args: str) -> str:
    done = place.run(*args, timeout=60, text=True)
    return done.stdout if done.returncode == 0 else ""


def workspace_changes(workdir: Path, node: str) -> list[str]:
    """What ``node``'s workspace holds that its starting point does not: each changed,
    added or deleted file with its line counts, or the files of a scratch folder."""
    from refactory_dsh.workspace import ROOT, _slug

    root = Path(workdir) / ROOT / _slug(node)
    repo = root / "repo"
    if (repo / ".git").exists():
        lines: list[str] = []
        base = ""
        try:
            base = str(json.loads((root / "state.json").read_text()).get("base") or "")
        except (OSError, ValueError):
            pass
        # The agent's session could write the clone, its git directory too: git runs as on
        # every clone after a session (`clone_git`), and a clone it refuses lists nothing.
        try:
            with clone_git.held(repo) as place:
                stat = _git(place, "diff", "--numstat", base or "HEAD")
                untracked = _git(place, "ls-files", "--others", "--exclude-standard")
        except (ValueError, subprocess.SubprocessError):
            stat = untracked = ""
        for row in stat.splitlines():
            parts = row.split("\t")
            if len(parts) == 3:
                added, removed, name = parts
                lines.append(f"{name} (+{added} -{removed})")
        for row in untracked.splitlines():
            if row.strip() and not row.startswith(".refactory"):
                lines.append(f"{row.strip()} (new)")
        return lines
    if root.is_dir():
        return sorted(str(path.relative_to(root)) for path in root.rglob("*")
                      if path.is_file() and path.name not in ("lock", "dispatch.json", "collected.json",
                                                              "state.json", "environment.json"))
    return []


def written(workdir: Path, writes: Iterable[str]) -> list[str]:
    """The declared outputs of a step that exist in the run, as it left them."""
    found: list[str] = []
    for name in writes:
        path = Path(workdir) / name
        if path.is_file():
            found.append(f"{name} ({path.stat().st_size} bytes)")
        elif path.is_dir() and any(path.iterdir()):
            found.append(f"{name} (a folder)")
    return found


def notice(workdir: Path, node: str, *, writes: Iterable[str] = ()) -> str:
    """What a step the pause stopped is told when it starts again, or "" when it was not
    stopped. Read once: the record goes as the notice is made (`take`)."""
    record = take(workdir, node)
    if record is None:
        return ""
    changed = workspace_changes(workdir, node) or written(workdir, writes)
    if changed:
        shown = changed[:MAX_LINES]
        more = len(changed) - len(shown)
        done = "\n".join(f"- {line}" for line in shown) + (f"\n- ... and {more} more" if more else "")
        kept = f"What you had already changed is kept, where you left it:\n{done}\n\n"
    else:
        kept = "It had not changed anything yet that is kept.\n\n"
    return ("## You were interrupted\n\n"
            "The person paused the run while you were working on this step, and has now let it "
            "carry on. You are starting this step again. " + kept +
            "Carry on from there: look at what is already done before you change anything, finish "
            "what is not done, and do not redo or undo work that is already right.\n")


def with_notice(prompt: str, workdir: Path, node: str, *, writes: Iterable[str] = ()) -> str:
    """``prompt`` with the interruption notice before it, when ``node`` was stopped by a
    pause; unchanged otherwise."""
    said = notice(workdir, node, writes=writes)
    return f"{said}\n{prompt}" if said else prompt


__all__ = ["DIR", "PAUSE_REQUESTED", "mark", "marked", "notice", "take", "with_notice",
           "workspace_changes", "written"]
