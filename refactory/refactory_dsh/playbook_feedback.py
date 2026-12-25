"""The local helpful/harmful tally for playbook lessons.

A vote is recorded where a person or an agent used a lesson; it lives in a declared
``project`` memory (`memory.MemoryStore`, unchanged) under the git-ignored ``.factory/``,
so it never reaches a pull request by itself. It reaches the bank only as counter
changes inside `playbook_propose`'s diff, which a person reviews. The tally belongs to the
repository, not to one checkout: a vote cast in a linked worktree (an agent's) is kept in
the main checkout's ``.factory/``, so it outlives the worktree and `propose` sees it.
"""
from __future__ import annotations

from pathlib import Path

from refactory_dsh.changed_functions import git_stdout
from refactory_dsh.memory import MemoryStore
from refactory_dsh.nn.declarations import Memory

NAMESPACE = "playbook.feedback"


def shared_root(root: Path) -> Path:
    """The main checkout of *root*'s repository (*root* itself when it is the main one)."""
    common = git_stdout(Path(root), "rev-parse", "--path-format=absolute", "--git-common-dir")
    common_dir = Path(common.strip()) if (common or "").strip() else None
    if common_dir is not None and common_dir.name == ".git" and common_dir.parent.is_dir():
        return common_dir.parent
    return Path(root)


def store(root: Path) -> MemoryStore:
    """The tally's store: ``<main checkout>/.factory/memory/playbook.feedback.json``."""
    root = shared_root(root)
    declaration = Memory(NAMESPACE, kind="map", retention="project",
                         description="helpful/harmful votes per playbook lesson, folded by propose")
    return MemoryStore([declaration], run_root=root / ".factory" / "playbook",
                       project_root=root / ".factory")


def _counts(value: object) -> dict[str, int]:
    counts = value if isinstance(value, dict) else {}
    return {name: int(counts.get(name, 0) or 0) for name in ("helpful", "harmful")}


def record(root: Path, lesson_id: str, helpful: bool) -> dict[str, int]:
    """Add one vote for *lesson_id*; returns its counts now."""
    memory = store(root)
    counts = _counts(memory.get(NAMESPACE, lesson_id))
    counts["helpful" if helpful else "harmful"] += 1
    memory.set(NAMESPACE, lesson_id, counts)
    return counts


def tally(root: Path) -> dict[str, dict[str, int]]:
    """Every lesson's counts not yet folded into the bank, by id."""
    entries = store(root).read(NAMESPACE, {}) or {}
    return {lesson_id: _counts(value) for lesson_id, value in sorted(entries.items())}


def clear(root: Path, lesson_id: str | None = None) -> list[str]:
    """Set the counts to zero (one lesson, or all), after propose's diff was merged."""
    memory = store(root)
    ids = [lesson_id] if lesson_id else sorted(tally(root))
    for identifier in ids:
        memory.set(NAMESPACE, identifier, {"helpful": 0, "harmful": 0})
    return ids
