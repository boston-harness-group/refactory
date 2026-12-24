"""Answer "what should an agent read before changing these paths in this phase?".

Given target or changed paths and an optional task phase, the query returns the area
guides (L1) whose folder holds a path, and the 3 to 5 active lessons (L3) whose scope
matches, as plain text any harness can read. Each returned lesson's anchors are
re-resolved against the working tree (verify on read): one that no longer resolves is
printed with a warning rather than trusted. Structure (L4) is never stored: with a code
graph folder the query only points at ``refactory graph``.

Lessons rank as `code_graph.query_graph` ranks nodes: the strongest match first (an exact
file over a folder glob, a deeper folder over a shallower one), then the reviewed
helpful-minus-harmful count, then the id, so the order is the same on every run.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from refactory_dsh.changed_functions import git_stdout
from refactory_dsh.playbook_anchors import resolve
from refactory_dsh.playbook_items import Lesson, l1_sources, load_bank

LIMITS = (3, 4, 5)
_WILD = re.compile(r"[*?\[]")


@lru_cache(maxsize=512)
def _compile(glob: str) -> re.Pattern[str]:
    pattern = glob[2:] if glob.startswith("./") else glob
    out: list[str] = []
    index = 0
    while index < len(pattern):
        if pattern.startswith("**/", index):
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return re.compile("".join(out))


def normalize(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.rstrip("/")


def match(glob: str, path: str) -> bool:
    """Whether repository path *path* matches *glob*.

    ``*`` and ``?`` stop at ``/``; ``**/`` spans any number of folders; a trailing
    ``/**`` covers everything under the folder; dots are literal, so ``.claude/**`` is
    not ``claude/**``. Only a leading ``./`` is stripped.
    """
    return _compile(glob).fullmatch(normalize(path)) is not None


def specificity(glob: str) -> int:
    """How narrowly *glob* points: an exact path 1000, else its literal leading folders."""
    pattern = glob[2:] if glob.startswith("./") else glob
    if not _WILD.search(pattern):
        return 1000
    literal = 0
    for part in pattern.split("/"):
        if _WILD.search(part):
            break
        literal += 1
    return literal


@dataclass(frozen=True)
class Hit:
    """A lesson that applies, with each anchor and whether it still resolves."""

    lesson: Lesson
    score: int
    anchors: tuple[tuple[str, bool], ...]


@dataclass(frozen=True)
class QueryResult:
    l1: list[str]
    hits: list[Hit]
    graph_hint: str | None
    applicable: int = 0
    problems: list[str] = field(default_factory=list)


def _relative(root: Path, path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            return normalize(path)
    return normalize(path)


def _governs(source: str, path: str) -> bool:
    folder = source.rsplit("/", 1)[0]
    return path == folder or path.startswith(folder + "/")


def _graph_hint(graph: str) -> str:
    if not Path(graph).is_dir():
        return f"No code graph at {graph}; structure (L4) is not stored here, so read the code."
    return (f"Structure (L4) is not stored here; ask the code graph: "
            f"uv run refactory graph query WORDS... --graph {graph} "
            f"(or explain NAME, callers NAME, path A B)")


def _covered(root: Path, target: str) -> list[str]:
    """The paths a target stands for: itself, and for a folder every file under it."""
    if not target or not (root / target).is_dir():
        return [target]
    listed = git_stdout(root, "ls-files", "--cached", "--others", "--exclude-standard", "--", target) or ""
    return [target, *(line.strip() for line in listed.splitlines() if line.strip())]


def query(root: Path, paths: list[str], *, phase: str | None = None, limit: int = 5,
          graph: str | None = None, lessons: list[Lesson] | None = None) -> QueryResult:
    """The area guides and the top *limit* (3 to 5) lessons for *paths* in *phase*."""
    if limit not in LIMITS:
        raise ValueError(f"limit must be 3, 4 or 5, not {limit}")
    root = Path(root)
    targets = [_relative(root, path) for path in paths if path and path.strip()]
    problems: list[str] = []
    if lessons is None:
        lessons, problems = load_bank(root)
    l1 = [source for source in l1_sources(root) if any(_governs(source, path) for path in targets)]
    # A folder target is every file under it, so its lessons agree with its area guides.
    covered = sorted({path for target in targets for path in _covered(root, target)})
    scored: list[tuple[int, Lesson]] = []
    for lesson in lessons:
        if lesson.status != "active":
            continue
        if phase is not None and phase not in lesson.scope.phases:
            continue
        best = max((specificity(glob) for glob in lesson.scope.paths
                    if any(match(glob, path) for path in covered)), default=None)
        if best is not None:
            scored.append((best, lesson))
    scored.sort(key=lambda item: (-item[0], -(item[1].helpful - item[1].harmful), item[1].id))
    hits = [Hit(lesson, score, tuple((anchor, resolve(root, anchor) is not None)
                                     for anchor in lesson.anchors))
            for score, lesson in scored[:limit]]
    return QueryResult(l1=l1, hits=hits, graph_hint=_graph_hint(graph) if graph else None,
                       applicable=len(scored), problems=problems)


def changed_paths(root: Path, base: str) -> list[str]:
    """The paths changed since *base*: committed (``base...HEAD``), staged, unstaged and new."""
    found: set[str] = set()
    for args in (("diff", "--name-only", f"{base}...HEAD"), ("diff", "--name-only", "HEAD"),
                 ("ls-files", "--others", "--exclude-standard")):
        listed = git_stdout(Path(root), *args) or ""
        found.update(line.strip() for line in listed.splitlines() if line.strip())
    return sorted(found)


def format_result(result: QueryResult) -> str:
    """The answer as plain text."""
    lines = ["Area guides:"]
    lines += [f"  {source}" for source in result.l1] or ["  (none for these paths)"]
    if result.hits:
        lines.append(f"Lessons ({len(result.hits)} of {result.applicable} that apply):")
    else:
        lines.append("Lessons: none apply to these paths and this phase.")
    for number, hit in enumerate(result.hits, 1):
        lesson = hit.lesson
        lines.append(f"{number}. {lesson.id}")
        lines.append(f"   {lesson.claim}")
        lines.append(f"   why: {lesson.why}")
        for anchor, resolves in hit.anchors:
            if resolves:
                lines.append(f"   anchors: {anchor} (resolves)")
            else:
                lines.append(f"   anchor no longer resolves: {anchor} "
                             "(re-verify before relying on it)")
        lines.append(f"   evidence: {', '.join(lesson.evidence)}")
    if result.graph_hint:
        lines.append(result.graph_hint)
    if result.problems:
        lines.append(f"({len(result.problems)} problem(s) in the lesson bank were skipped; "
                     "run uv run refactory playbook verify)")
    return "\n".join(lines) + "\n"
