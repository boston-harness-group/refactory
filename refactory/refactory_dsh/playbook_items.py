"""Where the playbook's layers live, and the lesson schema.

The playbook is the checked guide for coding agents working on this repository:

- L0, the root ``AGENTS.md`` (always loaded; ``CLAUDE.md`` imports it);
- L1, the nested ``AGENTS.md`` files, one per major area, read for paths under it
  (`l1_sources`); Claude Code's ``.claude/rules`` copies are generated from them
  (`playbook_render`);
- L2, the procedure skills under ``.agents/skills/<name>/SKILL.md``;
- L3, the lesson bank: one JSON file per lesson under ``playbook/lessons/``, each
  anchored to code (`playbook_anchors`) and checked in CI (`playbook_verify`);
- L4, the code structure, is never stored: it is the code graph design mode builds
  (`code_graph`), which the query only points at.

A lesson's schema is closed: every field is required, nothing else is allowed, and
`parse_lesson` reports every problem at once rather than the first.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from refactory_dsh.changed_functions import git_stdout

#: The lesson bank, relative to the repository root.
BANK_DIR = "playbook/lessons"
#: The skills (L2), relative to the repository root: ``<name>/SKILL.md`` each.
SKILLS_DIR = ".agents/skills"
#: The task phases a lesson can be scoped to.
PHASES = ("plan", "implement", "test", "review", "debug")
STATUSES = ("active", "deprecated")
#: The layer sets the evaluator compares (`playbook_eval`): no guide, L0, L0 to L2, everything.
CONDITIONS = ("none", "l0", "l0-l2", "all")
#: The lesson fields, in the order a lesson file is written.
FIELDS = ("id", "scope", "claim", "why", "anchors", "evidence", "helpful", "harmful",
          "last_verified_sha", "status")
SCOPE_FIELDS = ("paths", "phases")

ID_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SHA = re.compile(r"^[0-9a-f]{7,40}$")
_PATH = r"[A-Za-z0-9_.@-][A-Za-z0-9_.@/-]*"
#: ``path::symbol`` (a dotted Python qualname, a TypeScript name or a Markdown slug) or a
#: bare path, relative to the repository root.
ANCHOR_PATTERN = re.compile(rf"^(?P<path>{_PATH})(?:::(?P<symbol>[A-Za-z0-9_$][A-Za-z0-9_$.-]*))?$")
#: Evidence forms: a merged PR, a commit, a documentation heading, or a link (a run, an issue,
#: a review), which is format-checked but not fetched.
EVIDENCE_PR = re.compile(r"^PR #(?P<number>[1-9][0-9]*)$")
EVIDENCE_COMMIT = re.compile(r"^commit (?P<sha>[0-9a-f]{7,40})$")
EVIDENCE_DOC = re.compile(rf"^(?P<path>{_PATH}\.md)#(?P<slug>[A-Za-z0-9_-]+)$")
EVIDENCE_URL = re.compile(r"^https://\S+$")
#: A merged PR's commit title on the squash-merged main: it ends ``(#N)``.
PR_TITLE = re.compile(r"\(#(?P<number>\d+)\)\s*$")
#: A sentence boundary inside a claim: end punctuation followed by more text.
_SENTENCE_BREAK = re.compile(r"[.!?]\s+\S")


class LessonError(ValueError):
    """A lesson does not satisfy the schema; ``problems`` lists every reason."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Scope:
    """Where a lesson applies: path globs (`playbook_query.match`) and task phases."""

    paths: tuple[str, ...]
    phases: tuple[str, ...]


@dataclass(frozen=True)
class Lesson:
    """One L3 item. ``helpful``/``harmful`` change only through a reviewed diff
    (`playbook_propose`); ``last_verified_sha`` is the commit its claim was last checked at."""

    id: str
    scope: Scope
    claim: str
    why: str
    anchors: tuple[str, ...]
    evidence: tuple[str, ...]
    helpful: int
    harmful: int
    last_verified_sha: str
    status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "scope": {"paths": list(self.scope.paths), "phases": list(self.scope.phases)},
            "claim": self.claim,
            "why": self.why,
            "anchors": list(self.anchors),
            "evidence": list(self.evidence),
            "helpful": self.helpful,
            "harmful": self.harmful,
            "last_verified_sha": self.last_verified_sha,
            "status": self.status,
        }

    def to_json(self) -> str:
        """The lesson file's text: schema field order, indent 2, a final newline."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"


def _strings(value: Any, name: str, problems: list[str]) -> tuple[str, ...]:
    if not isinstance(value, list):
        problems.append(f"{name} must be a list of strings")
        return ()
    if not value:
        problems.append(f"{name} must not be empty")
    bad = [item for item in value if not isinstance(item, str) or not item.strip()]
    if bad:
        problems.append(f"{name} must hold non-empty strings only")
        return ()
    return tuple(value)


def _text(value: Any, name: str, problems: list[str]) -> str:
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{name} must be a non-empty string")
        return ""
    if value.lstrip().upper().startswith("TODO"):
        problems.append(f"{name} is still a TODO: write it before the lesson can be used")
    return value


def _counter(value: Any, name: str, problems: list[str]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        problems.append(f"{name} must be an integer")
        return 0
    if value < 0:
        problems.append(f"{name} must not be negative")
    return value


def evidence_kind(entry: str) -> str | None:
    """``pr``, ``commit``, ``doc`` or ``url`` for a well-formed evidence entry, else None."""
    for kind, pattern in (("pr", EVIDENCE_PR), ("commit", EVIDENCE_COMMIT),
                          ("doc", EVIDENCE_DOC), ("url", EVIDENCE_URL)):
        if pattern.match(entry):
            return kind
    return None


def parse_lesson(data: Any, *, stem: str) -> Lesson:
    """Validate one lesson file's data; *stem* is its file name without ``.json``.

    Raises `LessonError` naming every problem: an unknown or missing field, a wrong type,
    an empty list, an id that is not kebab-case or not the file stem, an unknown phase or
    status, a negative or non-integer counter, a claim that is not one sentence on one line
    ending in "." (or is still a TODO), an anchor not of the form ``path::symbol`` or
    ``path``, or an evidence entry not ``PR #N``, ``commit <sha>``, ``<path>.md#<slug>`` or
    an ``https://`` link (a run link counts on its own).
    """
    if not isinstance(data, dict):
        raise LessonError(["a lesson must be a JSON object"])
    problems: list[str] = []
    unknown = sorted(set(data) - set(FIELDS))
    if unknown:
        problems.append(f"unknown field(s): {', '.join(unknown)}")
    missing = [name for name in FIELDS if name not in data]
    if missing:
        problems.append(f"missing field(s): {', '.join(missing)}")

    identifier = data.get("id")
    if "id" in data:
        if not isinstance(identifier, str) or not ID_PATTERN.match(identifier):
            problems.append("id must be lower-case words joined by '-' (e.g. 'run-retention-applied')")
        elif identifier != stem:
            problems.append(f"id {identifier!r} must equal the file name {stem!r}")

    paths: tuple[str, ...] = ()
    phases: tuple[str, ...] = ()
    if "scope" in data:
        scope = data["scope"]
        if not isinstance(scope, dict):
            problems.append("scope must be an object with paths and phases")
        else:
            extra = sorted(set(scope) - set(SCOPE_FIELDS))
            if extra:
                problems.append(f"unknown scope field(s): {', '.join(extra)}")
            absent = [name for name in SCOPE_FIELDS if name not in scope]
            if absent:
                problems.append(f"missing scope field(s): {', '.join(absent)}")
            if "paths" in scope:
                paths = _strings(scope["paths"], "scope.paths", problems)
                for glob in paths:
                    if glob.startswith("/") or ".." in glob.split("/"):
                        problems.append(f"scope path {glob!r} must be relative to the repository root")
            if "phases" in scope:
                phases = _strings(scope["phases"], "scope.phases", problems)
                for phase in phases:
                    if phase not in PHASES:
                        problems.append(f"unknown phase {phase!r}; known: {', '.join(PHASES)}")

    claim = _text(data.get("claim"), "claim", problems) if "claim" in data else ""
    if claim and ("\n" in claim.strip() or not claim.rstrip().endswith(".")
                  or _SENTENCE_BREAK.search(claim.strip())):
        problems.append("claim must be one imperative sentence on one line, ending in '.'")
    why = _text(data.get("why"), "why", problems) if "why" in data else ""

    anchors = _strings(data.get("anchors"), "anchors", problems) if "anchors" in data else ()
    for anchor in anchors:
        match = ANCHOR_PATTERN.match(anchor)
        if not match or ".." in match.group("path").split("/"):
            problems.append(f"anchor {anchor!r} must be 'path::symbol' or 'path', relative to the root")

    evidence = _strings(data.get("evidence"), "evidence", problems) if "evidence" in data else ()
    kinds = [evidence_kind(entry) for entry in evidence]
    for entry, kind in zip(evidence, kinds):
        if kind is None:
            problems.append(f"evidence {entry!r} must be 'PR #N', 'commit <sha>', "
                            "'<path>.md#<slug>' or an https URL")

    helpful = _counter(data.get("helpful"), "helpful", problems) if "helpful" in data else 0
    harmful = _counter(data.get("harmful"), "harmful", problems) if "harmful" in data else 0

    sha = data.get("last_verified_sha")
    if "last_verified_sha" in data and (not isinstance(sha, str) or not _SHA.match(sha)):
        problems.append("last_verified_sha must be a commit sha (7 to 40 lower-case hex digits)")
    status = data.get("status")
    if "status" in data and status not in STATUSES:
        problems.append(f"unknown status {status!r}; known: {', '.join(STATUSES)}")

    if problems:
        raise LessonError(problems)
    return Lesson(id=identifier, scope=Scope(paths, phases), claim=claim, why=why,
                  anchors=anchors, evidence=evidence, helpful=helpful, harmful=harmful,
                  last_verified_sha=sha, status=status)


def lesson_path(root: Path, lesson_id: str) -> Path:
    return Path(root) / BANK_DIR / f"{lesson_id}.json"


def load_bank(root: Path) -> tuple[list[Lesson], list[str]]:
    """Every lesson under ``<root>/playbook/lessons``, by id, and the problems of those that
    do not parse (each prefixed with its file)."""
    folder = Path(root) / BANK_DIR
    lessons: list[Lesson] = []
    problems: list[str] = []
    if not folder.is_dir():
        return lessons, problems
    for path in sorted(folder.iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        where = f"{BANK_DIR}/{path.name}"
        if path.suffix != ".json":
            problems.append(f"{where}: the lesson bank holds only <id>.json files")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            problems.append(f"{where}: not readable JSON ({exc})")
            continue
        try:
            lessons.append(parse_lesson(data, stem=path.stem))
        except LessonError as exc:
            problems.extend(f"{where}: {problem}" for problem in exc.problems)
    return lessons, problems


def find_root(cwd: Path | None = None) -> Path:
    """The git top level of *cwd* (default: the current folder).

    Never ``paths.REPO_ROOT``: that is the installed refactory's checkout, and the
    playbook belongs to the repository being worked on. Raises ``LookupError`` outside git.
    """
    found = git_stdout(Path(cwd or Path.cwd()), "rev-parse", "--show-toplevel")
    if not (found or "").strip():
        raise LookupError("not inside a git repository: run from the repository, or give --root")
    return Path(found.strip())


def default_base(root: Path) -> str:
    """The base branch to compare with: ``origin/main`` when it resolves, else ``main``."""
    probe = git_stdout(root, "rev-parse", "--verify", "--quiet", "origin/main^{commit}")
    return "origin/main" if probe is not None else "main"


def l1_sources(root: Path) -> list[str]:
    """The nested ``AGENTS.md`` files (tracked, or new and not ignored); the root one is L0."""
    listed = git_stdout(root, "ls-files", "--cached", "--others", "--exclude-standard") or ""
    found = set()
    for line in listed.splitlines():
        path = line.strip()
        if path.endswith("/AGENTS.md") and (Path(root) / path).is_file():
            found.add(path)
    return sorted(found)


def skill_files(root: Path) -> list[str]:
    """The skills (L2): ``.agents/skills/<name>/SKILL.md``, repository-relative, sorted."""
    folder = Path(root) / SKILLS_DIR
    if not folder.is_dir():
        return []
    return sorted(f"{SKILLS_DIR}/{path.parent.name}/SKILL.md" for path in folder.glob("*/SKILL.md"))


def frontmatter(text: str) -> dict[str, str] | None:
    """A skill's ``---`` frontmatter as ``{key: value}``; None when it has none."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        if ":" in line and not line.startswith((" ", "\t")):
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip().strip('"').strip("'")
    return None
