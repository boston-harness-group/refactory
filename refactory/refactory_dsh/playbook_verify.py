"""Check the playbook against the code: CI fails a pull request that breaks it.

Failures (exit 1): a lesson file that breaks the schema; an anchor that no longer
resolves; evidence that does not resolve offline (a ``PR #N`` absent from the
first-parent history, an unknown commit, a missing heading); in the guides and skills, a
relative link whose file or ``#slug`` is missing, a backticked ``path::symbol`` that does
not resolve, a skill whose frontmatter is not the agentskills form; a root ``AGENTS.md``
over `L0_MAX_BYTES`; an area guide's legacy block missing from a sibling ``CLAUDE.md``
that does not import it; a rule copy that differs from a fresh render (`playbook_render`).

Reported, not failed (exit 0): a lesson whose anchored code changed since it was last
verified (stale: re-read the claim, then ``--stamp`` it; the commit that landed the stamp
counts as the re-read, `stamped_at`), one whose ``last_verified_sha`` is not in this
branch's history (``unverifiable: re-verify <id>``; main is squash-merged, so a sha from a
side branch is never diffed), and evidence that is a link (unchecked offline). A deprecated
lesson's anchors are not checked: deprecating is how a lesson whose code is gone expires.
"""
from __future__ import annotations

import json
import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from refactory_dsh import playbook_render
from refactory_dsh.changed_functions import changed_functions, git_stdout, parse_diff
from refactory_dsh.playbook_anchors import parse_anchor, read_source, resolve, slugs
from refactory_dsh.playbook_items import (
    BANK_DIR, EVIDENCE_COMMIT, EVIDENCE_DOC, EVIDENCE_PR, ID_PATTERN, PR_TITLE, Lesson,
    evidence_kind, frontmatter, l1_sources, lesson_path, load_bank, parse_lesson, skill_files,
)

#: The root guide's size bound: the size it had when the playbook began. Curate, do not grow.
L0_MAX_BYTES = 2078
#: Where a person or an agent reads how the playbook works and how to change it.
GUIDE = "refactory/docs/contributing.md#the-agent-guide-the-playbook"
LEGACY_OPEN = "<!-- playbook:legacy-header -->"
LEGACY_CLOSE = "<!-- /playbook:legacy-header -->"
_LINK = re.compile(r"\]\(([^)\s]+)\)")
_TICKED_ANCHOR = re.compile(r"`([A-Za-z0-9_.@/-]+::[A-Za-z0-9_$][A-Za-z0-9_$.-]*)`")
_FENCE = re.compile(r"^```.*?^```[^\n]*$", re.MULTILINE | re.DOTALL)


@dataclass
class VerifyReport:
    failures: list[str] = field(default_factory=list)
    stale: list[str] = field(default_factory=list)
    unverifiable: list[str] = field(default_factory=list)
    #: Evidence that is a link, format-checked but not fetched offline.
    unchecked: list[str] = field(default_factory=list)
    checked: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failures


def is_ancestor(root: Path, sha: str, rev: str) -> bool:
    return git_stdout(Path(root), "merge-base", "--is-ancestor", sha, rev) is not None


def evidence_resolves(root: Path, entry: str, *, rev: str | None = None) -> bool:
    """Whether one evidence entry resolves offline in the working tree (or at commit *rev*).

    ``PR #N``: a first-parent commit titled ``(#N)``; ``commit <sha>``: a commit in the
    history; ``<path>.md#<slug>``: a heading of that file. A link (a run, an issue) is
    format-checked by the schema and not fetched: it counts here, and `verify` lists it as
    unchecked. The evaluator asks the same at a PR's parent, so a lesson citing that PR (or
    a later one) is left out of its replay.
    """
    at = rev or "HEAD"
    kind = evidence_kind(entry)
    if kind == "pr":
        number = EVIDENCE_PR.match(entry).group("number")
        # --grep searches the whole message, and a body may cite another PR as "(#N)":
        # only a title ending in "(#N)" is that PR's merge.
        found = git_stdout(Path(root), "log", "--first-parent", "-F", "--grep", f"(#{number})",
                           "--format=%s", at) or ""
        return any((match := PR_TITLE.search(subject)) and match.group("number") == number
                   for subject in found.splitlines())
    if kind == "commit":
        sha = EVIDENCE_COMMIT.match(entry).group("sha")
        typed = git_stdout(Path(root), "cat-file", "-t", sha)
        return (typed or "").strip() == "commit" and is_ancestor(root, sha, at)
    if kind == "doc":
        match = EVIDENCE_DOC.match(entry)
        text = read_source(root, match.group("path"), rev=rev)
        return text is not None and match.group("slug") in slugs(text)
    return kind == "url"


def anchor_touched(root: Path, anchor: str, entries: list[dict[str, Any]],
                   parsed: dict[str, dict[str, list[int]]], *, head_rev: str | None,
                   base_rev: str) -> bool:
    """Whether a diff from *base_rev* to *head_rev* (None: the working tree) changed *anchor*.

    *entries* are `changed_functions` over that diff, *parsed* its `parse_diff`. A Python
    symbol is touched when a changed function is it or one of its members; a TypeScript or
    Markdown symbol when an added line falls in its span at the head or a removed line in
    its span at the base; a bare path when anything under it changed.
    """
    path, symbol = parse_anchor(anchor)
    if symbol is None:
        return any(changed == path or changed.startswith(path.rstrip("/") + "/")
                   for changed, lines in parsed.items() if lines["added"] or lines["removed"])
    changes = parsed.get(path)
    if not changes:
        return False
    if path.endswith(".py"):
        key = f"{path}::{symbol}"
        return any(entry.get("function") == key or str(entry.get("function", "")).startswith(key + ".")
                   for entry in entries)
    head = resolve(root, anchor, rev=head_rev)
    base = resolve(root, anchor, rev=base_rev)
    return bool((head and any(head.start <= line <= head.end for line in changes["added"]))
                or (base and any(base.start <= line <= base.end for line in changes["removed"])))


def _strip_fences(text: str) -> str:
    return _FENCE.sub("", text)


def _check_links(root: Path, rel: str, text: str) -> list[str]:
    problems = []
    body = _strip_fences(text)
    for target in _LINK.findall(body):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc:
            continue
        if parsed.path:
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(rel), unquote(parsed.path)))
            if resolved.startswith("../") or resolved == ".." or not (root / resolved).exists():
                problems.append(f"{rel}: link {target} points at a file that does not exist")
                continue
        else:
            resolved = rel
        if parsed.fragment and resolved.endswith(".md"):
            linked = read_source(root, resolved) or ""
            if unquote(parsed.fragment) not in slugs(linked):
                problems.append(f"{rel}: link {target} names a heading {resolved} does not have")
    for anchor in _TICKED_ANCHOR.findall(body):
        if resolve(root, anchor) is None:
            problems.append(f"{rel}: anchor `{anchor}` no longer resolves; fix the guide")
    return problems


def _check_skill(root: Path, rel: str, text: str) -> list[str]:
    folder = rel.split("/")[-2]
    meta = frontmatter(text)
    if meta is None:
        return [f"{rel}: a skill starts with a '---' frontmatter holding name and description"]
    problems = []
    name = meta.get("name", "")
    if not ID_PATTERN.match(name) or len(name) > 64:
        problems.append(f"{rel}: name {name!r} must be lower-case words joined by '-', at most 64")
    elif name != folder:
        problems.append(f"{rel}: name {name!r} must equal its folder {folder!r}")
    description = meta.get("description", "")
    if not description:
        problems.append(f"{rel}: description is missing")
    elif len(description) > 1024:
        problems.append(f"{rel}: description is longer than 1024 characters")
    return problems


def _legacy_block(text: str) -> str | None:
    start = text.find(LEGACY_OPEN)
    end = text.find(LEGACY_CLOSE)
    if start < 0 or end < start:
        return None
    return text[start:end + len(LEGACY_CLOSE)]


def check_layers(root: Path) -> tuple[list[str], int]:
    """L0, L1 and L2 problems, and how many files were checked."""
    root = Path(root)
    problems: list[str] = []
    files = []
    l0 = root / "AGENTS.md"
    if not l0.is_file():
        problems.append("AGENTS.md (the always-loaded root guide) is missing")
    else:
        size = len(l0.read_bytes())
        if size > L0_MAX_BYTES:
            problems.append(f"AGENTS.md is {size} bytes, over the {L0_MAX_BYTES}-byte bound: "
                            "curate it (move area detail to an area guide or a lesson)")
        files.append("AGENTS.md")
    sources = l1_sources(root)
    files += sources
    skills = skill_files(root)
    files += skills
    for rel in files:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        problems += _check_links(root, rel, text)
        if rel in skills:
            problems += _check_skill(root, rel, text)
    for source in sources:
        sibling = root / source.rsplit("/", 1)[0] / "CLAUDE.md"
        if not sibling.is_file():
            continue
        sibling_text = sibling.read_text(encoding="utf-8", errors="replace")
        if "@AGENTS.md" in sibling_text:
            continue
        sibling_rel = sibling.relative_to(root).as_posix()
        block = _legacy_block((root / source).read_text(encoding="utf-8", errors="replace"))
        if block is None:
            problems.append(f"{sibling_rel} does not import @AGENTS.md, so {source} must carry a "
                            f"{LEGACY_OPEN} block that {sibling_rel} repeats verbatim")
        elif block not in sibling_text:
            problems.append(f"{sibling_rel} does not repeat {source}'s legacy block verbatim; "
                            "copy the block between the playbook:legacy-header markers")
    try:
        problems += playbook_render.check(root)
    except ValueError as exc:
        problems.append(str(exc))
    return problems, len(files)


def stamped_at(root: Path, lesson: Lesson) -> str | None:
    """Where *lesson* was last re-read: the newest commit that set its ``last_verified_sha``,
    or None when it was set in the working tree (a new lesson, or an uncommitted stamp).

    A person stamps a lesson after re-reading it against the code in front of them, which
    holds their own change to the anchored code. On a squash-merged main the sha the stamp
    writes is the merge base (`stamp`), older than that change, so diffing from the sha alone
    would report the lesson stale forever; the change the stamp landed with is the re-read.
    """
    rel = f"{BANK_DIR}/{lesson.id}.json"
    committed = git_stdout(Path(root), "show", f"HEAD:{rel}")
    try:
        if committed is None or json.loads(committed).get("last_verified_sha") != lesson.last_verified_sha:
            return None
    except ValueError:
        return None
    found = git_stdout(Path(root), "log", "-1", "--format=%H", "-G", '"last_verified_sha"',
                       "HEAD", "--", rel)
    return (found or "").strip() or lesson.last_verified_sha


def _staleness(root: Path, lessons: list[Lesson], report: VerifyReport) -> None:
    groups: dict[str, list[Lesson]] = defaultdict(list)
    for lesson in lessons:
        sha = lesson.last_verified_sha
        exists = git_stdout(root, "cat-file", "-e", f"{sha}^{{commit}}") is not None
        if not exists or not is_ancestor(root, sha, "HEAD"):
            why = "is not a known commit" if not exists else "is not in this branch's history"
            report.unverifiable.append(f"unverifiable: re-verify {lesson.id} "
                                       f"(last_verified_sha {sha[:12]} {why})")
            continue
        stamped = stamped_at(root, lesson)
        if stamped is None:
            continue  # re-read against the working tree just now
        groups[stamped if is_ancestor(root, sha, stamped) else sha].append(lesson)
    for since, group in sorted(groups.items()):
        anchored = sorted({parse_anchor(anchor)[0] for lesson in group for anchor in lesson.anchors})
        diff = (git_stdout(root, "diff", since, "--", *anchored) or "") if anchored else ""
        entries = changed_functions(diff, root, since) if diff.strip() else []
        parsed = parse_diff(diff)
        for lesson in group:
            changed = [anchor for anchor in lesson.anchors
                       if anchor_touched(root, anchor, entries, parsed, head_rev=None, base_rev=since)]
            if changed:
                report.stale.append(
                    f"stale: {lesson.id}: {', '.join(changed)} changed since {since[:12]}; re-read "
                    f"the claim, then uv run refactory playbook verify --stamp {lesson.id}")


def verify(root: Path, *, staleness: bool = True) -> VerifyReport:
    """Check the bank, the anchors, the evidence, the guides and the rule copies."""
    root = Path(root)
    report = VerifyReport()
    lessons, problems = load_bank(root)
    report.failures += problems
    for lesson in lessons:
        # A deprecated lesson is expired: its anchors may be gone, which is why it was retired.
        for anchor in lesson.anchors if lesson.status == "active" else ():
            if resolve(root, anchor) is None:
                report.failures.append(f"lesson {lesson.id}: anchor no longer resolves: {anchor} "
                                       "(fix the anchor or deprecate the lesson in the same change)")
        for entry in lesson.evidence:
            if evidence_kind(entry) == "url":
                report.unchecked.append(f"unchecked: {lesson.id}: {entry} (a link, not fetched offline)")
            elif not evidence_resolves(root, entry):
                report.failures.append(f"lesson {lesson.id}: evidence does not resolve: {entry}")
    layer_problems, files = check_layers(root)
    report.failures += layer_problems
    report.checked = {"lessons": len(lessons), "guides": files}
    if staleness:
        _staleness(root, [lesson for lesson in lessons if lesson.status == "active"], report)
    return report


def stamp(root: Path, ids: list[str], *, base: str) -> list[Path]:
    """Set each lesson's ``last_verified_sha`` to ``git merge-base HEAD <base>``.

    The merge base, never the pull request's head: main is squash-merged, so a PR head
    is not in main's history and the stamp would read as unverifiable after the merge.
    Raises ``ValueError`` for an unknown lesson or a base that does not resolve.
    """
    root = Path(root)
    sha = (git_stdout(root, "merge-base", "HEAD", base) or "").strip()
    if not sha:
        raise ValueError(f"no merge base between HEAD and {base!r}")
    written = []
    for lesson_id in ids:
        path = lesson_path(root, lesson_id)
        if not path.is_file():
            raise ValueError(f"no lesson {lesson_id!r} in the bank")
        try:
            lesson = parse_lesson(json.loads(path.read_text(encoding="utf-8")), stem=path.stem)
        except ValueError as exc:
            raise ValueError(f"{lesson_id}: fix the lesson before stamping it: {exc}") from exc
        path.write_text(replace(lesson, last_verified_sha=sha).to_json(), encoding="utf-8")
        written.append(path)
    return written


def format_report(report: VerifyReport) -> str:
    lines = [f"Playbook: {report.checked.get('lessons', 0)} lessons, "
             f"{report.checked.get('guides', 0)} guides and skills checked."]
    lines += [f"FAIL {problem}" for problem in report.failures]
    lines += report.stale
    lines += report.unverifiable
    lines += report.unchecked
    if report.failures:
        lines.append(f"{len(report.failures)} failure(s): fix them in this change.")
    else:
        lines.append("OK" + (f" ({len(report.stale)} stale, {len(report.unverifiable)} unverifiable "
                             "to re-read)" if report.stale or report.unverifiable else ""))
    lines += fix_steps(report)
    return "\n".join(lines) + "\n"


def fix_steps(report: VerifyReport) -> list[str]:
    """How to fix what *report* found, one step per kind of problem; empty when clean.

    Written for whoever reads the CI log, a person or the agent session behind the pull
    request, so the next action is in the report and not only in the guide.
    """
    rules = [problem for problem in report.failures if playbook_render.RULES_DIR in problem]
    lessons = [problem for problem in report.failures if problem not in rules
               and (problem.startswith("lesson ") or problem.startswith(BANK_DIR))]
    others = [problem for problem in report.failures if problem not in rules and problem not in lessons]
    steps = []
    if lessons:
        steps.append(f"A lesson ({BANK_DIR}/<id>.json): point its anchors at where the code now "
                     "lives (path::symbol); make each evidence a merged `PR #N`, a `commit <sha>` "
                     "on main or a `doc.md#heading`; or set \"status\": \"deprecated\" when the "
                     "rule no longer holds.")
    if rules:
        steps.append("A rule copy: edit its source AGENTS.md, then run uv run refactory playbook "
                     "render (never edit .claude/rules by hand).")
    if others:
        steps.append("A guide or skill: fix the link, anchor or frontmatter in the file named.")
    if report.stale or report.unverifiable:
        steps.append("A stale or unverifiable lesson: re-read its claim against the code; if it "
                     "still holds, run uv run refactory playbook verify --stamp <id>; if not, fix "
                     "or deprecate it.")
    if not steps:
        return []
    return [f"How to fix (see {GUIDE}):", *(f"- {step}" for step in steps),
            "- Then run uv run refactory playbook verify again."]
