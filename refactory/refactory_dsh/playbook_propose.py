"""Propose lesson changes for one merged pull request, as a diff a person reviews.

Given a merged commit titled ``… (#N)``, the proposer reads what the PR changed (on its
own files, in a detached worktree at the commit, never the working tree) and prints a
unified diff of lesson files only:

- an update: an active lesson whose anchored code the PR changed gets
  ``last_verified_sha`` set to the commit, under a ``# update`` line asking for the
  claim to be re-read;
- a deprecation: a lesson whose anchor resolved before the PR, not after it and not now
  gets ``status: deprecated``;

both only for a PR merged after the lesson was last verified, so a stamp never moves back;
- an addition, only when asked: a draft ``pr-<N>-lesson.json`` citing ``PR #N``, anchored
  to the PR's changed functions, whose claim and why are TODO, so it fails the schema
  until a person writes them;
- with ``feedback``, the local helpful/harmful tally (`playbook_feedback`) folded into
  the counters.

Nothing is written, and the bank is never rewritten whole: each change is one lesson's
small diff. Guides and skills (L0 to L2) are never proposed here; they change only by a
pull request a person writes.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import replace
from pathlib import Path

from refactory_dsh import detached_worktree, playbook_feedback
from refactory_dsh.changed_functions import changed_functions, git_stdout, is_test_path, parse_diff
from refactory_dsh.playbook_anchors import resolve
from refactory_dsh.playbook_items import BANK_DIR, Lesson, Scope, load_bank
from refactory_dsh.playbook_verify import anchor_touched, is_ancestor, stamped_at

_PR_TITLE = re.compile(r"\(#(\d+)\)\s*$")
MAX_DRAFT_ANCHORS = 5


class NotAMergedPR(ValueError):
    """The commit is not a merged pull request (its title carries no ``(#N)``)."""


def pr_number(root: Path, sha: str) -> int:
    """The PR number in *sha*'s title. Raises `NotAMergedPR` otherwise."""
    subject = git_stdout(Path(root), "log", "-1", "--format=%s", sha)
    if subject is None:
        raise NotAMergedPR(f"{sha!r} is not a commit here")
    match = _PR_TITLE.search(subject.strip())
    if not match:
        raise NotAMergedPR(f"{sha[:12]} is not a merged pull request: its title "
                           f"{subject.strip()!r} carries no (#N)")
    return int(match.group(1))


def _diff(path: str, old: str | None, new: str) -> str:
    before = old.splitlines(keepends=True) if old is not None else []
    return "".join(difflib.unified_diff(before, new.splitlines(keepends=True),
                                        fromfile=f"a/{path}" if old is not None else "/dev/null",
                                        tofile=f"b/{path}"))


def _draft(root: Path, number: int, sha: str, entries: list[dict], parsed: dict) -> Lesson:
    # Only what the PR left in place: a function it removed is no anchor for a new lesson.
    functions = [entry["function"] for entry in entries
                 if "::" in entry["function"] and not entry.get("test") and not entry.get("generated")
                 and resolve(root, entry["function"], rev=sha) is not None]
    files = sorted(path for path in parsed if not is_test_path(path))
    anchors = functions[:MAX_DRAFT_ANCHORS] or files[:MAX_DRAFT_ANCHORS] or ["AGENTS.md"]
    return Lesson(id=f"pr-{number}-lesson", scope=Scope(tuple(files) or ("**",), ("implement",)),
                  claim="TODO: write the lesson as one imperative sentence.",
                  why=f"TODO: say what went wrong or right in PR #{number}, and how it shows.",
                  anchors=tuple(anchors), evidence=(f"PR #{number}",), helpful=0, harmful=0,
                  last_verified_sha=sha, status="active")


def _after_last_read(root: Path, lesson: Lesson, sha: str) -> bool:
    """Whether merged commit *sha* came after the lesson was last verified.

    The lesson was last read at its ``last_verified_sha``, or at the later commit that
    landed its stamp (`playbook_verify.stamped_at`); a stamp still in the working tree is a
    read just now. A PR at or before that point is already covered: proposing it would
    move the stamp backwards.
    """
    stamped = stamped_at(root, lesson)
    if stamped is None:
        return False
    read = stamped if is_ancestor(root, lesson.last_verified_sha, stamped) else lesson.last_verified_sha
    return read != sha and is_ancestor(root, read, sha)


def propose(root: Path, sha: str, *, add: bool = False, feedback: bool = False) -> str:
    """The proposed lesson changes for merged commit *sha*, as text; writes nothing."""
    root = Path(root)
    number = pr_number(root, sha)
    full = (git_stdout(root, "rev-parse", "--verify", f"{sha}^{{commit}}") or "").strip()
    parent = f"{full}^"
    diff = git_stdout(root, "diff", parent, full) or ""
    parsed = parse_diff(diff)
    with detached_worktree.detached(root, full) as checkout:
        entries = changed_functions(diff, checkout, parent) if diff.strip() else []
        lessons, _problems = load_bank(root)
        tallies = playbook_feedback.tally(root) if feedback else {}
        out: list[str] = []
        for lesson in lessons:
            path = f"{BANK_DIR}/{lesson.id}.json"
            notes: list[str] = []
            changed = lesson
            if lesson.status == "active" and _after_last_read(root, lesson, full):
                # Gone in the PR and still gone now: a later change may have brought it back.
                gone = [anchor for anchor in lesson.anchors
                        if resolve(checkout, anchor, rev=parent) is not None
                        and resolve(checkout, anchor, rev=full) is None
                        and resolve(root, anchor) is None]
                touched = [anchor for anchor in lesson.anchors
                           if anchor_touched(checkout, anchor, entries, parsed, head_rev=full,
                                             base_rev=parent)]
                if gone:
                    changed = replace(changed, status="deprecated")
                    notes.append(f"# deprecate {lesson.id}: PR #{number} removed {', '.join(gone)}; "
                                 "deprecate it, or re-anchor it if the rule still holds")
                elif touched:
                    changed = replace(changed, last_verified_sha=full)
                    notes.append(f"# update {lesson.id}: PR #{number} changed {', '.join(touched)}; "
                                 "re-read the claim against the new code before merging this")
            votes = tallies.get(lesson.id)
            if votes and (votes["helpful"] or votes["harmful"]):
                changed = replace(changed, helpful=changed.helpful + votes["helpful"],
                                  harmful=changed.harmful + votes["harmful"])
                notes.append(f"# feedback {lesson.id}: +{votes['helpful']} helpful, "
                             f"+{votes['harmful']} harmful from the local tally; after merging, "
                             f"run uv run refactory playbook feedback {lesson.id} --clear")
            if changed != lesson:
                old = (root / path).read_text(encoding="utf-8")
                out += notes
                out.append(_diff(path, old, changed.to_json()))
        if add:
            draft = _draft(checkout, number, full, entries, parsed)
            path = f"{BANK_DIR}/{draft.id}.json"
            if (root / path).exists():
                out.append(f"# add: {path} already exists; edit it instead")
            else:
                out.append(f"# add {draft.id}: a draft from PR #{number}; write its claim and why "
                           "(it fails verify until you do), and keep only the anchors it is about")
                out.append(_diff(path, None, draft.to_json()))
    if not out:
        return f"# no lesson changes proposed for PR #{number} ({full[:12]})\n"
    return "".join(line if line.endswith("\n") else line + "\n" for line in out)
