"""Small fix rounds (C51): a send-back whose every item is exact goes to the builder as a
short fix, resumed in its own session where the runtime can, and is re-reviewed narrowly.

Today's send-back reruns the whole loop: a fresh builder with the full prompt, the
self-check, every reviewer and the check, and both judges. A narrow round keeps what stays
binding -- the full check, which always runs -- and narrows the rest:

- **The builder** gets `FIX_PROMPT`: the items, the files they name, and how to stop. Its
  emit node is the same (the same workspace, ``.refactory/workspaces/emit``, which is also
  where DSH keeps the session), so on DSH it resumes its last session (`resumable`);
  elsewhere, or when there is no session to resume, a fresh session gets the same prompt.
- **The self-check** is the one the change since the last self-check selects; for a package
  only its structure, because the full package check runs beside the reviews right after.
- **The reviewers** re-review only the items they raised, against the fix diff
  (``git diff {{fix_base}}..HEAD``); the others, the verifier and the early asks judge get a
  one-line prompt and stop. **The judges** confirm those items, and anything new the fix
  diff breaks.

`classify` decides in code, from the structured items, never from a model's guess: a round
is narrow only when every item is exact (`exact`). A failed narrow round (anything sent
back again) is followed by a full one. The self-check's own fix-ups take `FIX_PROMPT` too,
with the failing tests as their items (owner decision, 2026-11-30): they spend no round.

The caps do not change: a narrow round is a send-back like any other (`design_ops._send_back`)
and counts in ``fix_rounds``, ``review_attempts`` and ``attempts_used``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

#: The kinds of judge item a narrow round may fix: a product defect, the check failing, a
#: weak test. An unbuilt ``ask`` (and any correction) is design-level by default.
EXACT_KINDS = ("defect", "check", "test")

#: The most items, and the most distinct files, a narrow round fixes.
MAX_ITEMS = 5
MAX_FILES = 3

#: Paths that are run documents or review output, never the attempt's own files.
RUN_DOCUMENTS = ("design.md", "brief.json", "strategy.json", "strategy-plan.json",
                 "design.json", "create.json", "changes.diff", "emit.txt")
RUN_FOLDERS = ("reviews/", "strategy/", "research/", ".refactory/")

#: The reviewers whose items a narrow round re-reviews, and the facts that carry each one's.
REVIEWERS = ("code_reviewer", "qa_director")
REVIEWER_FACT = {name: f"fix_for_{name}" for name in REVIEWERS}

#: The facts a send-back sets for the next round (`facts_for`, `cleared`): the round's
#: scope (``fix_round``, its items, files and base, each reviewer's items), and what the
#: builder fixes now (``fix_now``: the round's items, or a self-check's failures).
FACTS = ("fix_round", "fix_items", "fix_files", "fix_base", "fix_now", "resume_session_of",
         "prior_follow_ups", *REVIEWER_FACT.values())

#: The builder's node, whose session a fix resumes.
BUILDER = "emit"

_LINE = re.compile(r":\d+(?:-\d+)?$")


def site_file(where: str) -> str:
    """The file a ``where`` names: ``path:line`` (or ``path:line-line``) without the lines."""
    return _LINE.sub("", str(where or "").strip()).strip("`").strip()


def is_run_document(path: str) -> bool:
    """Whether ``path`` is a run document or review output, not a file of the attempt."""
    name = path.lstrip("./")
    return name in RUN_DOCUMENTS or name.startswith(RUN_FOLDERS)


def exact(item: dict[str, Any], root: Path | None) -> str:
    """Why ``item`` is not exact, or ``""`` when it is.

    Exact means: a named file of the attempt (it exists in the attempt's checkout ``root``
    and is not a run document or a probe), a stated problem, a kind a fix can settle
    (`EXACT_KINDS`), and no judge marking it ``"scope": "broad"``.
    """
    path = site_file(item.get("where", ""))
    if not path:
        return "it names no file"
    if is_run_document(path):
        return f"it names {path}, a run document, not a file of the attempt"
    if root is None or not (Path(root) / path).is_file():
        return f"it names {path}, which is not a file of the attempt"
    if not str(item.get("what") or "").strip():
        return "it states no problem"
    kind = str(item.get("kind") or "defect")
    if kind not in EXACT_KINDS:
        return f"it is an unbuilt {kind}, which is design-level"
    if str(item.get("scope") or "").strip().lower() == "broad":
        return "a judge marked it broad"
    return ""


def classify(items: Iterable[dict[str, Any]], root: Path | None, *,
             others: Iterable[str] = (), after_narrow: bool = False) -> tuple[bool, str]:
    """``(narrow, why)``: whether a send-back of ``items`` may be a narrow round.

    ``others`` are what else the send-back carries that is not a structured item (a stale
    review, input damage, a correction, a correction given late): any of them makes it a
    full round. ``after_narrow`` says the round being sent back was narrow itself: a failed
    narrow round is followed by a full one.
    """
    items = list(items)
    others = [line for line in others if line]
    if after_narrow:
        return False, "the last round was a fix round and it was sent back again"
    if others:
        return False, f"it also carries {len(others)} item(s) that are not a judge's exact finding"
    if not items:
        return False, "it names no item"
    if len(items) > MAX_ITEMS:
        return False, f"{len(items)} items, more than {MAX_ITEMS}"
    for item in items:
        why = exact(item, root)
        if why:
            return False, f"{item.get('where') or item.get('what')}: {why}"
    files = {site_file(item["where"]) for item in items}
    if len(files) > MAX_FILES:
        return False, f"{len(files)} files, more than {MAX_FILES}"
    return True, f"{len(items)} exact item(s) in {len(files)} file(s)"


def item_line(item: dict[str, Any]) -> str:
    """One item as the fix prompt lists it."""
    from refactory_dsh import judges

    return f"- {judges.must_fix_line(item)}"


def facts_for(items: list[dict[str, Any]], *, base: str) -> dict[str, str]:
    """The facts a narrow send-back sets: the round, its items, its files, the commit it
    fixes, and each reviewer's own items (a reviewer that raised none gets ``""``)."""
    by_reviewer = {name: [item for item in items if _raised_by(item, name)] for name in REVIEWERS}
    lines = "\n".join(item_line(item) for item in items)
    return {
        "fix_round": "review",
        "fix_items": lines,
        "fix_now": lines,
        "resume_session_of": BUILDER,
        "fix_files": ", ".join(sorted({site_file(item["where"]) for item in items})),
        "fix_base": base,
        **{REVIEWER_FACT[name]: "\n".join(item_line(item) for item in found)
           for name, found in by_reviewer.items()},
    }


#: The most of a self-check's output the builder's fix prompt carries.
SELF_CHECK_CHARS = 4000


def self_check_facts(lines: list[str]) -> dict[str, str]:
    """The facts a self-check fix-up sets: what the builder fixes now, and nothing about
    the review round it is in, which keeps its own scope."""
    text = "\n".join(lines).strip()
    if len(text) > SELF_CHECK_CHARS:
        text = text[:SELF_CHECK_CHARS].rstrip() + "\n… (the rest is in check.txt in the run directory)"
    return {"fix_now": text, "resume_session_of": BUILDER}


def cleared(*, resume: bool = False) -> dict[str, str]:
    """The facts of a full round: nothing narrowed.

    With ``resume=True`` (a send-back), the builder's session is resumed so it
    sees its prior context and does not repeat the same mistake. Without it
    (a proceed at the end of a successful run), everything is cleared.
    """
    facts = {name: "" for name in FACTS}
    if resume:
        facts["resume_session_of"] = BUILDER
    return facts


#: Which review file each reviewer writes, as an item's ``source`` may name it.
_SOURCES = {"code_reviewer": ("code_reviewer", "code-review", "code reviewer", "health_checker",
                              "health-check", "health checker"),
            "qa_director": ("qa_director", "reviews/qa.md", "qa director", "qa")}


def _raised_by(item: dict[str, Any], reviewer: str) -> bool:
    source = str(item.get("source") or "").strip().lower()
    return any(source == name or (len(name) > 2 and name in source)
               for name in _SOURCES[reviewer])


# ── the builder's fix prompt ─────────────────────────────────────────────────────

#: Which tests a builder runs (design's and create's): narrow, as remote-factory's.
TEST_SCOPE = (
    "Run only the tests of the code you touched (its modules' test files) and your new "
    "tests: no wider sweeps, no revert-and-rerun proofs. Later checks run those.\n"
)

#: What marks the builder's fix prompt among a run's prompts.
FIX_MARK = "Fix only what is listed below"

FIX_PROMPT = (
    "## A fix to the attempt you built\n"
    + FIX_MARK + " in the package or change `{{name}}`, in your workspace (a prepared "
    "clone of the last attempt; its path is in the execution block above). Brief, for "
    "context: {{brief}}\n\n"
    "## What to fix\n{{fix_now}}\n\n"
    "Change the files these name{% if fix_files %} ({{fix_files}}){% endif %}, and others "
    "only where a fix needs it. Do "
    "not rework the design or rewrite files: targeted edits only. `design.md` in the run "
    "directory has the approved design if an item needs it.\n"
    "{how_to_check}"
    "Then stop: the workspace's diff is "
    "your answer, and the run's check and the reviews of these items follow. Return a short "
    "completion message naming what you changed for each item; if you changed an existing "
    "test's assertions, end it with one line: `Updated tests: <test id> (follows <the ask or "
    "correction>)`.\n"
)


#: How the builder checks its fix before it stops, by the loop's acceptance kind: the
#: self-check's own selection for a test check (with how long it took, when a self-check
#: measured it), the package's structure check for a package.
HOW_TO_CHECK = {
    "tests": (TEST_SCOPE
              + "{% if builder_tests %}{{builder_tests}}{% endif %}\n"),
    "package": ("Before you stop, run `refactory-package-check` in your workspace and fix "
                "what it reports.\n"),
}


def emit_template(full: str, acceptance: str = "tests") -> str:
    """The builder's prompt: `FIX_PROMPT` while a fix is pending, the full one otherwise."""
    fix = FIX_PROMPT.replace("{how_to_check}", HOW_TO_CHECK[acceptance])
    return "{% if fix_now %}" + fix + "{% else %}" + full + "{% endif %}"


# ── a reviewer's prompt in a narrow round ────────────────────────────────────────

#: Where the fix's own diff is: every fix slot sits inside its own ``{% if %}``, so the
#: graph's check (V15) asks no upstream step to produce it on a path with no fix.
FIX_DIFF = ("{% if fix_base %}(`git diff {{fix_base}}..HEAD` at the artifact path)"
            "{% else %}(the last commit at the artifact path){% endif %}")


def reviewer_template(name: str, full: str, writes: str, fix_extra: str = "") -> str:
    """A reviewer's prompt: in a narrow round, its own items against the fix diff, or one
    line saying it has none; the full review otherwise. ``fix_extra`` is included in the
    fix-round prompt before the items (the QA director's live-run requirement)."""
    fact = REVIEWER_FACT[name]
    return (
        "{% if fix_round %}"
        "{% if " + fact + " %}"
        "## A fix round: re-review only these\n"
        "Artifact directory (absolute): {{artifact}}\n"
        "The builder fixed what you found last round, listed below. Read the fix diff "
        + FIX_DIFF + " and the files it touches. For "
        "each item, say whether it is fixed, with the command or path:line that shows it; "
        "anything the fix diff breaks is a new finding. Your last report's other findings "
        "stand as they were.\n\n"
        + fix_extra +
        "## Your items\n{{" + fact + "}}\n\n"
        "Write `" + writes + "` with each item's result. An item not fixed, or a new "
        "defect, is written as BLOCKING: <path>: <description>.\n"
        "{% else %}"
        "A fix round: no finding of yours was being fixed. Write `" + writes + "` with the "
        "one line `No finding of mine was fixed this round.` and stop.\n"
        "{% endif %}"
        "{% else %}" + full + "{% endif %}"
    )


def idle_template(full: str, writes: str, line: str, who: str = "") -> str:
    """A step that has nothing to do in a narrow round (the verifier, the early asks
    judge): it writes ``line`` to ``writes`` and stops. ``who`` is the line that says which
    step it is, kept so its prompt is still recognisably that step's."""
    return ("{% if fix_round %}" + (who + "\n" if who else "") + "A fix round: nothing for "
            "you to do. Write `" + writes + "` holding " + line + " and stop.\n{% else %}"
            + full + "{% endif %}")


# ── the judges' prompts in a narrow round ────────────────────────────────────────

JUDGE_FIX_NOTE = (
    "{% if fix_round %}"
    "\n## A fix round\n"
    "This attempt fixes only the items below, sent back last round; the rest of the change "
    "was judged then. Confirm each item from the fix diff " + FIX_DIFF + ", the re-reviews "
    "and the check: an item not fixed is must_fix, and so is anything the fix diff breaks. "
    "Do not judge the rest of the change again; list the person's corrections as before, "
    "met unless the fix diff touches what builds them.\n"
    "{% if fix_items %}{{fix_items}}\n{% endif %}"
    "{% endif %}"
    "{% if prior_follow_ups %}\n## Prior follow-ups\n"
    "These follow-ups were listed on the PR after the last round. If the fix resolved any, "
    "list their ids in `fixed_follow_ups`; leave the rest alone.\n"
    "{{prior_follow_ups}}\n{% endif %}"
)


# ── resuming the builder's session ───────────────────────────────────────────────
# Done by the runtime's own dispatch, both runtimes alike (`workers.resumable`): a pending
# fix names the builder in `workers.RESUME_FACT`, and a full round clears it.
