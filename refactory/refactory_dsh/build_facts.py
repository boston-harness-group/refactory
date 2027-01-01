"""Optional facts a mode's build step may leave for the run's delivery and its ending: a
one-line summary of how the build was made, how the new tests did on the base when the
build step ran them there, and which approved tests a later attempt changed and a step put
back.

- ``build_summary`` (``summary_line``): one line, shown in the pull request's
  Verification section (``delivery``) and stamped at the top of the run's final report
  (``ending``). It lands where people and their agents read, so it is rendered as plain
  text whatever it holds: on one line, at most ``SUMMARY_CHARS`` characters, with what
  markdown or HTML would read as structure -- a link, an image, a heading, a tag, a code
  span or fence, an autolinked address -- escaped (``inert``).
- ``new_tests_on_base`` (``base_tests_line``): ``{"passed": int, "total": int, "by":
  str}``, the new tests' results on the base as the build step's own grading found them.
  It is taken only as a whole: counts that are non-negative integers with ``passed`` at
  most ``total``, and ``by`` one of ``BY``; anything else is ignored, and the delivery
  says what it says without it.
- ``approved_tests_restored`` (``restored_lines``): ``{"files": [...], "round": int,
  "restorations": [{"file", "round", "saved", "change", ..., "said"}, ...]}``, each
  approved test a later attempt changed or deleted and a step put back as approved (as
  team_design's ``hold_approved_tests`` leaves it); a restoration whose new tests the
  step moved to a new file names it (``moved_to``). Shown under the summary, in the pull
  request's Verification section and at the top of the run's final report, one line a
  restoration: its ``said``, or without one its ``file`` (and ``moved_to``). A file's path
  is named by a model (the design step's), so every line is rendered as the summary is
  (``inert``), and past ``RESTORED_SHOWN`` the rest are counted, not shown.

A run with none of the facts reads exactly as before. This module has one job: reading
the facts into the lines a person reads.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

#: The facts, by name.
BUILD_SUMMARY = "build_summary"
NEW_TESTS_ON_BASE = "new_tests_on_base"
APPROVED_TESTS_RESTORED = "approved_tests_restored"
#: The most characters of the summary a reader is shown.
SUMMARY_CHARS = 300
#: The most restorations a reader is shown one by one; the rest are counted.
RESTORED_SHOWN = 10
#: What the restoration lines are shown under, in the pull request and the ending.
RESTORED_HEADING = ("Approved tests restored (a later attempt changed them; each is "
                    "delivered as approved)")
#: Who may have run the new tests on the base (``new_tests_on_base``'s ``by``).
BY = frozenset({"the team's grader"})
#: What markdown reads as structure (a link or an image needs its brackets, a heading its
#: ``#``, a code span its backtick), escaped with a backslash.
_MARKDOWN = re.compile(r"([\\`*_\[\]#|~])")
_HTML = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}


def inert(text: str, most: int = SUMMARY_CHARS) -> str:
    """``text`` as plain text on one line: its whitespace collapsed, cut at ``most``
    characters with an ellipsis, then HTML and markdown escaped (see the module
    docstring)."""
    flat = " ".join(str(text).split())
    if len(flat) > most:
        flat = flat[:most - 1].rstrip() + "…"
    flat = "".join(_HTML.get(char, char) for char in flat)
    flat = _MARKDOWN.sub(r"\\\1", flat)
    # No address is autolinked: neither ``scheme://`` nor ``www.`` is left as it is.
    flat = flat.replace("://", "\\://")
    return re.sub(r"(?i)\b(www)\.", r"\1\\.", flat)


def summary_line(facts: Mapping[str, Any]) -> str:
    """The ``build_summary`` fact, rendered inert; empty when there is none."""
    value = facts.get(BUILD_SUMMARY)
    return inert(value) if isinstance(value, str) and value.strip() else ""


def base_tests_line(facts: Mapping[str, Any]) -> str:
    """``New tests on the base: <passed> of <total> passed (run by <by>).`` from the
    ``new_tests_on_base`` fact; empty when there is none or it is not well formed."""
    value = facts.get(NEW_TESTS_ON_BASE)
    if not isinstance(value, Mapping):
        return ""
    passed, total, by = value.get("passed"), value.get("total"), value.get("by")
    counts = [count for count in (passed, total)
              if isinstance(count, int) and not isinstance(count, bool) and count >= 0]
    if len(counts) != 2 or passed > total or by not in BY:
        return ""
    return f"New tests on the base: {passed} of {total} passed (run by {by})."


def restored_lines(facts: Mapping[str, Any]) -> list[str]:
    """One line for each approved test put back (``approved_tests_restored``'s
    ``restorations``): its ``said``, or without one its ``file`` and where its new tests
    were moved (``moved_to``), rendered inert; past ``RESTORED_SHOWN``, one line counting
    the rest. Empty when there is none, or the fact is not a record with a list of them."""
    value = facts.get(APPROVED_TESTS_RESTORED)
    entries = value.get("restorations") if isinstance(value, Mapping) else None
    if not isinstance(entries, list):
        return []
    lines = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        said, name, moved = entry.get("said"), entry.get("file"), entry.get("moved_to")
        if isinstance(said, str) and said.strip():
            lines.append(inert(said))
        elif isinstance(name, str) and name.strip():
            lines.append(inert(f"{name}: restored to the approved version"
                               + (f"; new tests moved to {moved}"
                                  if isinstance(moved, str) and moved.strip() else "")))
    if len(lines) > RESTORED_SHOWN:
        rest = len(lines) - RESTORED_SHOWN
        lines = [*lines[:RESTORED_SHOWN], f"and {rest} more, named in the run's facts.json"]
    return lines
