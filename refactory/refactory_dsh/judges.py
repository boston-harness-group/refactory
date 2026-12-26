"""Judge nodes: a model call that writes a structured verdict, and the reader its gate uses.

A judge reads prose -- the reviews, the evidence map, the correction audit -- and
answers in JSON. The gate after it reads that JSON with ``json.loads`` and never scans
prose for markers, so a review that quotes a finding's format, or a line such as
"-> 1 finding", cannot decide anything. The gate is an ordinary Python node: the walker
calls it in-process and the spine runs it as ``python -m refactory_dsh.run``, so both
runtimes take the same decision from the same file, and a scripted model drives it in
tests.

Design mode has one judge (``refactory_dsh.design``): ``overwatch``, which reads all
reviews (C62). Its read gate rereads an unreadable verdict or one that leaves a core
finding unaccounted for (``design_ops.read_overwatch``), and ``design_ops.gate_judges``
decides from its verdict.

What holds a change back is remote-factory design-v2's rule: an ask or approved
correction that was not built, the check failing, or a product defect at any severity.
Each must-fix item carries its ``kind`` (``ask``, ``check``, ``defect``, ``test``,
``docs`` or ``style``), its ``severity`` and what it ``breaks``. An item the judge itself
labels ``test``, ``docs`` or ``style`` is a follow-up whatever its severity (`blocks`).
A correction the person gave and the overwatch finds unmet always sends the change back.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from refactory_dsh import agent_json

#: What the QA judge writes, and the verdicts it may give.
QA_JUDGE = "qa-judge.json"
QA_VERDICTS = ("proceed", "redo")

#: What the overwatch writes in design mode, and the verdicts it may give.
OVERWATCH_VERDICT = "overwatch-verdict.json"
OVERWATCH_VERDICTS = ("pass", "redo")

#: How a judge says a tool or credential it needs is missing: the run stops for a
#: person instead of sending the builder a defect it cannot fix.
UNAVAILABLE = "UNAVAILABLE:"

#: A line of a judge's file that starts with the marker: when the file holds no readable
#: verdict, the run stops, as create's overwatch gate stops on one. A JSON string cannot
#: hold a raw line break, so no line of a JSON verdict starts with it; only prose around
#: or instead of the JSON can.
UNAVAILABLE_LINE = re.compile(r"(?im)^\s*UNAVAILABLE:.*$")

#: The text refactory's own runner writes when an agent's shell cannot run a mode (X29):
#: its refusal (`workspace.TOOL_SHELL_REFUSAL` and the line for any other shell), or,
#: before it, the profile error a shell without a profile printed ("ProfileError: the DSH
#: profile 'graph' does not exist at ..."). Not the reason alone ("the DSH profile 'graph'
#: does not exist at ... This is machine setup ...", `dsh_profile.NOT_A_RUNS_FIX`): a
#: run's own machine-setup problem still stops the run. Only these mark an
#: ``UNAVAILABLE:`` as the runner's: the run itself has the model and runs QA's cases
#: (`qa_cases`), so it never stops the run (d1_g1_1209_1710 halted on one) and is said as
#: "QA's live run did not happen". Anything else, a 401 or a crash included, is not.
RUNNER_UNAVAILABLE = re.compile(
    r"ProfileError: the DSH profile|This shell cannot run a mode: it has no model")

#: A judge's ``UNAVAILABLE:`` must-fix item that is about a live run of the built mode
#: (QA's, `qa_cases`, or one it tried): the mode failed there, which the builder can fix,
#: so it goes back as a must-fix item rather than stopping the run.
LIVE_RUN = re.compile(r"qa-live-runs|QA(?:'s)? (?:live )?(?:case|run)|live run|"
                      r"refactory run\b|sandbox\.smoke", re.IGNORECASE)

#: How a runner ``UNAVAILABLE:`` is recorded instead of stopping the run.
LIVE_RUN_DID_NOT_HAPPEN = "QA's live run did not happen"


def runner_unavailable(text: str) -> bool:
    """Whether ``text`` holds the text refactory's own runner writes when a shell cannot
    run a mode (`RUNNER_UNAVAILABLE`)."""
    return bool(RUNNER_UNAVAILABLE.search(text or ""))


def stopping_unavailable(text: str) -> str:
    """The first ``UNAVAILABLE:`` line of ``text`` that stops the run: any but one holding
    the runner's own text (`runner_unavailable`); "" when none."""
    for line in UNAVAILABLE_LINE.finditer(text or ""):
        if not runner_unavailable(line[0]):
            return line[0].strip()
    return ""


def runner_unavailable_lines(text: str) -> list[str]:
    """Every ``UNAVAILABLE:`` line of ``text`` that names refactory's own runner."""
    return [line[0].strip() for line in UNAVAILABLE_LINE.finditer(text or "")
            if runner_unavailable(line[0])]

#: The severities a must-fix item may carry.
SEVERITIES = ("critical", "high", "medium", "low")

#: What a must-fix item may break.
BREAKS = ("ask", "correction", "health", "none")

#: What a must-fix item is. ``ask``, ``check`` and ``defect`` block; ``test``, ``docs``
#: and ``style`` are follow-ups whatever their severity.
KINDS = ("ask", "check", "defect", "test", "docs", "style")
FOLLOW_UP_KINDS = ("test", "docs", "style")


#: The fields of a dismissed finding (`Judgment.dismissed`). ``not_a_finding`` marks a line
#: the judge says is not a real finding; ``rerun`` is the check re-ran and what it showed.
DISMISSED_KEYS = ("finding_id", "source", "finding", "why", "probe", "conflicts_with", "rerun",
                  "demoted_to", "not_a_finding")

_ITEM_RE = re.compile(r"^(\s*)(\d+[.)]\s|[-*+]\s)")
_FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})")


def _is_fence(line: str) -> bool:
    return bool(_FENCE_RE.match(line))


def _is_heading(text: str) -> bool:
    """A short line ending in ':' is a heading (dropped, not kept as an item)."""
    s = text.strip()
    return bool(s) and s.endswith(":") and "\n" not in s


def starts_with_marker(text: str) -> bool:
    """Whether ``text`` starts with a list marker (numbered or bulleted)."""
    first = text.split("\n", 1)[0] if text else ""
    return bool(_ITEM_RE.match(first))


def split_correction_items(text: str) -> list[str]:
    """Split a correction note into items by numbered/bulleted lines.

    The first marker line's indentation is the top level; deeper markers stay
    inside their parent.  Requires at least two top-level markers to split.
    A non-heading lead-in before the first marker is kept as its own item so
    the gate still checks it.  Trailing text after the last top-level item
    that is separated by a blank line is kept as its own item.
    Lines inside fenced code blocks (``` or ~~~) are never treated as markers.
    """
    lines = text.splitlines()
    # Count markers at each indent level; pick the leftmost with ≥2.
    indent_counts: dict[str, int] = {}
    in_fence = False
    for line in lines:
        if _is_fence(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _ITEM_RE.match(line)
        if m:
            indent_counts[m.group(1)] = indent_counts.get(m.group(1), 0) + 1
    candidates = [(indent, count) for indent, count in indent_counts.items() if count >= 2]
    if not candidates:
        return [text]
    top_indent = min(candidates, key=lambda x: len(x[0]))[0]
    top_count = indent_counts[top_indent]
    if top_count < 2:
        return [text]
    assert top_indent is not None
    items: list[str] = []
    preamble: list[str] = []
    current: list[str] = []
    in_fence = False
    seen_top = False
    for line in lines:
        if _is_fence(line):
            in_fence = not in_fence
        m = _ITEM_RE.match(line) if not in_fence else None
        is_top = m is not None and m.group(1) == top_indent
        if is_top:
            if current:
                items.append("\n".join(current).strip())
            current = [line]
            seen_top = True
        elif not seen_top:
            preamble.append(line)
        else:
            current.append(line)
    if current:
        items.append("\n".join(current).strip())
    # Separate trailing non-list text from the last item: text after a blank
    # line that is not a marker or indented continuation belongs at note level.
    if items:
        last_lines = items[-1].split("\n")
        trail_start: int | None = None
        had_blank = False
        fence = False
        for i, ln in enumerate(last_lines):
            if _is_fence(ln):
                fence = not fence
            if fence:
                had_blank = False
                continue
            if not ln.strip():
                had_blank = True
                continue
            if had_blank and i > 0 and not _ITEM_RE.match(ln):
                trail_start = i
                # Walk back to include the blank line(s) as separator.
                while trail_start > 0 and not last_lines[trail_start - 1].strip():
                    trail_start -= 1
                break
            had_blank = False
        if trail_start is not None and trail_start > 0:
            main_part = "\n".join(last_lines[:trail_start]).strip()
            trail_part = "\n".join(last_lines[trail_start:]).strip()
            if main_part and trail_part:
                items[-1] = main_part
                items.append(trail_part)
    # Prepend non-heading preamble as its own item.
    preamble_text = "\n".join(preamble).strip()
    if preamble_text and not _is_heading(preamble_text):
        items.insert(0, preamble_text)
    return items if items else [text]


class Unreadable(ValueError):
    """The judge's file is missing, is not one JSON object, or is not a verdict."""


def blocks(item: dict[str, str]) -> bool:
    """Whether a must-fix item holds the change back.

    Never when the judge labels it ``test``, ``docs`` or ``style`` (a weak assertion or a
    missing edge-case test is a follow-up, even when it touches a correction). Always when
    it is an unbuilt ``ask`` or a failing ``check``. A product ``defect`` blocks at any
    severity: a reproduced failure is never a follow-up. A missing ``kind`` is a defect.

    A weakened existing test is deliberately NOT blocking. The detector that finds one
    cannot tell a loosened assertion from an expected value updated to match a
    behaviour the brief asked for, so blocking on it sent back legitimate builds.
    It reports; a person judges. See the follow-up for the detector's redesign."""
    kind = item.get("kind") or "defect"
    if kind in FOLLOW_UP_KINDS:
        return False
    return True


@dataclass(frozen=True)
class Judgment:
    """A judge's verdict, as its gate reads it."""

    verdict: str
    #: Each item: ``source``, ``where``, ``what``, ``why``, ``kind``, ``severity``, ``breaks``.
    must_fix: tuple[dict[str, str], ...] = ()
    follow_ups: tuple[str, ...] = ()
    #: Ids of prior-round follow-ups the judge says the fix resolved.
    fixed_follow_ups: tuple[str, ...] = ()
    #: Findings the judge set aside: ``source``, ``finding``, ``why``; a failing probe it
    #: sets aside also names its ``probe`` file and the brief ask it ``conflicts_with``.
    dismissed: tuple[dict[str, str], ...] = ()
    #: The overwatch's account of each gate correction: ``id``, ``met``, ``evidence``.
    corrections: tuple[dict[str, Any], ...] = field(default=())

    @property
    def blocking(self) -> list[dict[str, str]]:
        """The must-fix items that hold the change back (`blocks`)."""
        return [item for item in self.must_fix if blocks(item)]

    @property
    def unmet(self) -> list[dict[str, Any]]:
        """The corrections the judge says are not met."""
        return [item for item in self.corrections if item.get("met") is False]

    @property
    def unjudged(self) -> list[dict[str, Any]]:
        """The corrections the judge lists without saying whether they are met."""
        return [item for item in self.corrections if item.get("met") is None]


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return json.dumps(value, sort_keys=True)


def _record(value: Any, keys: tuple[str, ...], main: str) -> dict[str, str]:
    """One list entry as a dict of strings; a bare string is its ``main`` field."""
    if isinstance(value, dict):
        return {key: _text(value.get(key)) for key in keys}
    return {key: (_text(value) if key == main else "") for key in keys}


def _must_fix(value: Any) -> dict[str, str]:
    """A must-fix item. A severity it does not give, or one it misspells, is high, and
    a kind it does not give, or one it misspells, is a defect: a missing label never lets a
    defect through. What it breaks defaults to nothing."""
    item = _record(value, ("finding_id", "source", "where", "what", "why", "kind", "severity",
                           "breaks"), "what")
    kind = item["kind"].lower()
    item["kind"] = kind if kind in KINDS else "defect"
    severity = item["severity"].lower()
    item["severity"] = severity if severity in SEVERITIES else "high"
    breaks = item["breaks"].lower()
    item["breaks"] = breaks if breaks in BREAKS else ("none" if not breaks else breaks)
    return item


def _follow_up(value: Any) -> str:
    if isinstance(value, dict):
        parts = [_text(value.get(key)) for key in ("what", "where", "why", "finding")]
        return " — ".join(part for part in parts if part) or _text(value)
    return _text(value)


def _met(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "yes", "met"):
        return True
    if isinstance(value, str) and value.strip().lower() in ("false", "no", "unmet", "not met"):
        return False
    return None


#: Every top-level JSON object in a reply: the one shared scanner (`agent_json`).
_objects = agent_json.objects


def parse(text: str, verdicts: tuple[str, ...], *, name: str = "the judge's file") -> Judgment:
    """Read a judge's JSON verdict, or raise :class:`Unreadable` saying why.

    The file's only JSON content must be one JSON object: on its own, in a code fence,
    or among prose. Two or more objects are unreadable, because which is the verdict
    would be a guess. A ``redo`` must name what to fix (a ``must_fix`` item, or for the
    overwatch a correction it found unmet or could not judge): a redo with nothing in it
    gives the builder nothing to do.
    """
    if not text.strip():
        raise Unreadable(f"{name} is empty")
    objects = _objects(text)
    if not objects:
        raise Unreadable(f"{name} holds no JSON object")
    if len(objects) > 1:
        raise Unreadable(f"{name} holds {len(objects)} JSON objects; it must hold exactly one")
    data = objects[0]
    verdict = data.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().lower() not in verdicts:
        raise Unreadable(f"{name} has verdict {verdict!r}; expected one of {', '.join(verdicts)}")
    lists = {}
    for key in ("must_fix", "follow_ups", "dismissed", "corrections"):
        value = data.get(key, [])
        if value is None:
            value = []
        if not isinstance(value, list):
            raise Unreadable(f"{name}: {key} is not a list")
        lists[key] = value
    corrections = []
    for item in lists["corrections"]:
        if not isinstance(item, dict):
            raise Unreadable(f"{name}: each corrections entry must be an object")
        met = _met(item.get("met"))
        ev = _text(item.get("evidence"))
        if met is True and not ev:
            met = None
        corrections.append({"id": _text(item.get("id")), "met": met, "evidence": ev})
    raw_fixed = data.get("fixed_follow_ups", [])
    if not isinstance(raw_fixed, list):
        raw_fixed = []
    judgment = Judgment(
        verdict=verdict.strip().lower(),
        must_fix=tuple(_must_fix(item) for item in lists["must_fix"]),
        follow_ups=tuple(text for text in (_follow_up(item) for item in lists["follow_ups"]) if text),
        fixed_follow_ups=tuple(s for s in (str(x).strip() for x in raw_fixed) if s),
        dismissed=tuple(_record(item, DISMISSED_KEYS, "finding") for item in lists["dismissed"]),
        corrections=tuple(corrections),
    )
    if (judgment.verdict == "redo" and not judgment.must_fix and not judgment.unmet
            and not judgment.unjudged):
        raise Unreadable(f"{name} says redo but names nothing to fix")
    return judgment


def read(ctx: Any, name: str, verdicts: tuple[str, ...]) -> Judgment:
    """The judgment in the run directory's ``name``; :class:`Unreadable` when there is none."""
    return parse(text_of(ctx, name), verdicts, name=name)


def text_of(ctx: Any, name: str) -> str:
    """A judge's file as text; :class:`Unreadable` when it is missing or not text."""
    if not ctx.exists(name):
        raise Unreadable(f"{name} was not written")
    try:
        return ctx.read_text(name)
    except (OSError, UnicodeDecodeError) as exc:
        raise Unreadable(f"{name} could not be read ({exc})") from None


def excerpt(ctx: Any, name: str, limit: int = 300) -> str:
    """The start of a judge's file on one line, for a note that says it was unreadable."""
    try:
        text = " ".join(ctx.read_text(name).split()) if ctx.exists(name) else ""
    except (OSError, UnicodeDecodeError):
        return ""
    return text if len(text) <= limit else text[:limit] + "…"


def unavailable(judgment: Judgment) -> str:
    """The first must-fix item saying a dependency is unavailable, or ``""``. One holding
    the runner's own text (`runner_unavailable`), or about a live run of the built mode
    (`LIVE_RUN`: the mode failed there), is not a stop: it stays a must-fix item, and goes
    back to the builder like any other."""
    for item in judgment.must_fix:
        what = item.get("what", "")
        if what.startswith(UNAVAILABLE) and not runner_unavailable(what) \
                and not LIVE_RUN.search(what):
            return item["what"]
    return ""


def sets_aside(item: dict[str, Any]) -> bool:
    """Whether a ``dismissed`` entry sets its finding aside: the judge says it is not a real
    finding (``not_a_finding`` true) and names the check it re-ran (``rerun``), and it is
    not a demotion (``demoted_to``). A re-run alone does not: a judge that reproduces a
    failure and calls it model behaviour has re-run something too."""
    return (_met(item.get("not_a_finding")) is True
            and bool(str(item.get("rerun") or "").strip())
            and not item.get("demoted_to"))


def finding_ids(item: dict[str, Any]) -> set[str]:
    """The findings a must-fix item or a ``dismissed`` entry answers: every id its
    ``finding_id`` names, written as one text or as a JSON list. One defect two reviews
    reported is one item with both ids."""
    return {part for part in re.split(r"""[\s,;/&+\[\]"']+|\band\b""",
                                      str(item.get("finding_id") or "")) if part}


def unaccounted(judgment: Judgment, ids: list[str]) -> list[str]:
    """The finding ids (``ids``, `design_ops.design_findings`) the verdict does not account
    for (C62): a finding is accounted for when a must-fix item names it (``finding_id``,
    `finding_ids`) and blocks (`blocks`), or a ``dismissed`` entry names it and sets it
    aside (`sets_aside`: not a finding, with the check the judge re-ran). A demotion agrees
    the finding is real and lowers it — it never accounts for a core finding. A
    ``dismissed`` entry that says its finding is a copy of one the verdict keeps -- its
    ``why`` names that finding's id -- accounts for the copy: the defect goes back once.

    A receipt finding (``L*``, ``S*``, ``E*``) cannot be set aside: the platform's own
    receipt is evidence the judge cannot override.  An ``S*`` finding may be demoted
    (non-blocking must_fix with any follow-up kind): visible in Known Issues, never
    silent.  ``P*`` (platform case) stays dismissable: the judge may re-run the platform
    case itself (`test_a_platform_case_failed_once_on_the_commit_goes_to_the_judge`)."""
    def named(items: list[dict[str, Any]], counts: Any) -> set[str]:
        return set().union(*(finding_ids(item) for item in items if counts(item)))

    kept = named(judgment.must_fix, blocks)
    set_aside = named(judgment.dismissed, lambda item: sets_aside(item) or kept & set(
        re.findall(r"\b[A-Z]+\d+\b", str(item.get("why") or ""))))
    receipt_ids = {fid for fid in ids if fid[:1] in ("L", "S", "E")}
    demoted_smoke = named(judgment.must_fix, lambda item: not blocks(item)) & {
        fid for fid in ids if fid[:1] == "S"}
    return [key for key in ids if key not in kept | (set_aside - receipt_ids) | demoted_smoke]


def must_fix_line(item: dict[str, str]) -> str:
    """One must-fix item as a line of feedback: where, what, and why it matters."""
    head = f"[{item['source']}] " if item.get("source") else ""
    where = f"{item['where']}: " if item.get("where") else ""
    label = [item.get("kind", "") if item.get("kind") not in ("", "defect", None) else "",
             item.get("severity", "")]
    if item.get("breaks") not in ("", "none", None):
        label.append(f"breaks {item['breaks']}")
    tag = f" ({', '.join(part for part in label if part)})" if any(label) else ""
    why = f" (why: {item['why']})" if item.get("why") else ""
    return f"{head}{where}{item.get('what', '')}{why}{tag}".strip()


def correction_line(item: dict[str, Any]) -> str:
    """One correction as the overwatch judged it, with its evidence."""
    met = {True: "met", False: "NOT met", None: "not judged"}[item.get("met")]
    evidence = f" — {item['evidence']}" if item.get("evidence") else ""
    text = f" ({item['item_text']})" if item.get("item_text") else ""
    return f"{item.get('id') or '(no id)'}{text}: {met}{evidence}"


def feedback(judgment: Judgment, judge: str, *, passed: bool = False) -> str:
    """What the builder is told when ``judge`` sends the change back.

    The must-fix items, each with where, why and severity; every correction the judge
    found unmet or could not judge, with its evidence; then the follow-ups, which the
    builder may fix if it is cheap and the pull request lists otherwise. ``passed`` is a
    pass the gate turned into a redo because it leaves a correction unmet.
    """
    lines = [f"The {judge} passed the change but found corrections the person gave not met. "
             "Fix each of these:" if passed else
             f"The {judge} sent the change back. Fix each of these:"]
    lines += [f"- {must_fix_line(item)}" for item in (judgment.must_fix if not passed else ())]
    lines += [f"- correction {correction_line(item)}" for item in judgment.unmet]
    lines += [f"- correction {correction_line(item)}" for item in
              (judgment.unjudged if not passed else ())]
    leftovers = [*judgment.follow_ups,
                 *(must_fix_line(item) for item in (judgment.must_fix if passed else ()))]
    if leftovers:
        lines.append("Follow-ups (fix them only if it is cheap; otherwise the pull request "
                     "lists them):")
        lines += [f"- {item}" for item in leftovers]
    return "\n".join(lines)
