"""What a session of the agentic proposer is told of the sessions before it.

Two kinds of thing, kept apart:

- **Facts**, from the run's own records: per earlier session its parent, how it ended,
  each try it ran (the edits applied, and per train item pass or fail and the score,
  beside the parent's), the submitted one and the ones it dropped alike, the change it
  submitted, and what the run made of that change (`structure_memory.structural_entries`:
  refused and why, or the candidate, its trial, how it is kept, its val score and its
  effect per item against its parent, val items under the run's opaque keys).
- **Notes**: what that session wrote in its submission's ``learned`` field. They are its
  opinion, can be wrong, and are always shown as such.

`session_entries` reads them from a run folder (``proposer/sessions/<n>/``, as
`optim.agentic` keeps each session), the running run's or an earlier run's
(``memory_from``); `write` lays them out in a workspace: one short summary
(`SUMMARY`, at most `SUMMARY_CHARS` characters, newest first) and a folder per session
(`FOLDER`) with its facts, its notes and its tries' item records (within `RECORD_BYTES`
each and `RECORDS_BYTES` in all).

**An earlier run is carried whole or not at all** (`seen_items`): its sessions saw its
train items, and their notes are free text, so when any item they could see is not a
train item of the reading run (a val or test item here, or one it does not know), or
what they saw cannot be read, none of that run's sessions is carried, and that is said.

**Text an agent wrote never reads as the run's.** Wherever a file here is read as text,
a string that came from an agent (an edit's names, a refusal that quotes one, a
session's notes) is escaped onto one line (`one_line`), and notes are quoted.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Collection, Mapping, Sequence

#: The summary of the earlier sessions in a workspace, and the folder of their details.
SUMMARY = "earlier.md"
FOLDER = "earlier"
#: The most characters the summary holds: older sessions are left to their folders.
SUMMARY_CHARS = 6000
#: The submission field for a session's own words, and the most characters kept of it.
LEARNED = "learned"
LEARNED_CHARS = 1200
#: The parent's score on each train item, kept with a session for its tries' rows.
PARENT_ITEMS = "parent_items.json"
#: The most bytes of one copied item record of a try, and of all of them in a workspace:
#: a record over either is named in `OMITTED`, never cut.
RECORD_BYTES = 200_000
RECORDS_BYTES = 2_000_000
OMITTED = "omitted.json"

_SESSIONS = Path("proposer") / "sessions"


def learned_text(raw: Any) -> str:
    """The ``learned`` field of a submission (``raw``, the file's JSON) as it is kept:
    text only, at most `LEARNED_CHARS` characters; empty when there is none."""
    said = raw.get(LEARNED) if isinstance(raw, Mapping) else None
    said = said.strip() if isinstance(said, str) else ""
    return said if len(said) <= LEARNED_CHARS else said[:LEARNED_CHARS].rstrip() + " [cut]"


def one_line(text: Any) -> str:
    """``text`` on one line: a line break, or any other character that ends or hides a
    line, is shown escaped (``\\n``), so nothing in it starts a line of its own."""
    return "".join(char if char.isprintable() else
                   char.encode("unicode_escape").decode("ascii") for char in str(text))


def quoted(text: Any) -> str:
    """``text`` as one quoted line: where an agent's own words are shown."""
    return '"' + one_line(str(text).replace("\\", "\\\\").replace('"', '\\"')) + '"'


def seen_items(run: Path) -> set[str] | None:
    """Every item the sessions of the run folder ``run`` could see, or ``None`` when
    its records do not establish that.

    They establish it in one of two ways: the run kept its split (``parts.json`` with a
    train list: what every session of it was given), or every kept session has its own
    list of the items its workspace held (`PARENT_ITEMS`, written with each session).
    Anything less (a journal's tries or train records alone) names some items a
    session saw, never all of them, so it establishes nothing: ``None``. Where it is
    established, every other item the records name is added (the journal's train
    records and tries, the sessions' tries)."""
    run = Path(run)
    seen: set[str] = set()
    parts = _read(run / "parts.json")
    split = isinstance(parts, dict) and isinstance(parts.get("train"), list)
    if split:
        seen.update(str(item) for item in parts["train"])
    sessions = [folder for folder in (run / _SESSIONS).glob("*")
                if (folder / "session.json").is_file()] if (run / _SESSIONS).is_dir() else []
    listed = [_read(folder / PARENT_ITEMS) for folder in sessions]
    if not split and not (sessions and all(isinstance(held, dict) and held for held in listed)):
        return None
    try:
        lines = (run / "journal.jsonl").read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("event") == "train_records":
            seen.update(str(record.get("id")) for record in event.get("records") or ()
                        if isinstance(record, dict))
        elif event.get("event") == "try":
            seen.update(str(item) for item in event.get("items") or ())
    for folder in (run / _SESSIONS).glob("*") if (run / _SESSIONS).is_dir() else ():
        held = _read(folder / PARENT_ITEMS)
        if isinstance(held, dict):
            seen.update(str(item) for item in held)
        for path in folder.glob("tries/*/summary.json"):
            summary = _read(path)
            if isinstance(summary, dict):
                seen.update(str(row.get("id")) for row in summary.get("items") or ()
                            if isinstance(row, dict))
    return seen or None


def not_carried(run: Path, train: Collection[str]) -> str:
    """Why none of the sessions of the earlier run ``run`` is carried into a run whose
    train part is ``train``, or "" when they are (module docstring), or when it kept no
    session at all: there is nothing of it to carry."""
    root = Path(run) / _SESSIONS
    if not (root.is_dir() and any(root.glob("*/session.json"))):
        return ""
    seen = seen_items(run)
    if seen is None:
        return "which items its sessions could see cannot be read from its folder"
    outside = len(seen - set(train))
    return (f"{outside} of the {len(seen)} item(s) its sessions could see are not training "
            "items of this run" if outside else "")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _key(edits: Any) -> str:
    return json.dumps(list(edits or ()), sort_keys=True, default=str)


def session_entries(run: Path, results: Sequence[Mapping[str, Any]],
                    train: Collection[str], *, label: str = "") -> list[dict[str, Any]]:
    """One entry per finished session kept under the run folder ``run``, oldest first.

    ``results`` are that run's changes (`structural_entries` with ``every``), in the
    run's order: a session's submission is matched to the first one not yet matched
    that has the same edits. ``train`` is the reading run's train part: a try's row is
    shown for those items only, the rest counted (``other_items``). ``label`` names an
    earlier run (its folder); empty for the running one."""
    root = Path(run) / _SESSIONS
    numbers = sorted(int(entry.name) for entry in root.iterdir()
                     if entry.name.isdigit()) if root.is_dir() else []
    left = list(results)
    entries = []
    for number in numbers:
        folder = root / str(number)
        record = _read(folder / "session.json")
        if not isinstance(record, dict):
            continue  # still running, or not readable: no fact to state
        parent_items = _read(folder / PARENT_ITEMS)
        parent_items = parent_items if isinstance(parent_items, dict) else {}
        submitted = record.get("submitted")
        tries = []
        for name in sorted((int(p.name) for p in (folder / "tries").iterdir()
                            if p.name.isdigit()) if (folder / "tries").is_dir() else ()):
            summary = _read(folder / "tries" / str(name) / "summary.json")
            if not isinstance(summary, dict):
                continue
            rows = [row for row in summary.get("items") or () if isinstance(row, dict)]
            shown = [{"id": str(row.get("id")), "passed": row.get("passed"),
                      "score": row.get("score"),
                      **({"parent_passed": parent_items[str(row.get("id"))].get("passed"),
                          "parent_score": parent_items[str(row.get("id"))].get("score")}
                         if isinstance(parent_items.get(str(row.get("id"))), dict) else {})}
                     for row in rows if str(row.get("id")) in train]
            tries.append({
                "try": name, "edits": list(summary.get("edits") or ()),
                "submitted": submitted is not None and _key(summary.get("edits")) == _key(submitted),
                "items": shown, "other_items": len(rows) - len(shown),
                **({"error": str(summary["error"])} if summary.get("error") else {}),
                **({"timed_out": True} if summary.get("timed_out") else {})})
        result = None
        if submitted is not None:
            result = next((entry for entry in left if _key(entry.get("edits")) == _key(submitted)),
                          None)
            if result is not None:
                left.remove(result)
        entries.append({
            "session": number, "run": label, "source": str(folder),
            "parent": record.get("parent"), "reopened": "reopened" in record,
            "ended": record.get("ended"), "reason": record.get("reason"),
            "budget_hit": list(record.get("budget_hit") or ()),
            "submitted": submitted, "result": result, "tries": tries,
            "no_change": (str(record.get("no_change") or "")
                          if record.get("outcome") == "no_change" else None),
            "notes": learned_text(record)})
    return entries


def _item_text(row: Mapping[str, Any]) -> str:
    def said(passed: Any, score: Any) -> str:
        if score is None and passed is None:
            return "no result"
        word = "passed" if passed else "failed" if passed is not None else "no pass flag"
        return f"{word}, score {score}"

    text = f"`{row['id']}` {said(row.get('passed'), row.get('score'))}"
    if "parent_score" in row or "parent_passed" in row:
        text += f" (the parent: {said(row.get('parent_passed'), row.get('parent_score'))})"
    return text


def _place(entry: Mapping[str, Any], runs: Mapping[str, str]) -> str:
    return f"{FOLDER}/{runs[entry['run']]}/{entry['session']}"


def _session_lines(entry: Mapping[str, Any], place: str,
                   tries: int | None = None) -> list[str]:
    """One session of the summary: the facts, then its notes under their own heading.
    ``tries`` shows its last that many tries only, and says how many it leaves out."""
    from .request.context import _edit_short, _structural_memory_lines

    def short(edits: Any) -> str:
        return one_line("; ".join(_edit_short(e) for e in edits or ()
                                  if isinstance(e, Mapping)) or "?")

    of = f"of the earlier run `{entry['run']}`" if entry["run"] else "of this run"
    shown = entry["tries"] if tries is None else entry["tries"][len(entry["tries"]) - tries:]
    lines = [f"## Session {entry['session']} {of}"
             + (", reopened on a refused change" if entry["reopened"] else "")
             + f", on parent `{entry['parent']}` (`{place}/`)", "",
             "From the run's records:"]
    if len(shown) < len(entry["tries"]):
        lines.append(f"- its first {len(entry['tries']) - len(shown)} of {len(entry['tries'])} "
                     f"tries are not listed here, to keep this file short: see `{place}/session.json`")
    for tried in shown:
        what = (f"{short(tried['edits'])}" if tried["edits"]
                else "the parent, no edit applied")
        kept = ("" if not tried["edits"] or entry["submitted"] is None else
                " (the change it submitted)" if tried["submitted"] else " (not submitted)")
        rows = "; ".join(_item_text(row) for row in tried["items"]) or "no item shown"
        more = (f"; {tried['other_items']} item(s) outside this run's training part not shown"
                if tried["other_items"] else "")
        ended = ("; the session's time ran out during it" if tried.get("timed_out") else
                 f"; it ended with an error: {one_line(tried['error'])}"
                 if tried.get("error") else "")
        lines.append(f"- try {tried['try']}: {what}{kept}: {rows}{more}{ended}")
    if not entry["tries"]:
        lines.append("- it ran no try")
    if entry.get("no_change") is not None:
        lines.append("- it answered that no change it tried is worth judging"
                     + (f", and gave as its reason: {quoted(entry['no_change'])}"
                        if entry["no_change"] else ""))
    elif entry["submitted"] is None:
        lines.append("- it submitted no change"
                     + (f": {one_line(entry['reason'])}" if entry.get("reason") else ""))
    else:
        lines.append(f"- it submitted: {short(entry['submitted'])}")
        result = entry["result"]
        if result is None:
            lines.append("- what the run made of it: no record found")
        else:
            (line,) = _structural_memory_lines(
                [{name: value for name, value in result.items() if name != "run"}])
            lines.append("- what the run made of it: " + one_line(line[2:]))
    if entry["notes"]:
        lines += ["", "That session's own notes, quoted (its opinion, not a record; it can "
                  "be wrong):", "", "> " + quoted(entry["notes"])]
    return [*lines, ""]


HEAD = """# What earlier sessions tried

Sessions before this one worked on the same task. For each: its tries, the change it
submitted and what the run made of it, from the run's records; then, apart, its own
notes, which are that session's opinion and can be wrong. Newest first. A session's
folder holds everything of it: `session.json` (the facts below in full), `notes.md`,
and `tries/<n>/<item>.json` (the run's record of each training item of a try; one over
{record} bytes, or past {records} bytes in all, is named in `{folder}/{omitted}`
instead). Text that a session or its edits wrote is shown on one line, a line break
as `\\n`; notes are quoted.
"""


def summary(entries: Sequence[Mapping[str, Any]], runs: Mapping[str, str],
            left_out: Sequence[Mapping[str, Any]] = ()) -> str:
    """The summary of ``entries`` (oldest first): this run's sessions newest first, then
    each earlier run's, within `SUMMARY_CHARS`. The newest session is always there: when
    it does not fit whole, with its last tries only, then cut, and saying so. The other
    sessions that do not fit are counted and left to their folders. ``left_out`` names
    the earlier runs none of whose sessions is carried, with why."""
    order = sorted(entries, key=lambda e: (list(runs).index(e["run"]), -e["session"]))
    text = HEAD.format(record=RECORD_BYTES, records=RECORDS_BYTES, folder=FOLDER,
                       omitted=OMITTED)
    for run in left_out:
        text += (f"\nNothing of the sessions of the earlier run `{one_line(run['run'])}` is "
                 f"here: {run['why']}.\n")
    room = SUMMARY_CHARS - 200
    said = 0
    for entry in order:
        place = _place(entry, runs)
        block = "\n" + "\n".join(_session_lines(entry, place))
        if not said and len(text) + len(block) > room:
            # The newest one is never left out: fewer of its tries, then cut.
            for tries in range(len(entry["tries"]) - 1, -1, -1):
                block = "\n" + "\n".join(_session_lines(entry, place, tries))
                if len(text) + len(block) <= room:
                    break
            else:
                cut = f"\n[cut here to keep this file short: the rest is in `{place}/`]\n"
                block = block[:max(0, room - len(text) - len(cut))] + cut
        elif len(text) + len(block) > room:
            break
        text += block
        said += 1
    if said < len(order):
        text += (f"\n{len(order) - said} older session(s) are not summarised here (this file "
                 f"holds at most {SUMMARY_CHARS} characters): see their folders under "
                 f"`{FOLDER}/`.\n")
    return text


def write(entries: Sequence[Mapping[str, Any]], put: Callable[[str, str], None],
          train: Collection[str], left_out: Sequence[Mapping[str, Any]] = ()) -> int:
    """Lay ``entries`` out in a workspace through ``put`` (relative name, text): `SUMMARY`
    and, per session, `FOLDER`/<run>/<n>/ (``run`` for the running run, ``earlier-<k>``
    for the k-th earlier one). Train items' records only, newest session first, within
    `RECORD_BYTES` each and `RECORDS_BYTES` in all; the ones left out are named in
    `FOLDER`/`OMITTED`. ``left_out`` is `summary`'s. Returns how many sessions; nothing
    is written when there is neither a session nor a run left out."""
    if not entries and not left_out:
        return 0
    runs: dict[str, str] = {}
    for entry in entries:
        runs.setdefault(entry["run"], "run" if not entry["run"] else f"earlier-{len(runs) + 1}")
    if "" in runs:  # this run first, whatever the order given
        runs = {"": "run", **{label: name for label, name in runs.items() if label}}
    total, omitted = 0, []
    for entry in sorted(entries, key=lambda e: (list(runs).index(e["run"]), -e["session"])):
        place, source = _place(entry, runs), Path(entry["source"])
        put(f"{place}/session.json", json.dumps(
            {name: value for name, value in entry.items() if name not in ("source", "notes")},
            indent=2, default=str))
        if entry["notes"]:
            put(f"{place}/notes.md", "This session's own notes, quoted on one line: its "
                "opinion, not a record of the run; it can be wrong.\n\n> "
                + quoted(entry["notes"]) + "\n")
        for tried in entry["tries"]:
            folder = source / "tries" / str(tried["try"])
            for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
                record = _read(path)
                if (path.name == "summary.json" or not isinstance(record, dict)
                        or str(record.get("id")) not in train):
                    continue
                text = json.dumps(record, indent=2, default=str)
                name = f"{place}/tries/{tried['try']}/{path.name}"
                size = len(text.encode())
                if size > RECORD_BYTES or total + size > RECORDS_BYTES:
                    omitted.append({"file": name, "bytes": size})
                    continue
                total += size
                put(name, text)
    if omitted:
        put(f"{FOLDER}/{OMITTED}", json.dumps(omitted, indent=2))
    put(SUMMARY, summary(entries, runs, left_out))
    return len(entries)
