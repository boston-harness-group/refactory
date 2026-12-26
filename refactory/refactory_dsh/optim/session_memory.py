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
with everything (`FOLDER`).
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

_SESSIONS = Path("proposer") / "sessions"


def learned_text(raw: Any) -> str:
    """The ``learned`` field of a submission (``raw``, the file's JSON) as it is kept:
    text only, at most `LEARNED_CHARS` characters; empty when there is none."""
    said = raw.get(LEARNED) if isinstance(raw, Mapping) else None
    said = said.strip() if isinstance(said, str) else ""
    return said if len(said) <= LEARNED_CHARS else said[:LEARNED_CHARS].rstrip() + " [cut]"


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


def _session_lines(entry: Mapping[str, Any], place: str) -> list[str]:
    """One session of the summary: the facts, then its notes under their own heading."""
    from .request.context import _edit_short, _structural_memory_lines

    def short(edits: Any) -> str:
        return "; ".join(_edit_short(e) for e in edits or () if isinstance(e, Mapping)) or "?"

    of = f"of the earlier run `{entry['run']}`" if entry["run"] else "of this run"
    lines = [f"## Session {entry['session']} {of}"
             + (", reopened on a refused change" if entry["reopened"] else "")
             + f", on parent `{entry['parent']}` (`{place}/`)", "",
             "From the run's records:"]
    for tried in entry["tries"]:
        what = (f"{short(tried['edits'])}" if tried["edits"]
                else "the parent, no edit applied")
        kept = ("" if not tried["edits"] or entry["submitted"] is None else
                " (the change it submitted)" if tried["submitted"] else " (not submitted)")
        rows = "; ".join(_item_text(row) for row in tried["items"]) or "no item shown"
        more = (f"; {tried['other_items']} item(s) outside this run's training part not shown"
                if tried["other_items"] else "")
        ended = ("; the session's time ran out during it" if tried.get("timed_out") else
                 f"; it ended with an error: {tried['error']}" if tried.get("error") else "")
        lines.append(f"- try {tried['try']}: {what}{kept}: {rows}{more}{ended}")
    if not entry["tries"]:
        lines.append("- it ran no try")
    if entry["submitted"] is None:
        lines.append("- it submitted no change"
                     + (f": {entry['reason']}" if entry.get("reason") else ""))
    else:
        lines.append(f"- it submitted: {short(entry['submitted'])}")
        result = entry["result"]
        if result is None:
            lines.append("- what the run made of it: no record found")
        else:
            (line,) = _structural_memory_lines(
                [{name: value for name, value in result.items() if name != "run"}])
            lines.append("- what the run made of it: " + line[2:])
    if entry["notes"]:
        lines += ["", "That session's own notes (its opinion, not a record; it can be wrong):",
                  "", *("> " + line for line in entry["notes"].splitlines())]
    return [*lines, ""]


HEAD = """# What earlier sessions tried

Sessions before this one worked on the same task. For each: its tries, the change it
submitted and what the run made of it, from the run's records; then, apart, its own
notes, which are that session's opinion and can be wrong. Newest first. A session's
folder holds everything of it: `session.json` (the facts below in full), `notes.md`,
and `tries/<n>/<item>.json` (the run's record of each training item of a try).
"""


def summary(entries: Sequence[Mapping[str, Any]], runs: Mapping[str, str]) -> str:
    """The summary of ``entries`` (oldest first): this run's sessions newest first, then
    each earlier run's, within `SUMMARY_CHARS`; the sessions that do not fit are counted
    and left to their folders."""
    order = sorted(entries, key=lambda e: (list(runs).index(e["run"]), -e["session"]))
    text, said = HEAD, 0
    for entry in order:
        block = "\n" + "\n".join(_session_lines(entry, _place(entry, runs)))
        if len(text) + len(block) > SUMMARY_CHARS - 200:
            break
        text += block
        said += 1
    if said < len(order):
        text += (f"\n{len(order) - said} older session(s) are not summarised here (this file "
                 f"holds at most {SUMMARY_CHARS} characters): see their folders under "
                 f"`{FOLDER}/`.\n")
    return text


def write(entries: Sequence[Mapping[str, Any]], put: Callable[[str, str], None],
          train: Collection[str]) -> int:
    """Lay ``entries`` out in a workspace through ``put`` (relative name, text): `SUMMARY`
    and, per session, `FOLDER`/<run>/<n>/ (``run`` for the running run, ``earlier-<k>``
    for the k-th earlier one). Train items' records only. Returns how many sessions."""
    if not entries:
        return 0
    runs: dict[str, str] = {}
    for entry in entries:
        runs.setdefault(entry["run"], "run" if not entry["run"] else f"earlier-{len(runs) + 1}")
    if "" in runs:  # this run first, whatever the order given
        runs = {"": "run", **{label: name for label, name in runs.items() if label}}
    for entry in entries:
        place, source = _place(entry, runs), Path(entry["source"])
        put(f"{place}/session.json", json.dumps(
            {name: value for name, value in entry.items() if name not in ("source", "notes")},
            indent=2, default=str))
        if entry["notes"]:
            put(f"{place}/notes.md", "This session's own notes: its opinion, not a record "
                "of the run; it can be wrong.\n\n" + entry["notes"] + "\n")
        for tried in entry["tries"]:
            folder = source / "tries" / str(tried["try"])
            for path in sorted(folder.glob("*.json")) if folder.is_dir() else ():
                record = _read(path)
                if (path.name != "summary.json" and isinstance(record, dict)
                        and str(record.get("id")) in train):
                    put(f"{place}/tries/{tried['try']}/{path.name}",
                        json.dumps(record, indent=2, default=str))
    put(SUMMARY, summary(entries, runs))
    return len(entries)
