"""A created package's contract: what each of its modes takes and gives.

The planner drafts it beside the design (`DRAFT`, ``design-contract.json``), the person
approves it with the design, and the build is held to it:

- `card_lines`: the approval card's "Takes and gives" section, in plain words, from the
  draft (`create_ops.gate_package_design_review`). A correction at the gate reaches the
  draft as it reaches the design: a send-back rewrites both, and ``apply_corrections``
  edits both (`build_loop.wire_build_loop`).
- `problems`: the build's check of the built package's cards (`cards`) against the draft
  (`create_ops.check_package`): a give the mode never writes, writes without declaring,
  or declares with no format, a take it has no knob or file for, and anything it takes
  or publishes that the draft does not list. No model call and no mode run.
- `card`: ``refactory mode card`` on a package directory, in a subprocess, never here:
  the check's cards (JSON), and the installed package's card for ``delivery.md`` and its
  `CARD_FILE` (`package_delivery.install_package`).
"""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any

#: The planner's contract draft, in the run directory beside design.md.
DRAFT = "design-contract.json"

#: The installed package's card, as ``refactory mode card`` prints it.
CARD_FILE = "CONTRACT.md"

#: ``delivery.md``'s section on the installed package's card (`delivery_section`).
DELIVERY_HEADING = "## What it takes and gives"

#: The card's heading on the approval card.
HEADING = "Takes and gives:"

def formats() -> tuple[str, ...]:
    """The formats a card can show for a file (`nn.contract.FORMATS`)."""
    from refactory_dsh.nn.contract import FORMATS

    return tuple(sorted(FORMATS))


def _extensions() -> str:
    """The file extensions a card knows (`nn.contract.FORMATS`), for the check's advice."""
    from refactory_dsh.nn.contract import FORMATS

    return ", ".join(ext for _, exts in FORMATS.values() for ext in exts)


#: The planner's job (create's ``design`` step and the merged ``plan``): the draft, written
#: beside the design. Its heading is how a scripted test's model knows to write one.
DRAFT_TASK_HEADING = f"## The contract: `{DRAFT}`"
DRAFT_TASK = (
    f"\n{DRAFT_TASK_HEADING}\n"
    "Beside the design, write what each mode takes and gives, as the design says: "
    '`{"modes": [{"mode": "<mode name>", "takes": [{"name": "<knob or file>", "what": '
    '"<plain words>", "format": "<e.g. folder, text>"}], "gives": [{"name": "<file the mode '
    'writes, in its run folder>", "what": "<plain words>", "format": "<'
    + "|".join(formats()) + '>"}]}]}`. '
    "The person approves it with the design, and the build is checked against it: each "
    "give is a file a step writes, declared in the mode's `ports()` with that format; each "
    "take is a knob or a file the mode reads; nothing else is declared an output. List "
    "the outputs a person or another mode uses, not the run's working files.\n"
)

#: What ``apply_corrections`` is told of the draft (create's build loop): a correction
#: reaches it as it reaches design.md.
CORRECTIONS_TASK = (
    f"The run also has `{DRAFT}`, what each mode takes and gives as the person approved "
    "it: write it again, changed where a correction changes what a mode takes or gives (an "
    "input or output added, removed or renamed, or a format changed), and as it is "
    "otherwise. "
)

#: What create's builder reads of the contract, in the authoring API (`create_ops.API`, the
#: run's api.md): the approved draft, and how the package declares what it gives.
API_NOTE = (
    f"A created package is held to `{DRAFT}` in the run directory: what each mode takes "
    "and gives, as the person approved it with the design. `refactory-self-check` "
    "compares it with the mode's contract card: "
    "each give is a file a step writes, declared in the mode's `ports()` as\n"
    "`nn.Port(\"<name>\", \"<file>\", media_type=\"<its media type>\")` so the card knows "
    "its format (from the media type, else the file's extension); each take is a knob or "
    "a file the mode reads; and no other output is declared. A mismatch is a structural "
    "problem, said with what to declare.\n"
)


def _entries(raw: Any, field: str, mode: str, problems: list[str]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    for entry in raw if isinstance(raw, list) else []:
        if isinstance(entry, str):
            entry = {"name": entry}
        name = str(entry.get("name") or "").strip() if isinstance(entry, dict) else ""
        if not name:
            problems.append(f"mode {mode!r} has a {field[:-1]} with no name")
            continue
        found.append({"name": name, "what": str(entry.get("what") or "").strip(),
                      "format": str(entry.get("format") or "").strip()})
    if raw is not None and not isinstance(raw, list):
        problems.append(f"mode {mode!r}: {field} is not a list")
    return found


def parse(raw: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """The draft's modes, each ``{"mode", "takes", "gives"}`` with ``name``, ``what``
    and ``format`` per entry, and what is wrong with its shape.

    Takes ``{"modes": [{"mode": ..., "takes": [...], "gives": [...]}]}``, or the modes
    keyed by name (``{"modes": {"<mode>": {"takes": ..., "gives": ...}}}``)."""
    problems: list[str] = []
    modes = raw.get("modes") if isinstance(raw, dict) else None
    if isinstance(modes, dict):
        modes = [{"mode": key, **(value if isinstance(value, dict) else {})}
                 for key, value in modes.items()]
    if not isinstance(modes, list) or not modes:
        return [], ["it names no modes (expected {\"modes\": [{\"mode\", \"takes\", \"gives\"}]})"]
    parsed = []
    for entry in modes:
        if not isinstance(entry, dict) or not str(entry.get("mode") or "").strip():
            problems.append("a mode entry has no \"mode\" name")
            continue
        mode = str(entry["mode"]).strip()
        parsed.append({"mode": mode,
                       "takes": _entries(entry.get("takes"), "takes", mode, problems),
                       "gives": _entries(entry.get("gives"), "gives", mode, problems)})
    return parsed, problems


def read(workdir: Path | str) -> tuple[dict[str, Any] | None, str]:
    """The run's draft as written, or None with why it cannot be used ('' when absent)."""
    path = Path(workdir) / DRAFT
    if not path.is_file():
        return None, ""
    try:
        loaded = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        return None, f"{DRAFT} is not valid JSON ({exc})"
    if not isinstance(loaded, dict):
        return None, f"{DRAFT} is not a JSON object"
    return loaded, ""


def _said(entry: dict[str, str]) -> str:
    """One take or give in plain words: what it is, then its name and format."""
    detail = ", ".join(part for part in (f"`{entry['name']}`", entry["format"]) if part)
    return f"{entry['what']} ({detail})" if entry["what"] else detail


def _joined(entries: list[dict[str, str]]) -> str:
    said = [_said(entry) for entry in entries]
    if not said:
        return "nothing"
    return said[0] if len(said) == 1 else ", ".join(said[:-1]) + " and " + said[-1]


def card_lines(workdir: Path | str) -> list[str]:
    """The approval card's "Takes and gives" section: one line of takes and one of gives
    per mode, from the draft, or why there is none to approve."""
    raw, unreadable = read(workdir)
    if raw is None:
        why = unreadable or f"the plan wrote no {DRAFT}"
        return [f"{HEADING} none to approve: {why}, so the build is not held to one"]
    modes, problems = parse(raw)
    lines = [HEADING]
    for mode in modes:
        prefix = "" if len(modes) == 1 else f"{mode['mode']} "
        lines.append(f"- {prefix}takes: {_joined(mode['takes'])}")
        lines.append(f"- {prefix}gives: {_joined(mode['gives'])}")
        lines.extend(f"- {prefix}gives `{give['name']}` with no format named; the build "
                     "checks it has one" for give in mode["gives"] if not give["format"])
    lines.extend(f"- the draft {problem}" for problem in problems)
    return lines


def _plain(entry: dict[str, str], *, first_clause: bool) -> str:
    """A take or give as a person names it: what it is (a take's first clause, an
    "optional" dropped), never its name or format; its name in words when it says nothing."""
    what = entry["what"] or entry["name"].replace("_", " ")
    if first_clause:
        what = what.split(", ", 1)[0]
    what = re.sub(r"^optional(ly)?\s+", "", what.strip(), flags=re.I)
    return re.sub(r"\b(\w+)_(\w+)\b", r"\1 \2", what)


def plain_lines(workdir: Path | str, required: list[str] | tuple[str, ...] = ()) -> list[str]:
    """The approval card's takes and gives in plain words, for the person (gate fix A):
    `HEADING`, then per mode the inputs it needs (*required* first, the rest "optionally";
    all plainly when none is required)
    and what it gives, with no names or formats (`technical_line` has those); `card_lines`
    when there is no draft to read."""
    raw, _unreadable = read(workdir)
    if raw is None:
        return card_lines(workdir)
    modes, problems = parse(raw)
    lines = [HEADING]
    for mode in modes:
        prefix = "" if len(modes) == 1 else f"{mode['mode']} "
        must = [_plain(t, first_clause=True) for t in mode["takes"] if t["name"] in required]
        may = [_plain(t, first_clause=True) for t in mode["takes"] if t["name"] not in required]
        takes = "; ".join(must)
        if may:
            optional = may[0] if len(may) == 1 else ", ".join(may[:-1]) + " and " + may[-1]
            takes += ("; optionally " + optional) if takes else optional
        lines.append(f"- {prefix}takes: {takes or 'nothing'}")
        gives = "; ".join(_plain(g, first_clause=False) for g in mode["gives"])
        lines.append(f"- {prefix}gives: {gives or 'nothing'}")
        lines.extend(f"- {prefix}gives `{give['name']}` with no format named; the build "
                     "checks it has one" for give in mode["gives"] if not give["format"])
    lines.extend(f"- the draft {problem}" for problem in problems)
    return lines


def technical_line(workdir: Path | str) -> str:
    """The contract's names and formats in one line, for the card's technical details;
    '' without a draft."""
    raw, _unreadable = read(workdir)
    if raw is None:
        return ""
    modes, _problems = parse(raw)

    def named(entries: list[dict[str, str]]) -> str:
        return ", ".join(f"{e['name']} ({e['format']})" if e["format"] else e["name"]
                         for e in entries) or "nothing"

    return "; ".join(
        ("" if len(modes) == 1 else f"{mode['mode']}: ")
        + f"takes {named(mode['takes'])}; gives {named(mode['gives'])}" for mode in modes)


def _port_hint(name: str, fmt: str) -> str:
    from refactory_dsh.nn.contract import PORT_MEDIA

    media = PORT_MEDIA.get(fmt, "")
    port = Path(name).stem.replace("-", "_").replace(".", "_") or "output"
    if not port[0].isalpha():
        port = f"out_{port}"
    media_arg = f", media_type={media!r}" if media else ", media_type=<its media type>"
    return f"nn.Port({port!r}, {name!r}{media_arg})"


def _card_for(mode: str, package: str, cards: dict[str, Any], drafted: int) -> str | None:
    identifier = f"{package}/{mode}"
    if identifier in cards:
        return identifier
    # One mode drafted and one built: the same mode, whatever its name (the design's
    # checks hold the name).
    if drafted == 1 and len(cards) == 1:
        return next(iter(cards))
    return None


def problems(draft: dict[str, Any], package: str, cards: dict[str, Any],
             card_errors: dict[str, str], knobs: dict[str, list[str]]) -> list[str]:
    """Everything the built package's cards (``{"<package>/<mode>": card dict}``) do not
    hold of the approved draft, in plain words with how to fix each; ``knobs`` are each
    mode's knob names, since a mode takes its inputs as knobs too."""
    modes, shape = parse(draft)
    found = [f"{DRAFT}, the approved contract, could not be read: {problem}" for problem in shape]
    if card_errors:
        return found + [f"{identifier}: its contract card could not be generated ({error}), "
                        "so it cannot be checked against the approved contract"
                        for identifier, error in sorted(card_errors.items())]
    known = formats()
    for mode in modes:
        identifier = _card_for(mode["mode"], package, cards, len(modes))
        if identifier is None:
            found.append(f"the approved contract ({DRAFT}) is for a mode named "
                         f"{mode['mode']!r}, which the package does not have (it has: "
                         f"{', '.join(sorted(cards)) or 'none'}): name the mode as the "
                         "design does")
            continue
        card = cards[identifier]
        takes = {str(take.get("name")): take for take in card.get("takes") or ()}
        takes_by_name = set(takes) | set(knobs.get(identifier) or ())
        drafted_takes = {take["name"] for take in mode["takes"]}
        for take in mode["takes"]:
            if take["name"] not in takes_by_name:
                found.append(
                    f"{identifier} has no input `{take['name']}`"
                    + (f" ({take['what']})" if take["what"] else "")
                    + ", which the approved contract says it takes: declare it as a knob in "
                    f"`declare()` (`\"{take['name']}\": nn.Knob(\"\", \"str\", required=True, "
                    "description=...)`), or read it as a file a step declares in its `reads`")
        for name, take in sorted(takes.items()):
            if name in drafted_takes or take.get("from") == "item":
                continue
            what = ("a step reads the file" if take.get("kind") == "file"
                    else "a step takes the fact")
            found.append(
                f"{identifier} takes `{name}`, which the approved contract does not list: "
                f"{what} `{name}` and no step makes it, so someone outside the mode would "
                "have to supply it; make it in an earlier step, or drop it from that step")
        gives = {str(give.get("name")): give for give in card.get("gives") or ()}
        drafted_gives = {give["name"] for give in mode["gives"]}
        for give in mode["gives"]:
            name, fmt = give["name"], give["format"]
            what = f" ({give['what']})" if give["what"] else ""
            built = gives.get(name)
            port = _port_hint(name, fmt)
            if built is None:
                found.append(
                    f"{identifier} never writes `{name}`{what}, which the approved contract "
                    "says it gives: write it from the step that makes it (name it in that "
                    f"step's `writes`) and declare it in the mode's `ports()` as `{port}`")
                continue
            if not built.get("published"):
                found.append(
                    f"{identifier} writes `{name}`{what} but does not declare it as an "
                    "output, which the approved contract says it gives: add "
                    f"`{port}` to the mode's `ports()`")
            built_format = str(built.get("format") or "")
            if not built_format:
                if "." not in Path(name).name and not built.get("published"):
                    found.append(
                        f"{identifier} gives `{name}` as a fact, which has no format: write "
                        "it to a file with its format's extension and declare that file in "
                        "`ports()`")
                else:
                    found.append(
                        f"{identifier} gives `{name}` with no format: give it an extension "
                        f"the card knows ({_extensions()}) or declare it as `{port}`")
            elif fmt in known and built_format != fmt:
                found.append(
                    f"{identifier} gives `{name}` as {built_format}, but the approved "
                    f"contract says {fmt}: write it as {fmt} and declare it as `{port}`")
        for name, built in sorted(gives.items()):
            if built.get("published") and name not in drafted_gives:
                found.append(
                    f"{identifier} declares `{name}` as an output in `ports()`, which the "
                    "approved contract does not list: remove that port (the contract is "
                    "what the person approved)")
    return found


#: How long generating a package's cards may take.
CARD_TIMEOUT_S = 120


def card(package_dir: Path | str, *, as_json: bool = False,
         env_site: str | None = None) -> tuple[str, str]:
    """``refactory mode card <package_dir>`` (``--json`` with *as_json*), run in a
    subprocess: the package is loaded there, never in this process, so nothing of it is
    left in this one's modules. Returns what it printed, or '' and why it could not."""
    from refactory_dsh import sandbox

    lines = ["import sys"]
    if env_site:
        lines.append(f"import site; site.addsitedir({env_site!r})")
    lines.append("from refactory_dsh.cli import main")
    # Absolute: the subprocess runs in a scratch folder of its own.
    argv = ["mode", "card", str(Path(package_dir).resolve()),
            *(["--json"] if as_json else [])]
    lines.append(f"raise SystemExit(main({argv!r}))")
    with tempfile.TemporaryDirectory(prefix="refactory-card-") as scratch:
        result = sandbox.run_sandboxed("\n".join(lines), workdir=Path(scratch),
                                       timeout_s=CARD_TIMEOUT_S)
    if not result.ok or not result.stdout.strip():
        tail = (result.stderr or "").strip().splitlines()[-1:] or [result.problem()]
        return "", tail[0]
    return result.stdout.strip() + "\n", ""


def cards(package_dir: Path | str, package: str, *,
          env_site: str | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """The built package's cards by mode identifier, from `card` (JSON), or why none
    could be generated (keyed by the package)."""
    printed, why = card(package_dir, as_json=True, env_site=env_site)
    if not printed:
        return {}, {package: why}
    try:
        loaded = json.loads(printed)
    except ValueError as exc:
        return {}, {package: f"its card is not JSON ({exc})"}
    return {str(entry.get("mode")): entry for entry in loaded
            if isinstance(entry, dict)}, {}


def delivery_section(card: str, why: str) -> str:
    """``delivery.md``'s section on what the installed package takes and gives."""
    if not card:
        return (f"\n{DELIVERY_HEADING}\n\nThe contract card could not be generated: "
                f"{why}.\n")
    return (f"\n{DELIVERY_HEADING}\n\nThe package's contract card (`refactory mode "
            f"card`), also in {CARD_FILE} in the package:\n\n```\n{card}```\n")
