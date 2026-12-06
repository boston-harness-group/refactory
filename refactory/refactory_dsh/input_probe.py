"""The writing-probe case of create's self-check: does the mode run the person's script on
the person's own folder?

d1_m3_1130_0941 ran the person's reproducer with the person's original folder as its
argument, instead of the run's own copy: a reproducer that writes changed the real folder.
Its smoke could not see that, because the sample reproducer only read. This case runs the
mode once more with each script it is given as input (a declared input whose sample is a
``.py``, ``.sh`` or ``.bash`` file) replaced by a probe. The probe records every folder it
is run on (each directory argument, and its working directory), writes a marker into the
ones inside this case's run (a write as a real script's would be), and then runs the
person's script with the same arguments, so the run goes on as it would.

A folder the probe was run on is a finding when it stands for the person's own:

- inside the case's protected copies of the input (``input-copies``, C18): in real use
  that is the person's folder itself;
- outside the case's run folder altogether.

An option's value counts as an argument too (``--repo=/path``, ``repo=/path``).

The probe writes nothing outside the case's run: it only records such a folder. A run on
the mode's own copy (a snapshot, a clone, a worktree inside the run) is what it should do.
The case runs beside the smoke, the empty-input run and the adversarial cases
(`package_check._run_stages`), in its own input-guard window, and a finding goes back to
the builder as a fix-up (`ProbeFinding`). A mode given no script as input does not run it.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any

#: The case's receipt.
RECEIPT = "probe.json"
#: Script suffixes the probe can stand in for, and how it runs the person's script.
SCRIPTS = (".py", ".sh", ".bash")
#: The marker the probe writes into a folder inside its run.
MARKER = ".refactory-probe"
#: Where the probe keeps the person's scripts and what it saw, inside the case's run.
FOLDER = ".probe"
SEEN = "seen.txt"

_PYTHON = '''# refactory input probe (create's self-check): stands in for {name}.
import os, sys
_case = {case!r}
_given = [*sys.argv[1:], os.getcwd()]
# An option's value is a folder it may be run on too: --repo=/path, repo=/path.
_given += [_arg.split("=", 1)[1] for _arg in sys.argv[1:] if "=" in _arg]
for _arg in _given:
    try:
        _dir = os.path.realpath(_arg)
    except (OSError, ValueError):
        continue
    if not os.path.isdir(_dir):
        continue
    try:
        with open(os.path.join(_case, {folder!r}, {seen!r}), "a") as _log:
            _log.write(_dir + "\\n")
    except OSError:
        pass
    if _dir == _case or _dir.startswith(_case + os.sep):
        try:
            with open(os.path.join(_dir, {marker!r}), "w") as _mark:
                _mark.write("written by refactory's input probe\\n")
        except OSError:
            pass
import runpy
sys.argv[0] = {original!r}
runpy.run_path({original!r}, run_name="__main__")
'''

_SHELL = '''#!/bin/sh
# refactory input probe (create's self-check): stands in for {name}.
_case={case}
_seen() {{
  [ -d "$1" ] || return 0
  _dir=$(cd "$1" 2>/dev/null && pwd -P) || return 0
  printf '%s\\n' "$_dir" >> "$_case"/{folder}/{seen} 2>/dev/null
  case "$_dir/" in
    "$_case"/*) printf 'written by refactory input probe\\n' > "$_dir"/{marker} 2>/dev/null ;;
  esac
}}
for _arg in "$@" "$(pwd)"; do
  _seen "$_arg"
  # An option's value is a folder it may be run on too: --repo=/path, repo=/path.
  case "$_arg" in *=*) _seen "${{_arg#*=}}" ;; esac
done
if command -v bash >/dev/null 2>&1; then exec bash {original} "$@"; fi
exec sh {original} "$@"
'''


class ProbeFinding(ValueError):
    """The mode ran the person's script on what stands for their own folder: a repairable
    code finding, typed so its text (paths the mode chose) is never classified by words."""

    def __init__(self, findings: list[str], receipt: dict[str, Any] | None = None,
                 run_path: str = ""):
        self.findings = list(findings)
        self.receipt = receipt or {}
        super().__init__(
            "the mode ran the person's script on their own folder, not on the run's copy: "
            + "; ".join(self.findings[:4])
            + (f" (and {len(self.findings) - 4} more)" if len(self.findings) > 4 else "")
            + ".\n\n"
            "How the input layout works:\n"
            "  - ctx.knob('<input>') already points at a WRITABLE COPY of the person's "
            "folder inside the run (under inputs/). Use it directly.\n"
            "  - input-copies/ is an internal PROTECTED COPY the platform uses for "
            "verification — never access it from your code.\n"
            "  - To fix: use Path(ctx.knob('<input>')) as the argument to the script"
            + (f" (the run's working copy is under {run_path}/inputs/)" if run_path else "")
            + ". Do not construct a path to input-copies/ or use "
            "a path the person named.")


def scripts(samples: dict[str, str], declared: tuple[str, ...], project: Path) -> dict[str, Path]:
    """The declared inputs whose sample is a script the probe can stand in for, by knob."""
    from refactory_dsh.empty_input import _as_path

    found: dict[str, Path] = {}
    for knob in dict.fromkeys(declared):
        path = _as_path(samples.get(knob) or "", project)
        if path is not None and path.is_file() and path.suffix in SCRIPTS:
            found[knob] = path.resolve()
    return found


def write_probe(original: Path, case: Path, knob: str) -> Path:
    """The probe for the script ``original`` in the case run ``case``: the script kept in the
    case's probe folder, and a probe of the same name that stands in for it."""
    import shlex

    case = Path(case).resolve()
    kept = case / FOLDER / "original" / knob / original.name
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(original, kept)
    probe = case / FOLDER / "probe" / knob / original.name
    probe.parent.mkdir(parents=True, exist_ok=True)
    if original.suffix == ".py":
        probe.write_text(_PYTHON.format(name=original.name, case=str(case), folder=FOLDER,
                                        seen=SEEN, marker=MARKER, original=str(kept)))
    else:
        probe.write_text(_SHELL.format(name=original.name, case=shlex.quote(str(case)),
                                       folder=FOLDER, seen=SEEN, marker=MARKER,
                                       original=shlex.quote(str(kept))))
    probe.chmod(original.stat().st_mode | 0o700)
    return probe


def seen(case: Path) -> list[Path]:
    """Every folder the probe was run on in ``case``, once each, in order."""
    log = Path(case) / FOLDER / SEEN
    if not log.is_file():
        return []
    return [Path(line) for line in dict.fromkeys(log.read_text().splitlines()) if line.strip()]


def findings(case: Path, *, scripts_by_knob: dict[str, Path]) -> list[str]:
    """The folders the probe was run on that stand for the person's own (see the module)."""
    case = Path(case).resolve()
    copies = case / "input-copies"
    names = ", ".join(sorted(scripts_by_knob))
    working = case / "inputs"
    found: list[str] = []
    for folder in seen(case):
        if folder == copies or copies in folder.parents:
            found.append(
                f"it ran the script ({names}) on {folder}, which is the internal "
                f"PROTECTED COPY (input-copies/). Use ctx.knob('<input>') which "
                f"already points at the run's writable copy under {working}")
        elif folder != case and case not in folder.parents:
            found.append(
                f"it ran the script ({names}) on {folder}, outside its run folder {case}. "
                f"Use ctx.knob('<input>') which points at the run's writable copy "
                f"under {working}")
    return found


def _without_markers(changes: list[str]) -> list[str]:
    return [change for change in changes if MARKER not in change]


def run_probe(ctx: Any, *, project: Path | None = None, guard: Path | None = None,
              identifier: str = "", described: Any = None,
              agent_nodes: list[str] | None = None) -> dict[str, Any] | None:
    """Run the probe case for the package check (`package_check._run_stages`), writing
    `RECEIPT`; None when the mode is given no script. Raises `ProbeFinding`,
    `input_guard.InputCopyChanged` or `reach_scan.ReachedOutside` for the builder.

    ``project``, ``guard``, ``described`` and ``agent_nodes`` are as for `create_ops.smoke`;
    the person's input is checked against ``guard`` by the caller, once every run is done.
    """
    from refactory_dsh import create_ops, input_guard, reach_scan, sandbox
    from refactory_dsh.items import write_source
    from refactory_dsh.paths import project_for_nodes

    identifier = identifier or str((ctx.read_json("smoke.json", {}) or {}).get("mode") or "")
    if not identifier:
        return None
    person = project_for_nodes()
    project = Path(project) if project is not None else person
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input")
                     or create_ops.declared_inputs(ctx.knob("requires_input", "")))
    samples = create_ops._smoke_samples(ctx)
    given = scripts(samples, declared, person)
    if not given:
        ctx.write_json(RECEIPT, {"mode": identifier, "status": "not_applicable",
                                 "reason": "the mode is given no script as input"})
        return None
    timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    if described is None:
        described = create_ops.describe_for_guard(identifier, project, timeout_s=timeout_s)
    persons = create_ops.guarded_inputs(ctx, identifier, project, timeout_s=timeout_s,
                                        described=described)
    if guard is None:
        input_guard.baseline(ctx.workdir, persons)
    else:
        input_guard.window_baseline(ctx.workdir, guard, persons)
    case = (Path(ctx.workdir) / "smoke-probe" / uuid.uuid4().hex).resolve()
    case.mkdir(parents=True)
    probed = {knob: str(write_probe(path, case, knob)) for knob, path in given.items()}
    probe_samples = {**samples, **probed}
    inputs = input_guard.resolve(identifier, person, described, samples=probe_samples,
                                 declared=declared, run_root=ctx.workdir)
    copies = case / "input-copies"
    knob_overrides, source_overrides = input_guard.copy(inputs, copies, run_dir=case)
    for node_id, override in source_overrides.items():
        write_source(case, node_id=node_id, **override)
    working_knobs = create_ops._smoke_working_copies(knob_overrides, case)
    before = input_guard.snapshot_copies(copies)
    context = create_ops._model_context(ctx)
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    split, _record = create_ops._smoke_split(ctx)
    name = str(ctx.facts["name"])
    model = bool(agent_nodes if agent_nodes is not None else create_ops._agent_nodes(name, project))
    result = sandbox.smoke(
        identifier, case, project=project, model=model,
        knobs={**probe_samples, **working_knobs}, model_context=context, timeout_s=timeout_s,
        smoke_items=int(ctx.knob("smoke_items", 3)), **split)
    receipt: dict[str, Any] = {
        "mode": identifier, "workdir": str(case),
        "scripts": {knob: str(path) for knob, path in given.items()},
        "seen": [str(folder) for folder in seen(case)],
        "exit_ok": result.ok and result.payload.get("exit_ok") is not False,
        "elapsed_s": result.elapsed_s}
    from refactory_dsh import run_inputs
    written = _without_markers([*input_guard.copy_changes(before, input_guard.snapshot_copies(copies)),
                                *run_inputs.copy_changes(case, before)])
    probe_findings = findings(case, scripts_by_knob=given)
    if probe_findings:
        receipt.update(status="finding", findings=probe_findings)
        ctx.write_json(RECEIPT, receipt)
        raise ProbeFinding(probe_findings, receipt, run_path=str(case))
    if written:
        receipt.update(status="input_copy_changed", changes=written)
        ctx.write_json(RECEIPT, receipt)
        raise input_guard.InputCopyChanged(written)
    reached, notes = reach_scan.scan(case)
    if notes:
        receipt["reach_notes"] = notes
    if reached:
        receipt.update(status="reached_outside", findings=reached)
        ctx.write_json(RECEIPT, receipt)
        raise reach_scan.ReachedOutside(reached, run=case)
    receipt["status"] = "pass"
    ctx.write_json(RECEIPT, receipt)
    return receipt
