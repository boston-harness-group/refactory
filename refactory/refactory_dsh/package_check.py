"""The package check: create mode's acceptance, run on a commit of the build loop.

Design mode's build loop checks an attempt by running the brief's check command on its
commit. A run whose deliverable is a package of modes (create mode on that loop, its
``acceptance`` fact set to ``"package"``) is checked by what create mode has always
checked instead, against the attempt's commit rather than a registered package:

1. **A project view** (`build_view`). The commit's package is archived into
   ``<run>/accept/<attempt>/.factory/packages/<name>``, and everything else in the
   person's project is linked in beside it: its top-level entries, the rest of its
   ``.factory`` and its other packages. So the package imports its siblings, finds its
   Tasks, profiles and tools, and resolves a relative input exactly as it would once
   installed, while nothing is registered until delivery.
2. **The structural check** (`create_ops.check_package` with the view as its project):
   files, README, parse, baked items, unfeedable data nodes, and the sandboxed
   construction, score and contract checks. No model.
   It also holds the README's run commands to the CLI and, for a new package, requires
   its adversarial cases (`adversarial`, C33).
3. **The smoke and the empty-input run** (`create_ops.smoke`, `create_ops.check_empty_input`
   with ``project=`` the view), on the brief's samples, with the input guard (C18), which
   also checks the smoke's copies of the input: a write into them goes back (C33).
   Their receipts (``smoke.json``, ``empty-input.json``) are the run directory's, as the
   smoke gate's are, and a failure is judged as the smoke gate judges it
   (`create_ops.smoke_failure`).
4. **The adversarial cases** (`create_ops.check_adversarial`): each case the package
   declares to tempt a false success runs the smoke's protected way; one the mode reports
   as a success goes back (receipt ``adversarial.json``), and an inconclusive one is a
   warning.

Steps 3 and 4 run at once, each in its own input-guard window (`_run_stages`), and the
check waits for all of them: it takes as long as the slowest run, not their sum. The
self-check runs the whole check, so a case the builder's fix must pass is a fix-up, not a
send-back (m5: C38 moved the cases beside the reviews, and two send-backs on cases halted
three of four runs). The check beside the reviews stands on the self-check's runs and
verdicts on the same tree (`_reusable`), and runs only a case the self-check did not judge.

The check runs beside the reviews, and a reviewer may run the mode on the person's input
while it does. So each guarded run takes its own input baseline just before it starts
(`input_guard.window_baseline`, kept in ``<run>/accept/<attempt>.guard/``): a write made
before that is not blamed on the smoke. Damage the run already found keeps its original
record there, so a fix that writes the same file again is still caught as repeated. The
review round has a window of its own too (`open_review_window`, before the reviews start;
`review_window_damage`, at ``gate_check`` once they are done), and its own project view
of the attempt for the reviewers to run the package from (the ``package_view`` fact).

An edit keeps the files it does not need to change: the run starts from the package it
revises, and an attempt that drops that package's README is sent back (`kept_problems`).

`check` returns a `SandboxResult`, the shape of a check command's result, for
`design_ops._full_check`: a pass, or a failure whose ``stdout`` is what goes back to the
builder. What no repair can fix is raised, as the smoke gate raises it: `BuildLoopStop`
for an input that cannot be copied, a repeated write into it or a smoke that did not
finish, and the unrepairable stop's `ValueError` for a model that cannot be reached.

The builder runs ``refactory-self-check`` before it stops: the import probe and the
structural check (``refactory-package-check``, `COMMAND`, on its clone's PATH by `install`,
called by `clones.prepare`). Neither runs the mode or calls a model. The run then runs
the whole check on each attempt as its self-check, before any review
(`design_ops._package_self_check`), so a mode that fails on the brief's samples or on one
of its adversarial cases goes back to the builder as a fix-up.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from refactory_dsh import (adversarial as _adversarial, claim_check as _claim_check,
                           create_ops as _create_ops,
                           empty_input as _empty_input, hygiene as _hygiene,
                           input_guard as _input_guard, input_probe as _input_probe,
                           reach_scan as _reach_scan, success_author as _success_author)

#: The typed findings about the mode that a repair can fix: what a send-back may list
#: (`_run_stages`), what `create_ops.smoke_failure` sends back as it is, and never a
#: platform error (`_is_platform_error`). Not a plain error (a stopped run, a crash in
#: the check), a budget, or a write into the person's input. An edit's change to a frozen
#: knob is one (`create_ops.FrozenKnobChanged`): its text quotes knob names and values the
#: mode chose, so it must never be classified by its words (`evidence.failure_kind`).
FINDINGS = (_success_author.ExpectedAnswerFinding, _empty_input.Finding, _adversarial.Finding,
            _claim_check.Finding, _hygiene.Finding, _input_guard.InputCopyChanged,
            _reach_scan.ReachedOutside, _input_probe.ProbeFinding,
            _create_ops.FrozenKnobChanged)

#: The gates, as a send-back names its one to the builder (`gate_line`), in the order one
#: is picked when a send-back holds findings of several (`first_gate`): what is unsafe
#: first, then what does not load, then what does not run, then what is not honest, and
#: last what only a reviewer or the judge found. The one place the labels are written.
GATES = ("SAFE", "SOUND", "RUNS", "HONEST", "REVIEW")

#: The gate each stage of the package check belongs to, when its finding's type says
#: nothing finer (`_gate_for`).
STAGE_GATES: dict[str, str] = {
    "structure": "SOUND", "smoke": "RUNS", "empty-input": "RUNS",
    "adversarial": "HONEST", "claim": "HONEST", "platform": "HONEST",
    "authored": "HONEST", "probe": "SAFE", "qa": "HONEST",
}

#: How a send-back's text names its gate: one line, added after the failure is classified
#: (`design_ops`), so no classifier reads it as part of what failed.
GATE_PREFIX = "Gate: "


def first_gate(gates: Any) -> str:
    """The one gate of a send-back that holds findings of several: the first in `GATES`."""
    found = [gate for gate in gates if gate in GATES]
    return min(found, key=GATES.index) if found else ""


def gate_line(gate: str) -> str:
    """The line that tells the builder a send-back's gate; empty without one."""
    return f"{GATE_PREFIX}{gate}" if gate else ""


def without_gate_line(text: str) -> str:
    """``text`` without its gate line: what the check said, as it was classified."""
    lines = str(text).splitlines()
    kept = [line for line in lines
            if not (line.startswith(GATE_PREFIX) and line[len(GATE_PREFIX):] in GATES)]
    return str(text) if len(kept) == len(lines) else "\n".join(kept)


def _gate_for(stage: str, exc: BaseException | None) -> str:
    """The gate of one failed stage of the check, one of `GATES`: by its finding's type
    when that says more than the stage does, else the stage's own (`STAGE_GATES`)."""
    if isinstance(exc, _create_ops.FrozenKnobChanged):
        return "SOUND"
    if isinstance(exc, (_reach_scan.ReachedOutside, _input_guard.InputCopyChanged,
                        _input_guard.InputChanged, _input_probe.ProbeFinding)):
        return "SAFE"
    if isinstance(exc, (_claim_check.Finding, _hygiene.Finding, _adversarial.Finding,
                        _success_author.ExpectedAnswerFinding,
                        _create_ops.KnobMethodOverridden, _create_ops.ScoreRegressed)):
        return "HONEST"
    if isinstance(exc, _empty_input.Finding):
        return "RUNS"
    return STAGE_GATES.get(stage, "HONEST")


def structural_gate(problems: list[str]) -> str:
    """The gate of a structural send-back: SAFE when any of its problems is one of safety
    (`hygiene.SafeProblem`: code that changes the platform or cannot be read), else SOUND."""
    return first_gate(["SAFE" if isinstance(problem, _hygiene.SafeProblem) else "SOUND"
                       for problem in problems])


#: Where each attempt's project view is made, inside the run directory.
ACCEPT = "accept"

#: The builder's self-check command, on its clone's PATH.
COMMAND = "refactory-package-check"

#: The command's inputs, written to the node's workspace root on every dispatch.
CONTEXT = "package-check.json"

#: The value of the ``acceptance`` fact that makes a build loop check a package.
PACKAGE = "package"

#: The suffix of the attempt label the self-check runs the package check under
#: (`design_ops._package_self_check`): its view and input windows are its own, apart from
#: the check's beside the reviews.
SELF_CHECK = ".self"
#: Where a passing self-check leaves what it ran on and its receipts (`_keep_pass`), for
#: the check of the same commit beside the reviews to reuse (`_reusable`).
SELF_CHECK_PASS = "self-check-pass.json"
#: The receipts a reused smoke, empty-input run and adversarial cases stand for.
REUSED_RECEIPTS = ("smoke.json", "empty-input.json", "revision.json", "adversarial.json",
                   "probe.json", "claim-check.json")

#: What the self-check is, in its record.
SELF_CHECK_SAYS = ("the package check: its structure, then one sample as a fail-fast gate, "
                   "then the mode run on the brief's samples, with its input empty, on its "
                   "adversarial cases, with its input scripts probed, with the success "
                   "author's cases and the platform's own cases, at once")
#: What the self-check found, by the stage of the package check that failed (`check`).
STAGE_SAYS = {
    "structure": "the package check found problems in its structure",
    "smoke": "the mode failed when run on the brief's samples",
    "empty-input": "the mode failed the run with its input empty",
    "adversarial": ("the mode reported success on one of its adversarial cases, or its "
                    "score there could not tell success from failure"),
    "probe": "the mode ran an input script on the person's own folder, not on its own copy",
    "claim": ("the mode's evidence for its claim was missing or wrong, or it did not stop "
              "honestly on a claim already satisfied"),
    "platform": ("the mode reported a false success on one of the platform's own cases: "
                 "its input's code crashing, an unrelated failing test, or its own result "
                 "run again"),
    "authored": ("the tool's result differs from the person's expected answers beside "
                 "the sample"),
}

#: What the smoke stage found when the run on the brief's samples itself passed and a
#: check of what it left did not (`after_smoke_says`): the send-back's headline names
#: that check, never a failed run. Said in the message only; no receipt keeps it.
AFTER_SMOKE_SAYS = {
    "claim": ("the mode ran on the brief's samples, but its evidence for its claim was "
              "missing or wrong"),
    "scope": ("the mode ran on the brief's samples, but its change went outside its "
              "declared output scope"),
}


def _cases_says(receipt: dict[str, Any]) -> str:
    """Format findings from a receipt whose cases are in a ``cases`` list."""
    findings = [case for case in (receipt.get("cases") or [])
                if case.get("status") == "finding"]
    if not findings:
        return ""
    parts: list[str] = []
    for case in findings:
        name = str(case.get("name") or case.get("family") or "a case")
        reason = str(case.get("reason") or "")
        elapsed = case.get("elapsed_s")
        evidence: list[str] = []
        if elapsed is not None:
            evidence.append(f"{int(elapsed)}s")
        if case.get("timed_out"):
            evidence.append("timed out")
        calls = case.get("model_calls")
        if calls:
            evidence.append(f"{calls} model call{'s' if calls != 1 else ''}")
        ev = f" ({', '.join(evidence)})" if evidence else ""
        parts.append(f"case {name!r}{ev}: {reason}")
    return "; ".join(parts)


def stage_says(ctx: Any, stage: str) -> str:
    """A specific fix-up message for a stage, generated from its receipt."""
    fallback = STAGE_SAYS.get(stage, f"the package check failed at {stage}")
    receipt_name = _RECEIPTS.get(stage)
    if not receipt_name:
        return fallback
    receipt = ctx.read_json(receipt_name, {}) or {}
    if not receipt:
        return fallback

    if receipt.get("status") == "reached_outside":
        found = receipt.get("findings") or []
        shown = "; ".join(found[:2])
        more = f" (and {len(found) - 2} more)" if len(found) > 2 else ""
        said = f"the mode's agent reached outside its run folder: {shown}{more}"
        # The reach takes precedence, but a false success (or a time-out) on the same
        # case is still reported, as a second finding.
        cases = _cases_says(receipt)
        return f"{said}; {cases}" if cases else said

    if receipt.get("status") == "timed_out":
        return str(receipt.get("message") or fallback)

    if receipt.get("status") == "finding" and receipt.get("findings"):
        found = receipt.get("findings") or []
        shown = "; ".join(found[:2])
        more = f" (and {len(found) - 2} more)" if len(found) > 2 else ""
        return f"{fallback}: {shown}{more}"

    if stage in ("adversarial", "platform"):
        specific = _cases_says(receipt)
        if specific:
            return specific

    reason = receipt.get("reason")
    if reason:
        return str(reason)

    error = receipt.get("error")
    if error:
        return f"{fallback}: {error}"

    return fallback


def adversarial_stage_says(ctx: Any) -> str:
    """A specific message for an adversarial stage failure, with case name and evidence."""
    return stage_says(ctx, "adversarial")


def build_view(root: Path, name: str, *, project: Path, repo: Path | None = None,
               commit: str = "", source: Path | None = None) -> Path:
    """A project at ``root`` whose package ``name`` is the commit's (or a folder's).

    The package is ``commit`` of ``repo`` (`git archive`, so only what the commit holds),
    or the files of the working tree at ``source``. Every other entry of ``project`` is
    linked in: its top-level entries but ``.factory``, the entries of its ``.factory``
    but ``packages``, and its packages but ``name``. An entry that holds ``root`` itself
    (the run directory, when it is inside the project) is left out. A view made before
    at ``root`` is replaced.
    """
    from refactory_dsh import registry

    root = Path(root).absolute()
    if root.exists() or root.is_symlink():
        shutil.rmtree(root)
    packages = root / registry.WORKSPACE
    target = packages / name
    target.mkdir(parents=True)
    if repo is not None:
        _archive(Path(repo), commit or "HEAD", target)
    elif source is not None:
        _copy_tree(Path(source), target)
    else:
        raise ValueError("a project view needs the package's commit or its folder")
    project = Path(project).absolute()
    _link_entries(project, root, skip={".factory"}, view=root)
    _link_entries(project / ".factory", root / ".factory", skip={"packages"}, view=root)
    _link_entries(project / registry.WORKSPACE, packages, skip={name}, view=root)
    return root


def _archive(repo: Path, commit: str, target: Path) -> None:
    """Extract ``commit`` of ``repo`` into ``target``."""
    from refactory_dsh import worktree

    tar = target.parent / f".{target.name}.{uuid.uuid4().hex}.tar"
    try:
        worktree.git(repo, "archive", "--format=tar", "-o", str(tar), commit)
        with tarfile.open(tar) as archive:
            archive.extractall(target, filter="data")
    finally:
        tar.unlink(missing_ok=True)


def _copy_tree(source: Path, target: Path) -> None:
    """Copy the files a workspace would deliver: what git tracks or would add, never
    git's state, refactory's own folder or an environment (`workspace._excluded`)."""
    from refactory_dsh import workspace

    if (source / ".git").exists():
        listed = subprocess.run(
            ["git", "-C", str(source), "ls-files", "-z", "--cached", "--others",
             "--exclude-standard"], capture_output=True, timeout=60, check=True,
        ).stdout.decode(errors="replace").split("\0")
        names = sorted({name for name in listed if name})
    else:
        names = sorted(str(path.relative_to(source)) for path in source.rglob("*")
                       if path.is_file() or path.is_symlink())
    for name in names:
        relative = Path(name)
        found = source / relative
        if workspace._excluded(relative) or not (found.is_file() or found.is_symlink()):
            continue
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found, target / relative, follow_symlinks=False)


def _link_entries(source: Path, dest: Path, *, skip: set[str], view: Path) -> None:
    if not source.is_dir():
        return
    dest.mkdir(parents=True, exist_ok=True)
    resolved_view = view.resolve()
    for entry in sorted(source.iterdir()):
        if entry.name in skip or (dest / entry.name).exists():
            continue
        if resolved_view.is_relative_to(entry.resolve()):
            continue
        (dest / entry.name).symlink_to(entry.absolute(), target_is_directory=entry.is_dir())


def view_root(ctx: Any, attempt: str) -> Path:
    """Where ``attempt``'s project view is made."""
    return Path(ctx.workdir).resolve() / ACCEPT / attempt


def attempt_view(ctx: Any, attempt: str) -> Path:
    """The project view of the attempt's commit: the run's worktree at the commit the run
    is at, or, for a run without a worktree, the files of its ``artifact``."""
    from refactory_dsh import worktree
    from refactory_dsh.paths import project_for_nodes

    name = str(ctx.facts["name"])
    found = worktree.recorded(ctx.workdir)
    root = view_root(ctx, attempt)
    if found is not None:
        commit = str(ctx.facts.get("commit") or found.head)
        return build_view(root, name, project=project_for_nodes(), repo=Path(found.path),
                          commit=commit)
    return build_view(root, name, project=project_for_nodes(),
                      source=Path(str(ctx.facts.get("artifact") or ctx.workdir)))


#: The files an edit keeps unless its brief asks otherwise: a revision that drops the
#: package's README is sent back (earlier edits deleted it every time).
KEPT_BY_AN_EDIT = ("README.md",)


def edit_keeps(ctx: Any) -> list[str]:
    """The files of `KEPT_BY_AN_EDIT` the package an edit revises has: the run's base
    commit (the source package's files, `create_ops.prepare_create`). None for a creation,
    or a run without a worktree."""
    from refactory_dsh import worktree

    found = worktree.recorded(ctx.workdir)
    if not str(ctx.facts.get("revision_of") or "").strip() or found is None:
        return []
    kept = []
    for name in KEPT_BY_AN_EDIT:
        try:
            worktree.git(Path(found.path), "cat-file", "-e", f"{found.base}:{name}")
        except ValueError:
            continue
        kept.append(name)
    return kept


def kept_problems(root: Path, keep: list[str] | tuple[str, ...]) -> list[str]:
    """What an edit removed of the files it keeps (`edit_keeps`), as reasons."""
    return [f"the edit removed {name}, which the package it revises has: an edit keeps the "
            f"files it does not need to change, so restore {name} and change in it only what "
            "the brief asks for" for name in keep if not (Path(root) / name).is_file()]


def scope_advisory(ctx: Any, root: Path) -> list[str]:
    """Advisory listing symbols an edit changed that the brief does not mention.

    Compares the base commit's Python files against the current ones (using ``ast``),
    then checks whether each changed symbol appears in the brief text.  Returns one
    advisory line per out-of-scope symbol.  Silently returns ``[]`` for new packages
    or when the base is unavailable.
    """
    import ast as _ast
    from refactory_dsh import worktree

    revision = str(ctx.facts.get("revision_of") or "").strip()
    if not revision:
        return []
    found = worktree.recorded(ctx.workdir)
    if found is None:
        return []
    brief_text = str(ctx.read_json("brief.json", {}).get("brief") or "").lower()
    if not brief_text:
        return []

    def _symbols(source: str) -> dict[str, str]:
        try:
            tree = _ast.parse(source)
        except SyntaxError:
            return {}
        out: dict[str, str] = {}
        for node in tree.body:
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                out[node.name] = _ast.dump(node)
            elif isinstance(node, _ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
                        out[f"{node.name}.{item.name}"] = _ast.dump(item)
                    elif isinstance(item, (_ast.Assign, _ast.AnnAssign)):
                        targets = item.targets if isinstance(item, _ast.Assign) else [item.target]
                        for t in targets:
                            if isinstance(t, _ast.Name):
                                out[f"{node.name}.{t.id}"] = _ast.dump(item)
            elif isinstance(node, (_ast.Assign, _ast.AnnAssign)):
                targets = node.targets if isinstance(node, _ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, _ast.Name):
                        out[t.id] = _ast.dump(node)
        return out

    advisories: list[str] = []
    root = Path(root)
    repo_root = Path(found.path)
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        try:
            repo_rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            continue
        try:
            current_source = path.read_text()
        except OSError:
            continue
        try:
            base_source = worktree.git(
                repo_root, "show", f"{found.base}:{repo_rel}",
            )
        except (ValueError, Exception):
            continue
        base_syms = _symbols(base_source)
        curr_syms = _symbols(current_source)
        for name in sorted(set(base_syms) | set(curr_syms)):
            if base_syms.get(name) == curr_syms.get(name):
                continue
            bare = name.split(".")[-1].lower()
            if bare in brief_text:
                continue
            kind = "removed" if name not in curr_syms else "new" if name not in base_syms else "changed"
            advisories.append(
                f"edit scope: {rel}:{name} ({kind}) is not mentioned in the brief"
            )
    return advisories


def structural(ctx: Any, view: Path) -> list[str]:
    """`create_ops.check_package` on the view's package, with the run's requirements:
    everything wrong with it that is found without running it, as a list of reasons. An
    edit is also held to keeping the files it keeps (`kept_problems`), every package
    to keeping the adversarial cases that found a defect (`adversarial.lock_problems`), and
    each mode to the contract the person approved (`package_contract.DRAFT`)."""
    from refactory_dsh import adversarial, create_ops, package_contract, registry

    brief = ctx.read_json("brief.json", {}) or {}
    requirements = create_ops.package_requirements(ctx)
    name = str(ctx.facts["name"])
    try:
        inputs = tuple(brief.get("requires_input")
                       or create_ops.declared_inputs(ctx.knob("requires_input", "")))
        root = registry.workspace_root(view) / name
        kept = kept_problems(root, edit_keeps(ctx))
        kept += adversarial.lock_problems(ctx.workdir, root)
        advice: list[str] = []
        problems = kept + create_ops.check_package(
            name, project_override=view, requires_input=inputs,
            requires_adversarial=requirements["is_new"], advice=advice,
            contract_draft=package_contract.read(ctx.workdir)[0], **requirements)
        advice.extend(scope_advisory(ctx, root))
        from refactory_dsh import hygiene
        hygiene.advise(ctx, advice)
        return problems
    except Exception as exc:  # noqa: BLE001 - a check that cannot run is the package's finding
        return [f"{type(exc).__name__}: {exc}"]


def self_check(ctx: Any, attempt: str) -> list[str]:
    """The model-free part of the check, on the attempt's commit (`design_ops`'s
    self-check for a package)."""
    return structural(ctx, attempt_view(ctx, attempt))


def problems_text(problems: list[str]) -> str:
    """What the builder is told about structural problems."""
    return ("the package check found these problems in the package, before running it:\n"
            + "\n".join(f"- {problem}" for problem in problems))


def _prepass_smoke(ctx: Any, view: Path, guard: Path) -> BaseException | None:
    """Smoke on one sample as a fail-fast gate before the full check.

    Returns ``None`` when the smoke passed or could not run (the full check
    handles infrastructure issues), or the exception when the mode itself
    failed (``smoke.json`` written with ``sandboxed=True, ok=False``), a write into the
    person's input included: this run is over before any other window opens, so only its
    own window can tell the file it wrote from the person's.
    """
    import shutil
    from refactory_dsh import create_ops
    from refactory_dsh.budgets import BudgetExhausted
    from refactory_dsh.run import BuildLoopStop

    saved = ctx.knobs.get("smoke_items")
    ctx.knobs["smoke_items"] = 1
    smoke_dir = ctx.workdir / "smoke"
    before = set(smoke_dir.iterdir()) if smoke_dir.is_dir() else set()
    try:
        create_ops.smoke(ctx, project=view, guard=guard / "prepass-smoke")
        for d in (smoke_dir.iterdir() if smoke_dir.is_dir() else ()):
            if d not in before:
                shutil.rmtree(d, ignore_errors=True)
        return None
    except (BudgetExhausted, BuildLoopStop):
        raise
    except _input_guard.InputChanged as exc:
        # Found, so on the run's record as blamed, whether or not the smoke wrote a receipt
        # (a harness incident's rerun is checked after the smoke's own run).
        return exc
    except Exception as exc:
        receipt = ctx.read_json("smoke.json", {}) or {}
        if receipt.get("ok") is False and receipt.get("sandboxed"):
            return exc
        return None
    finally:
        if saved is not None:
            ctx.knobs["smoke_items"] = saved
        else:
            ctx.knobs.pop("smoke_items", None)


def check(ctx: Any, *, attempt: str = "", beside_reviews: bool = False) -> Any:
    """The whole package check on the attempt's commit, as a `SandboxResult`.

    The structural check first; then, for a self-check, a fail-fast prepass: the smoke on
    one sample (`_prepass_smoke`), which catches a crash in seconds instead of after the
    full 20-minute check.  Only when the prepass passes does the full check run.

    The full check runs the smoke, the empty-input run and the adversarial cases at once,
    each in its own input-guard window (`_run_stages`).  Beside the reviews, a passing
    self-check of the same tree stands for them (`_reusable`), and only a case it did not
    judge runs. See the module's docstring for what passes, what goes back to the builder,
    and what is raised.

    ``beside_reviews`` (the check in the review fork, `design_ops.check_beside_reviews`):
    the QA director's own live runs run here too (`qa_cases`), as QA runs beside it.
    """
    from refactory_dsh import adversarial, create_ops
    from refactory_dsh.budgets import BudgetExhausted
    from refactory_dsh.run import BuildLoopStop
    from refactory_dsh.sandbox import SandboxResult

    attempt = attempt or uuid.uuid4().hex
    started = time.monotonic()
    view = attempt_view(ctx, attempt)

    def result(ok: bool, detail: str, **payload: Any) -> SandboxResult:
        return SandboxResult(ok=ok, returncode=0 if ok else 1, stdout=detail,
                             elapsed_s=round(time.monotonic() - started, 3),
                             payload={"view": str(view), **payload})

    # No receipt of an earlier attempt may stand beside this attempt's evidence, and no
    # earlier self-check's pass for the check beside the reviews to reuse.
    create_ops.archive_receipts(ctx)
    if attempt.endswith(SELF_CHECK):
        (Path(ctx.workdir) / ACCEPT / SELF_CHECK_PASS).unlink(missing_ok=True)
    problems = structural(ctx, view)
    if problems:
        return result(False, problems_text(problems), stage="structure", problems=problems,
                      gate=structural_gate(problems))
    from refactory_dsh import package_env, registry
    name = str(ctx.facts["name"])
    package_env.ensure(registry.workspace_root(view) / name)
    literal = literal_advice(ctx, view)
    self_check = attempt.endswith(SELF_CHECK)
    guard = view.parent / f"{attempt}.guard"
    # Fail-fast prepass: a self-check runs the smoke on one sample first. A crash here
    # returns the fix-up in seconds, before the full check would spend minutes on every
    # stage. The full check re-runs the smoke with all samples when the prepass passes.
    if self_check:
        prepass_exc = _prepass_smoke(ctx, view, guard)
        if prepass_exc is not None:
            prepass_elapsed = round(time.monotonic() - started, 3)
            action, detail = create_ops.smoke_failure(ctx, prepass_exc,
                                                      guard=guard / "prepass-smoke")
            if action == "halt":
                raise BuildLoopStop(detail) from prepass_exc
            return result(False, detail, stage="smoke",
                          prepass=True, prepass_elapsed_s=prepass_elapsed,
                          gate=_gate_for("smoke", prepass_exc))
    reused = None if self_check else _reusable(ctx, guard)
    kept: list[dict[str, Any]] = []
    only: set[str] | None = None
    if reused is not None:
        # The self-check ran the smoke, the empty-input run and the adversarial cases on
        # this very tree, with the same samples and settings, and the person's input is as
        # it was then. A case it did not judge (one declared since, or one that could not
        # run) runs here.
        for name, receipt in reused["receipts"].items():
            ctx.write_json(name, receipt)
        judged = (reused["receipts"].get(adversarial.RECEIPT) or {}).get("cases") or []
        kept = [case for case in judged if case.get("ran", True) and case.get("status")]
        only = _declared_cases(ctx, view) - {str(case.get("name")) for case in kept}
    reuse = {"reused_from": reused["attempt"]} if reused is not None else {}
    from refactory_dsh import secrets as _secrets
    _pkg_root = registry.workspace_root(view) / str(ctx.facts["name"])
    _has_secrets = bool(_secrets.declared(_pkg_root))
    _had_dummy = os.environ.get(_secrets.DUMMY_ENV)
    if _has_secrets:
        os.environ[_secrets.DUMMY_ENV] = "1"
    also: list[tuple[str, BaseException]] = []
    try:
        stage, exc, who = _run_stages(ctx, view, guard, smoke=reused is None, only=only,
                                      kept=kept, advice=True,
                                      qa=beside_reviews and not self_check, also=also)
    finally:
        if _had_dummy is None:
            os.environ.pop(_secrets.DUMMY_ENV, None)
        else:
            os.environ[_secrets.DUMMY_ENV] = _had_dummy
    if exc is not None:
        if isinstance(exc, (BudgetExhausted, BuildLoopStop)):
            raise exc
        from refactory_dsh import sandbox

        if isinstance(exc, sandbox.ModelKeyMissing):
            # The person's environment, said as it is: nothing for the builder to fix,
            # and not a fault in refactory's own check.
            raise BuildLoopStop(str(exc)) from exc
        if _is_platform_error(exc):
            raise BuildLoopStop(
                f"platform error in {stage}: {type(exc).__name__}: {exc}"
            ) from exc
        action, detail = create_ops.smoke_failure(ctx, exc, guard=guard / stage, who=who)
        if action == "halt":
            raise BuildLoopStop(detail) from exc
        # In memory only, for the send-back's headline (`design_ops._package_self_check`).
        headline = after_smoke_says(stage, exc)
        if headline:
            reuse = {**reuse, "headline": headline}
        if also:
            # Every stage's finding in one send-back, not one a round, and the evidence
            # on record is that whole message.
            from refactory_dsh import authoring_evidence

            found = [(stage, exc, detail), *((other, raised, str(raised))
                                             for other, raised in also)]
            detail = findings_text(sorted(found, key=lambda entry: STAGES.index(entry[0])))
            authoring_evidence.record(ctx, {
                "status": "code_failure", "detail": detail,
                "smoke": ctx.read_json("smoke.json", {}),
                "revision": ctx.read_json("revision.json", None)})
        # One gate a send-back: of every finding it lists, the first in `GATES`.
        gate = first_gate([_gate_for(stage, exc),
                           *(_gate_for(other, raised) for other, raised in also)])
        return result(False, detail, stage=stage, gate=gate, **reuse)
    if reused is not None:
        # The self-check's platform findings on this very tree stay the attempt's: a mode
        # that passed a case here and failed it there is wrong on it (c1_rc5_1210_1246).
        from refactory_dsh import platform_cases

        platform_cases.carry(ctx, reused.get("platform_cases"), str(reused.get("attempt") or ""))
    smoke = ctx.read_json("smoke.json", {}) or {}
    empty = ctx.read_json("empty-input.json", {}) or {}
    cases = ctx.read_json(adversarial.RECEIPT, {}) or {}
    probe = ctx.read_json("probe.json", {}) or {}
    platform = ctx.read_json("platform-cases.json", {}) or {}
    authored = ctx.read_json("authored-cases.json", {}) or {}
    adversarial_detail = cases.get("status") or "none declared"
    if cases.get("status") == "inconclusive":
        inconclusive_cases = [c for c in cases.get("cases", []) if c.get("status") == "inconclusive"]
        if inconclusive_cases:
            names = "; ".join(f"{c.get('name', '?')}: {c.get('reason', '?')}" for c in inconclusive_cases)
            adversarial_detail = f"inconclusive ({names})"
    elif cases.get("status") == "unjudged":
        unjudged = cases.get("unjudged_cases") or []
        if unjudged:
            names = "; ".join(f"{c.get('name', '?')}: {c.get('reason', '?')}" for c in unjudged)
            adversarial_detail = f"unjudged (draft: {names})"
        else:
            adversarial_detail = "unjudged (draft)"
    detail = (f"the package check passed: the structure is sound; the smoke of "
              f"{smoke.get('mode')} finished (score {smoke.get('score')}); the empty-input "
              f"check: {empty.get('status') or 'not run'}; the adversarial cases: "
              f"{adversarial_detail}; the input probe: "
              f"{probe.get('status') or 'not run'}; the platform's cases: "
              f"{platform.get('status') or 'not run'}"
              + (f"; the success author's cases (advice for the person): "
                 f"{authored.get('status')}" if authored.get("status") else ""))
    if self_check:
        _keep_pass(ctx, attempt, guard, detail)
    if reused is not None:
        ran_here = len(only or ())
        detail += (f" (the smoke, the empty-input run and the adversarial cases were the "
                   f"self-check's, {reused['attempt']}, on the same commit"
                   + (f"; {ran_here} case(s) it had not judged ran here" if ran_here else "")
                   + ")")
    return result(True, detail, stage="pass", smoke=smoke, empty_input=empty,
                  adversarial=cases, platform_cases=platform, authored_cases=authored,
                  literal_matches=literal, **reuse)


#: The package check's runs of the mode, each in its own input-guard window, in the order
#: their failures are reported. ``qa``: the QA director's own live runs, beside the
#: reviews only (`qa_cases`).
STAGES = ("smoke", "empty-input", "adversarial", "probe", "claim", "platform", "authored",
          "qa")

#: Each stage's receipt, which says when the person's input changed in its window.
_RECEIPTS = {"smoke": "smoke.json", "empty-input": "empty-input.json",
             "adversarial": "adversarial.json", "probe": "probe.json",
             "claim": "claim-check.json", "platform": "platform-cases.json",
             "authored": "authored-cases.json", "qa": "qa-live-runs.json"}

#: Each stage's input-guard windows under the guard folder: its own name, except the
#: platform's cases, which run in two groups (`platform_cases.WINDOWS`).
_STAGE_WINDOWS = {"platform": ("platform", "platform-holds")}


def _mark_input_changed(ctx: Any, stage: str, exc: Any) -> None:
    """Record on ``stage``'s receipt that the person's input changed in its window, as the
    stage records it when it checks its own window."""
    name = _RECEIPTS[stage]
    receipt = ctx.read_json(name, {}) or {}
    ctx.write_json(name, {**receipt, "ok": False, "status": "input_changed",
                          "error": str(exc), "changes": exc.changes})


def _declared_cases(ctx: Any, view: Path) -> set[str]:
    """The names of the adversarial cases the attempt's package declares."""
    from refactory_dsh import adversarial, registry

    try:
        cases = adversarial.load(registry.workspace_root(view) / str(ctx.facts["name"])) or []
    except ValueError:
        return set()
    return {str(case.get("name")) for case in cases}


def _run_stages(ctx: Any, view: Path, guard: Path, *, smoke: bool, only: set[str] | None,
                kept: list[dict[str, Any]], advice: bool = False, qa: bool = False,
                also: list[tuple[str, BaseException]] | None = None
                ) -> tuple[str, BaseException | None, str]:
    """Run the smoke, the empty-input run and the adversarial cases at once, each in its
    own window under ``guard`` (`STAGES`): the check takes as long as the slowest, not
    their sum (d2_m3: a case ran 1180 s). The cases are judged against the smoke's score
    once both are done (`create_ops.judge_adversarial`).

    The mode is described, and its agent nodes read, once, before any run starts, for all
    of them. When it cannot be described up front, the smoke runs first and the others run
    on the mode it found, as before the runs ran at once; they never go unrun for it. When
    the smoke fails (or a budget runs out), the others are stopped (`sandbox.CANCEL`), not
    waited for; the smoke runs to its end when another fails. Every window is checked
    against the person's input once all runs have ended, in `STAGES` order: a write the runs all saw is blamed once (`input_guard.check`
    keeps what it found), one a later window alone saw is still found, and a write found
    with more than one run going is named as any of the runs' (`WINDOWS` ``runs``).

    ``smoke`` False (a reused self-check's smoke and empty-input run, restored) runs only
    the cases named in ``only`` and keeps the reused verdicts ``kept``. ``qa`` (the check
    beside the reviews, never a self-check: QA does not exist yet) also runs the QA
    director's own cases (`qa_cases.run`). Returns the stage
    whose failure the builder is told, its exception and who the failure names (empty for
    the stage's own window), or ``("", None, "")``: a budget run out first, then a write
    into the person's input (one found again after a fix first), then the first failure
    in `STAGES` order.

    ``also`` is filled with the other stages' findings, in `STAGES` order, when the
    failure told is a stage's own (never beside a budget run out or a write into the
    person's input): the builder gets them all in one send-back (`findings_text`), not
    one a round. Only a typed finding is one (`FINDINGS`): a stage stopped because the
    smoke failed, or one that crashed, says nothing sure about the mode."""
    import threading

    from refactory_dsh import (claim_check, create_ops, hygiene, input_guard, platform_cases,
                               qa_cases, sandbox, success_author)
    from refactory_dsh import outcomes as claim_outcomes

    name = str(ctx.facts["name"])
    # Set when the smoke has ended, whatever its end: the platform's already-holds cases
    # run on its change, so they wait for it (`platform_cases.run`).
    smoke_done = threading.Event()
    if not smoke:
        smoke_done.set()  # the self-check's smoke, restored: its change is there already
    # The success author's cases run where the advice does, once it was started.
    authored = advice and bool(success_author.status(success_author.root(ctx.workdir)))
    try:
        agent_nodes = create_ops._agent_nodes(name, view, strict=True)
    except ValueError as exc:
        return "smoke", exc, ""
    identifier, described = "", None
    if smoke:
        found = sandbox.describe_package(name, project=view)
        if found.ok and found.payload.get("ids"):
            identifier = str(found.payload["ids"][0])
            timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
            described = create_ops.describe_for_guard(identifier, view, timeout_s=timeout_s)
    else:
        record = ctx.read_json("smoke.json", {}) or {}
        identifier, described = str(record.get("mode") or ""), record.get("described")

    key = claim_check.new_key()

    def smoke_job() -> Any:
        try:
            ran = create_ops.smoke(ctx, project=view, guard=guard / "smoke",
                                   described=described, check_input=False,
                                   agent_nodes=agent_nodes,
                                   env={claim_outcomes.KEY_ENV: key})
            claim_check.check_before(ctx, key=key)
            hygiene.check_smoke(ctx)
            return ran
        finally:
            smoke_done.set()

    def mode_jobs(mode: str, about: Any) -> dict[str, Any]:
        from refactory_dsh import input_probe

        jobs: dict[str, Any] = {}
        if smoke:
            jobs["empty-input"] = lambda: create_ops.check_empty_input(
                ctx, project=view, guard=guard / "empty-input", identifier=mode,
                check_input=False, agent_nodes=agent_nodes)
            # The mode's input scripts swapped for a probe (d1_m3: a reproducer run on the
            # person's folder): a run only when the mode is given a script.
            jobs["probe"] = lambda: input_probe.run_probe(
                ctx, project=view, guard=guard / "probe", identifier=mode, described=about,
                agent_nodes=agent_nodes)
        if smoke and claim_check.claim_knob(ctx):
            jobs["claim"] = lambda: claim_check.run_satisfied(
                ctx, project=view, guard=guard / "claim", identifier=mode,
                check_input=False, agent_nodes=agent_nodes,
                smoke_done=smoke_done)
        if only is None or only:
            jobs["adversarial"] = lambda: create_ops.run_adversarial(
                ctx, project=view, guard=guard / "adversarial", identifier=mode,
                described=about, only=only, check_input=False, agent_nodes=agent_nodes)
        if advice and authored:
            # The success author's cases (C55), once its cases are ready: synthetic cases
            # are advisory; expected-answer cases (the brief's own answers) are a fix-up.
            jobs["authored"] = lambda: success_author.run_cases(
                ctx, project=view, guard=guard, identifier=mode, described=about,
                agent_nodes=agent_nodes)
        if advice and platform_cases.enabled(ctx):
            # The platform's own cases (C58), beside the smoke: a finding never sends the
            # build back by itself; the judges account for it (`platform_cases.findings`).
            jobs["platform"] = lambda: platform_cases.run(
                ctx, project=view, guard=guard, identifier=mode, described=about,
                agent_nodes=agent_nodes, smoke_done=smoke_done)
        if qa:
            # The QA director's own live runs (C62): its inputs, run here behind the
            # shield, beside it; advisory, judged by QA (`qa_cases`).
            jobs["qa"] = lambda: qa_cases.run(
                ctx, project=view, guard=guard, identifier=mode, described=about,
                agent_nodes=agent_nodes)
        return jobs

    ran: list[str] = []
    outcomes: dict[str, Any] = {}
    failures: dict[str, BaseException] = {}
    triggers: list[str] = []
    if smoke and not identifier:
        # Not described up front: the smoke first, then the rest on the mode it ran.
        _pool(ctx, {"smoke": smoke_job}, ran, outcomes, failures, triggers)
        record = ctx.read_json("smoke.json", {}) or {}
        mode = str(record.get("mode") or "")
        if "smoke" not in failures:
            if mode:
                _pool(ctx, mode_jobs(mode, record.get("described")), ran, outcomes,
                      failures, triggers)
            else:
                failures["empty-input"] = ValueError(
                    "the smoke passed but did not say which mode it ran, so the empty-input "
                    "run and the adversarial cases could not run")
    elif identifier:
        _pool(ctx, {**({"smoke": smoke_job} if smoke else {}),
                    **mode_jobs(identifier, described)}, ran, outcomes, failures, triggers)
    elif not smoke and (only is None or only or advice):
        failures["adversarial"] = ValueError(
            "the reused smoke did not say which mode it ran, so the adversarial cases could "
            "not run")
    # The person's input, against each window, once every run has ended.
    for stage in STAGES:
        for window in (guard / name for name in _STAGE_WINDOWS.get(stage, (stage,))):
            if stage not in ran or not (window / input_guard.BASELINE_FILE).is_file():
                continue
            try:
                input_guard.check(ctx.workdir, at=window)
            except input_guard.InputChanged as exc:
                _mark_input_changed(ctx, stage, exc)
                if not isinstance(failures.get(stage), input_guard.InputChanged) or exc.repeated:
                    failures[stage] = exc
    budget = [stage for stage in STAGES if _budget_ran_out(failures.get(stage))]
    if budget:
        return budget[0], failures[budget[0]], ""
    person = [stage for stage in STAGES if isinstance(
        failures.get(stage), (input_guard.InputChanged, input_guard.InputCopyFailed))]
    person.sort(key=lambda stage: not getattr(failures[stage], "repeated", False))
    if person:
        return person[0], failures[person[0]], WINDOWS["runs"] if len(ran) > 1 else ""
    if "adversarial" in ran and "adversarial" not in failures and "smoke" not in failures:
        # The cases ran to their end beside a smoke that passed: judged against its score
        # whatever else failed, so a false success there is told with the rest.
        smoke_score = (ctx.read_json("smoke.json", {}) or {}).get("score")
        try:
            adv_receipt = create_ops.judge_adversarial(ctx, outcomes.get("adversarial"),
                                                       smoke_score=smoke_score, kept=kept)
            # Unjudged cases: when every declared case ended inconclusive (platform
            # failures, timeouts), re-run them once — only when nothing else failed,
            # since a failed attempt is going back anyway.
            if (isinstance(adv_receipt, dict) and adv_receipt.get("status") == "unjudged"
                    and not failures):
                retry_outcome = create_ops.run_adversarial(
                    ctx, project=view, guard=guard / "adversarial",
                    identifier=identifier or str((ctx.read_json("smoke.json", {})
                                                  or {}).get("mode") or ""),
                    described=described, only=only, check_input=False,
                    agent_nodes=agent_nodes)
                if retry_outcome is not None:
                    # The re-run ran after the windows above were read: the person's
                    # input is checked against the cases' window again, before anything
                    # is judged, so a write the re-run made goes back as any other does.
                    window = guard / "adversarial"
                    if (window / input_guard.BASELINE_FILE).is_file():
                        try:
                            input_guard.check(ctx.workdir, at=window)
                        except input_guard.InputChanged as changed:
                            _mark_input_changed(ctx, "adversarial", changed)
                            return "adversarial", changed, ""
                    again = create_ops.judge_adversarial(ctx, retry_outcome,
                                                         smoke_score=smoke_score, kept=kept)
                    if isinstance(again, dict) and again.get("status") == "unjudged":
                        # Said by the delivery: these cases were run twice.
                        ctx.write_json(_RECEIPTS["adversarial"], {**again, "rerun": True})
        except Exception as exc:  # noqa: BLE001 - a finding, judged as the smoke gate's
            if _budget_ran_out(exc):
                raise
            if isinstance(exc, FINDINGS) or not failures:
                failures["adversarial"] = exc
    failed = ([stage for stage in STAGES if stage in triggers]
              or [stage for stage in STAGES if stage in failures])
    if failed:
        if also is not None:
            also.extend((stage, failures[stage]) for stage in STAGES
                        if stage in failures and stage != failed[0]
                        and isinstance(failures[stage], FINDINGS))
        return failed[0], failures[failed[0]], ""
    if advice:
        # Never a send-back by itself (`platform_cases`): recorded, and a finding the
        # judges account for.
        smoke_score = (ctx.read_json("smoke.json", {}) or {}).get("score")
        platform_cases.judge(ctx, outcomes.get("platform"), smoke_score=smoke_score)
    return "", None, ""


def after_smoke_says(stage: str, found: BaseException | None) -> str:
    """The send-back's headline when the smoke stage's failure is a check made after the
    run on the brief's samples passed (the claim's evidence, the change's scope); empty
    for any other failure, whose headline `stage_says` reads from the stage's receipt."""
    from refactory_dsh import claim_check, hygiene

    if stage != "smoke" or not isinstance(found, (claim_check.Finding, hygiene.Finding)):
        return ""
    said = AFTER_SMOKE_SAYS["claim" if isinstance(found, claim_check.Finding) else "scope"]
    reason = str((getattr(found, "receipt", None) or {}).get("reason") or "")
    return f"{said}: {reason}" if reason else said


def findings_text(found: list[tuple[str, BaseException | None, str]]) -> str:
    """What the builder is told when more than one stage of the package check found
    something: every finding in one message, so one round can fix them all. Each is the
    finding's own text, as it is told alone (what failed and its fix), then its evidence
    file. A reach's fix is given once: a later reach with the same fix says only what
    reached where. ``found`` is ``(stage, exception, text)`` in `STAGES` order.
    `repair_budget` reads the findings back from this shape (`repair_budget.LISTED`)."""
    lines = [f"the package check found {len(found)} problems in its runs of the mode; fix "
             "all of them in this round:"]
    told: set[str] = set()
    for number, (stage, exc, text) in enumerate(found, 1):
        if isinstance(exc, _reach_scan.ReachedOutside):
            fix = _reach_scan._remediation(exc.findings)
            if fix in told and text.endswith(fix):
                text = text[:-len(fix)].rstrip() + " The fix is the one given above"
            told.add(fix)
        # One block a finding: no blank line inside it.
        body = "\n".join(line for line in text.splitlines() if line.strip())
        lines += ["", f"{number}. {body}",
                  f"   evidence: {_RECEIPTS.get(stage, stage)} in the run directory"]
    return "\n".join(lines)


def literal_advice(ctx: Any, view: Path) -> list[str]:
    """String literals of the package's code that its own adversarial cases' text holds
    and the brief, the design and the sample do not (`adversarial.literal_matches`, C58):
    a warning for the person, never a finding, since a migrator rightly names the old
    form it migrates."""
    from refactory_dsh import adversarial, create_ops, registry, target_guard

    root = registry.workspace_root(view) / str(ctx.facts["name"])
    if not root.is_dir():
        return []
    brief = ctx.read_json("brief.json", {}) or {}
    allowed = [json.dumps(brief), ctx.read_text("design.md") if ctx.exists("design.md") else ""]
    samples = [Path(str(value)) for value in create_ops._smoke_samples(ctx).values()
               if str(value).strip()]
    allowed.append(adversarial._texts([path for path in samples if path.exists()]))
    hits = adversarial.literal_matches(root, cases=[root / adversarial.FILE, root / "fixtures"],
                                       allowed="\n".join(allowed))
    if hits:
        target_guard.warn("the package's code holds text of its own adversarial "
                          "cases word for word, which a tool that answers its cases by "
                          "their words would: " + "; ".join(hits[:5]))
    return hits



def _is_platform_error(exc: BaseException) -> bool:
    """Whether ``exc`` is an unexpected crash in refactory's own check code, not a
    finding the mode's run produced. Known finding types (expected-answer mismatches,
    adversarial cases, input-guard violations, etc.) are legitimate send-backs; anything
    else (PermissionError, OSError, unexpected crashes) is a platform error that must
    stop the run, never reach the builder."""
    return not isinstance(exc, (*FINDINGS, _input_guard.InputChanged,
                                _input_guard.InputCopyFailed, ValueError))


def _budget_ran_out(exc: BaseException | None) -> bool:
    from refactory_dsh.budgets import BudgetExhausted

    return isinstance(exc, BudgetExhausted)


def _pool(ctx: Any, jobs: dict[str, Any], ran: list[str], outcomes: dict[str, Any],
          failures: dict[str, BaseException], triggers: list[str]) -> None:
    """Run ``jobs`` at once, each in its own copy of this context with one cancel event
    (`sandbox.CANCEL`); when the smoke fails, or a budget runs out, set it so the others'
    runs stop rather than being waited for. Fills ``ran``, ``outcomes``, ``failures`` and
    ``triggers``, the stages whose failure stopped the others."""
    import contextvars
    import threading
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

    from refactory_dsh import sandbox

    if not jobs:
        return
    cancel = threading.Event()
    token = sandbox.CANCEL.set(cancel)
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {pool.submit(contextvars.copy_context().run, job): stage
                       for stage, job in jobs.items()}
            ran.extend(jobs)
            pending = set(futures)
            while pending:
                done, pending = wait(pending, return_when=FIRST_EXCEPTION)
                failed = {futures[future]: future.exception() for future in done
                          if future.exception() is not None}
                if not cancel.is_set() and ("smoke" in failed or any(
                        _budget_ran_out(exc) for exc in failed.values())):
                    # The smoke's failure is what the builder is told, so the empty-input
                    # run and the cases are moot; a budget run out stops everything. Not
                    # the other way round: a failing case leaves the smoke to finish, as
                    # the smoke's result is the first thing the builder needs.
                    triggers.extend(stage for stage in STAGES if stage in failed)
                    cancel.set()
            for future, stage in futures.items():
                try:
                    outcomes[stage] = future.result()
                except BaseException as exc:  # noqa: BLE001 - judged by the caller, in order
                    failures[stage] = exc
    finally:
        sandbox.CANCEL.reset(token)


#: The model route fields a smoke's model calls depend on (`DshModelClient.context`).
from refactory_dsh.worker_config import FIELDS as _ROUTE_FIELDS


def _model_route(ctx: Any) -> dict[str, Any]:
    """The run's model route as the smoke takes it (`create_ops._model_context`)."""
    from refactory_dsh import create_ops

    try:
        context = create_ops._model_context(ctx)
    except Exception as exc:  # noqa: BLE001 - a route that cannot be read is its own value
        return {"unreadable": type(exc).__name__}
    return {name: context.get(name) for name in _ROUTE_FIELDS}


def _linked_state(ctx: Any) -> str:
    """A digest of the files a project view links in from the person's project that the
    package can load: its profiles and its other packages (their Tasks among them), by
    path, size and modification time. The run directories beside them are left out."""
    import hashlib

    from refactory_dsh import registry
    from refactory_dsh.paths import project_for_nodes
    from refactory_dsh.profiles import PROFILE_ROOT

    project = Path(project_for_nodes()).absolute()
    name = str(ctx.facts.get("name") or "")
    packages = project / registry.WORKSPACE
    roots = [project / PROFILE_ROOT, *(sorted(entry for entry in packages.iterdir()
                                              if entry.name != name)
                                       if packages.is_dir() else ())]
    digest = hashlib.sha256()
    for root in roots:
        for path in sorted(root.rglob("*")) if root.is_dir() else [root]:
            if "__pycache__" in path.parts or not path.is_file():
                continue
            found = path.stat()
            digest.update(f"{path}\0{found.st_size}\0{found.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _run_key(ctx: Any) -> dict[str, Any] | None:
    """What a package check's smoke, empty-input run and adversarial cases depend on,
    besides the person's input: the tree of the commit, the brief, the samples, the
    settings the smoke reads, the model route, and the files the view links in from the
    person's project. None for a run without a worktree, whose files have no tree to
    compare."""
    from refactory_dsh import build_loop, create_ops, worktree

    found = worktree.recorded(ctx.workdir)
    if found is None:
        return None
    commit = str(ctx.facts.get("commit") or found.head)
    try:
        tree = worktree.git(Path(found.path), "rev-parse", f"{commit}^{{tree}}").strip()
    except ValueError:
        return None
    return {"tree": tree, "brief": ctx.read_json("brief.json", {}) or {},
            "samples": create_ops._smoke_samples(ctx),
            "knobs": {name: ctx.knob(name, None) for name in build_loop.PACKAGE_CHECK_KNOBS},
            "route": _model_route(ctx), "linked": _linked_state(ctx)}


def _keep_pass(ctx: Any, attempt: str, guard: Path, detail: str) -> None:
    """Keep what a passing self-check ran on and found (`SELF_CHECK_PASS`): its key, the
    input baseline each of its windows started from (the smoke's, the empty-input run's,
    the cases', a case's knob outside the package included), and its receipts, which the
    check beside the reviews archives when it starts."""
    from refactory_dsh import input_guard

    key = _run_key(ctx)
    path = Path(ctx.workdir) / ACCEPT / SELF_CHECK_PASS
    windows = {stage: guard / stage for stage in STAGES
               if (guard / stage / input_guard.BASELINE_FILE).is_file()}
    if key is None or "smoke" not in windows:
        path.unlink(missing_ok=True)
        return
    receipts = {name: ctx.read_json(name, None) for name in REUSED_RECEIPTS if ctx.exists(name)}
    from refactory_dsh import platform_cases

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "attempt": attempt, "key": key, "receipts": receipts, "detail": detail,
        # Not reused: the check beside the reviews runs the platform's cases again, and
        # keeps what these found (`platform_cases.carry`).
        "platform_cases": ctx.read_json(platform_cases.RECEIPT, None)
        if ctx.exists(platform_cases.RECEIPT) else None,
        "windows": {stage: {"window": str(window),
                            "inputs": input_guard.baseline(ctx.workdir, [], at=window)}
                    for stage, window in windows.items()}}))


def _reusable(ctx: Any, guard: Path) -> dict[str, Any] | None:
    """The self-check's pass (`_keep_pass`) when the check may stand on it: the same tree,
    brief, samples and settings, and the person's input as each of its windows found it (a
    fresh baseline of the same inputs, in ``<guard>/reuse/<stage>``, equal to the
    self-check's). None otherwise, and the check runs everything itself."""
    from refactory_dsh import input_guard

    kept = _json(Path(ctx.workdir) / ACCEPT / SELF_CHECK_PASS)
    key = _run_key(ctx)
    if not kept or key is None or kept.get("key") != key or not kept.get("windows"):
        return None
    for stage, found in kept["windows"].items():
        inputs = input_guard._load_inputs(Path(ctx.workdir), at=Path(found["window"]))
        window = guard / "reuse" / stage
        window.mkdir(parents=True, exist_ok=True)
        if input_guard.window_baseline(Path(ctx.workdir), window, inputs) != found["inputs"]:
            return None
    return kept


# ── the review rounds' input windows ─────────────────────────────────────────────────

#: The input-guard windows a package attempt's runs are judged in, by who ran the package
#: there: the check's own (``smoke``, ``empty-input``, ``adversarial``), the review round (``reviews``: the three reviews, the
#: verifier and the early asks judge, opened by ``prepare_check`` and closed by
#: ``gate_check``), and the judging after it (``judging``: the probe rerun, the QA judge and
#: the overwatch, opened by ``gate_check`` and closed by ``gate_judges``). Each is what
#: its step is told, for the builder.
WINDOWS = {
    "smoke": "the smoke run",
    # The check's runs at once (`_run_stages`): a write into the person's input seen by
    # their overlapping windows could be any one's.
    "runs": ("one of the package check's runs (the smoke, the empty-input run, the "
             "adversarial cases and the input probe ran at once)"),
    "empty-input": "the empty-input run",
    "adversarial": "the adversarial cases' run",
    "probe": "the input-probe run",
    "claim": "the claim-already-satisfied run",
    "platform": "the platform's own cases' run (crash and noisy baseline)",
    "platform-holds": "the platform's own cases' run on the smoke's result",
    "authored": "the success author's cases' run",
    "qa": "the QA director's live runs",
    "reviews": "a review run of the package",
    "judging": ("a run of the package after the reviews (a probe rerun, the QA judge or "
                "the overwatch)"),
}


def _window(ctx: Any, attempt: str, stage: str) -> Path:
    return view_root(ctx, attempt).parent / f"{attempt}.guard" / stage


def review_inputs(ctx: Any, view: Path) -> list[Any]:
    """The person's inputs a run of the package in ``view`` could reach, resolved exactly
    as its smoke resolves them (`create_ops.guarded_inputs`: declared inputs by sample or
    default, input-like folders an undeclared knob defaults to, data-node sources). A
    package that cannot be described there gets the inputs the brief names alone."""
    from refactory_dsh import create_ops, input_guard, sandbox
    from refactory_dsh.paths import project_for_nodes

    name = str(ctx.facts["name"])
    timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    described = sandbox.describe_package(name, project=view)
    if described.ok and described.payload.get("ids"):
        return create_ops.guarded_inputs(ctx, described.payload["ids"][0], view,
                                         timeout_s=timeout_s)
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input")
                     or create_ops.declared_inputs(ctx.knob("requires_input", "")))
    return input_guard.resolve("", project_for_nodes(), None,
                               samples=create_ops._smoke_samples(ctx), declared=declared,
                               run_root=Path(ctx.workdir))


def open_window(ctx: Any, attempt: str, stage: str) -> None:
    """Take the baseline of the person's input that the attempt's ``stage`` (`WINDOWS`) is
    judged against (`input_guard.window_baseline`), with the inputs the review round
    resolved (`review_inputs`, recorded in its own window)."""
    from refactory_dsh import input_guard

    reviews = _window(ctx, attempt, "reviews")
    inputs = input_guard._load_inputs(Path(ctx.workdir), at=reviews)
    window = _window(ctx, attempt, stage)
    window.mkdir(parents=True, exist_ok=True)
    input_guard.window_baseline(Path(ctx.workdir), window, inputs)


def open_review_window(ctx: Any, attempt: str) -> str:
    """Open the attempt's review round (`design_ops.prepare_check`, just before it starts).

    The reviewers get a project view of the attempt of their own (`attempt_view`, apart
    from the check's), where the package runs as it would installed; its path is
    returned, for the ``package_view`` fact their prompts name. The person's inputs a run
    of the package could reach are resolved from that view (`review_inputs`), and the
    round's baseline of them is taken (`window_damage` reads it). The check's smoke takes
    its own windows (`check`); a write made while both run is blamed on whichever window
    is checked first, the smoke's, and once.
    """
    from refactory_dsh import input_guard

    if not attempt:
        return ""
    view = attempt_view(ctx, f"{attempt}.review")
    window = _window(ctx, attempt, "reviews")
    window.mkdir(parents=True, exist_ok=True)
    input_guard.window_baseline(Path(ctx.workdir), window, review_inputs(ctx, view))
    return str(view)


def window_damage(ctx: Any, attempt: str, stage: str) -> str:
    """What the attempt's ``stage`` (`WINDOWS`) wrote into the person's input, for the
    builder: a step that ran the package on the person's own input found a package that
    writes into it. Empty when nothing changed, or no window was opened. A write the build
    was already sent back for, made again, stops the run (`BuildLoopStop`), as the smoke
    gate stops it."""
    from refactory_dsh import input_guard
    from refactory_dsh.run import BuildLoopStop

    window = _window(ctx, attempt, stage)
    if not attempt or not (window / input_guard.BASELINE_FILE).is_file():
        return ""
    who = WINDOWS[stage]
    try:
        input_guard.check(Path(ctx.workdir), at=window)
    except input_guard.InputChanged as exc:
        if exc.repeated:
            raise BuildLoopStop(
                f"{input_guard.stop_notice(Path(ctx.workdir))}your input was written again "
                f"by {who} after the build went back for a fix "
                f"({'; '.join(exc.changes[:3])}), so the fix did not stop it (or something "
                f"else wrote there); {input_guard.what_to_do(exc.changes)}") from exc
        return (f"{who} modified the person's input: {'; '.join(exc.changes[:3])}. A created "
                "mode must never write into its input folders")
    return ""


def review_window_damage(ctx: Any, attempt: str) -> str:
    """`window_damage` of the attempt's review round (`design_ops.gate_check`)."""
    return window_damage(ctx, attempt, "reviews")


# ── the builder's self-check command ─────────────────────────────────────────────────


def install(workdir: Path, root: Path, prepared: dict[str, Any], facts: dict[str, Any]) -> None:
    """Put `COMMAND`, ``refactory-graph-op`` (`graph_op.install_command`), and
    ``python``/``python3`` that run refactory's interpreter, on the PATH of the clone that
    ``prepared`` describes (`clones.prepare`).

    Its inputs are written afresh on every dispatch: the package's name, the person's
    project, the clone, and what the package is held to, the approved contract included.
    """
    from refactory_dsh import create_ops, package_contract
    from refactory_dsh.paths import project_for_nodes

    root = Path(root)
    brief = _json(Path(workdir) / "brief.json")
    task_refs, requires_data = create_ops.bindings_from_brief(brief) or ([], False)
    context = {
        "name": str(facts.get("name") or ""),
        "project": str(project_for_nodes().absolute()),
        "path": str(prepared["path"]),
        "requires_data_node": bool(requires_data),
        "requires_task_refs": [str(ref) for ref in task_refs],
        "requires_input": [str(name) for name in brief.get("requires_input") or ()],
        "is_new": not str(facts.get("revision_of") or "").strip(),
        "keep": edit_keeps(SimpleNamespace(workdir=Path(workdir), facts=facts)),
        "requires_success": create_ops.adopt_success_check(workdir),
        "revision_of": str(facts.get("revision_of") or ""),
        # The contract the person approved, which the build's check holds the package to.
        "contract_draft": package_contract.read(workdir)[0],
    }
    (root / CONTEXT).write_text(json.dumps(context))
    from refactory_dsh.targeted_tests import BIN

    directory = root / BIN
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / COMMAND
    # refactory's own interpreter, isolated (-I), as `targeted_tests.install` writes its own.
    script.write_text(
        "#!/bin/sh\n"
        "# Written by refactory (package_check.py): checks the package the way the build's\n"
        "# check does, without running it or calling a model.\n"
        f"PYTHONDONTWRITEBYTECODE=1 exec {shlex.quote(sys.executable)} -I -m "
        f"refactory_dsh.package_check {shlex.quote(str(root / CONTEXT))} \"$@\"\n")
    script.chmod(0o755)
    # The package runs on refactory's interpreter, so the agent's `python` is that one: its
    # probes and checks import `refactory_dsh` for real. d2_m6's verifier, whose `python`
    # did not, stubbed it with an empty module and every probe crashed on the stand-in.
    for name in ("python", "python3"):
        shim = directory / name
        shim.write_text(
            "#!/bin/sh\n"
            "# Written by refactory (package_check.py): the package's interpreter, which\n"
            "# imports refactory_dsh.\n"
            f"exec {shlex.quote(sys.executable)} \"$@\"\n")
        shim.chmod(0o755)
    # `refactory-graph-op`: the outer loop's operators on the package's modes, as code.
    from refactory_dsh.graph_op import install_command

    install_command(directory)
    env = prepared.setdefault("env", {})
    ambient = env.get("PATH") or ""
    if str(directory) not in ambient.split(":"):
        env["PATH"] = f"{directory}:{ambient}" if ambient else str(directory)


def _json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def main(argv: list[str] | None = None) -> int:
    from refactory_dsh import create_ops
    from refactory_dsh.workspace import OWN

    parser = argparse.ArgumentParser(
        prog=COMMAND, description="Check your package the way the build's check does, "
        "without running it or calling a model: its files, README, graph and contracts.")
    parser.add_argument("context", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    context = _json(Path(args.context))
    name, clone = str(context.get("name") or ""), Path(str(context.get("path") or "."))
    if not name:
        print(f"{COMMAND}: this run names no package, so there is nothing to check.")
        return 2
    # `check_package` links the person's project in behind the view (`project_for_nodes`).
    os.environ["REFACTORY_PROJECT"] = str(context["project"])
    with tempfile.TemporaryDirectory(prefix="refactory-pkg-view-") as _view_tmp:
        view = build_view(Path(_view_tmp) / "view", name,
                          project=Path(context["project"]), source=clone)
        advice: list[str] = []
        problems = kept_problems(clone, context.get("keep") or ()) + create_ops.check_package(
            name, project_override=view,
            requires_data_node=bool(context.get("requires_data_node")),
            requires_task_refs=tuple(context.get("requires_task_refs") or ()),
            requires_input=tuple(context.get("requires_input") or ()),
            is_new=bool(context.get("is_new", True)),
            requires_adversarial=bool(context.get("is_new", True)),
            requires_success=context.get("requires_success") or None,
            contract_draft=context.get("contract_draft") or None, advice=advice)
    # What was a problem of a new package's README and is advice now: still said here,
    # where the builder reads it, and never a reason to fail.
    for line in advice:
        if isinstance(line, create_ops.MissingSections):
            print(f"{COMMAND}: advice (the build's check does not send it back): {line}")
    if problems:
        print(f"{COMMAND}: {len(problems)} problem(s) in {name}; the build's check would send "
              "it back for these:")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print(f"{COMMAND}: {name} passes the structural check. The build's check also runs it "
          "on the brief's samples, with its input empty, and on its adversarial cases.")
    return 0


if __name__ == "__main__":  # pragma: no cover - the command's entry point
    raise SystemExit(main())
