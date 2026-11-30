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
   warning. Only the check beside the reviews runs them, in its own input-guard window,
   so their minutes overlap the review round; the self-check before the reviews does not
   (a case can run for many minutes, and the builder would wait on it).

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

The builder runs the structural part itself before it hands over: ``refactory-package-check``
(`COMMAND`) is put on its clone's PATH (`install`, called by `clones.prepare`) and checks
the clone's working tree the same way, in seconds. The run then runs the structure, the
smoke and the empty-input run on each attempt as its self-check, before any review
(`design_ops._package_self_check`), so a mode that fails on the brief's samples goes back
to the builder as a fix-up; the adversarial cases are left to the check beside the
reviews.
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
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
#: The receipts a reused smoke and empty-input run stand for.
REUSED_RECEIPTS = ("smoke.json", "empty-input.json", "revision.json")
#: What the self-check is, in its record. The adversarial cases run beside the reviews.
SELF_CHECK_SAYS = ("the package check: its structure, then the mode run on the brief's "
                   "samples and with its input empty")
#: What the self-check found, by the stage of the package check that failed (`check`).
STAGE_SAYS = {
    "structure": "the package check found problems in its structure",
    "smoke": "the mode failed when run on the brief's samples",
    "empty-input": "the mode failed the run with its input empty",
}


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


def structural(ctx: Any, view: Path) -> list[str]:
    """`create_ops.check_package` on the view's package, with the run's requirements:
    everything wrong with it that is found without running it, as a list of reasons. An
    edit is also held to keeping the files it keeps (`kept_problems`)."""
    from refactory_dsh import create_ops, registry

    brief = ctx.read_json("brief.json", {}) or {}
    requirements = create_ops.package_requirements(ctx)
    name = str(ctx.facts["name"])
    try:
        inputs = tuple(brief.get("requires_input")
                       or create_ops.declared_inputs(ctx.knob("requires_input", "")))
        kept = kept_problems(registry.workspace_root(view) / name, edit_keeps(ctx))
        return kept + create_ops.check_package(
            name, project_override=view, requires_input=inputs,
            requires_adversarial=requirements["is_new"], **requirements)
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


def check(ctx: Any, *, attempt: str = "") -> Any:
    """The whole package check on the attempt's commit, as a `SandboxResult`.

    The structural check first; then, only when it passed, the smoke and the empty-input
    run, each in its own input-guard window (beside the reviews, a passing self-check's of
    the same tree stands for them: `_reusable`); then, beside the reviews only, the
    adversarial cases in a window of their own. The self-check (``attempt`` ending in
    `SELF_CHECK`) leaves the cases to the check beside the reviews, so the builder never
    waits on them. See the module's docstring for what passes, what goes back to the
    builder, and what is raised.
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
        return result(False, problems_text(problems), stage="structure", problems=problems)
    self_check = attempt.endswith(SELF_CHECK)
    guard = view.parent / f"{attempt}.guard"
    window = guard / "smoke"
    reused = None if self_check else _reusable(ctx, window)
    if reused is not None:
        # The self-check ran the smoke and the empty-input run on this very tree, with the
        # same samples and settings, and the person's input is as it was then.
        for name, receipt in reused["receipts"].items():
            ctx.write_json(name, receipt)
    reuse = {"reused_from": reused["attempt"]} if reused is not None else {}
    try:
        if reused is None:
            create_ops.smoke(ctx, project=view, guard=window)
            window = guard / "empty-input"
            create_ops.check_empty_input(ctx, project=view, guard=window)
        if not self_check:
            # Beside the reviews only, so a slow case overlaps the review round.
            window = guard / "adversarial"
            create_ops.check_adversarial(ctx, project=view, guard=window)
    except BudgetExhausted:
        raise
    except Exception as exc:  # noqa: BLE001 - judged as the smoke gate judges it
        action, detail = create_ops.smoke_failure(ctx, exc, guard=window)
        if action == "halt":
            raise BuildLoopStop(detail) from exc
        return result(False, detail, stage=window.name, **reuse)
    smoke = ctx.read_json("smoke.json", {}) or {}
    empty = ctx.read_json("empty-input.json", {}) or {}
    detail = (f"the package check passed: the structure is sound; the smoke of "
              f"{smoke.get('mode')} finished (score {smoke.get('score')}); the empty-input "
              f"check: {empty.get('status') or 'not run'}")
    if self_check:
        _keep_pass(ctx, attempt, guard / "smoke", detail)
        return result(True, detail + "; the adversarial cases run beside the reviews",
                      stage="pass", smoke=smoke, empty_input=empty)
    cases = ctx.read_json(adversarial.RECEIPT, {}) or {}
    detail += f"; the adversarial cases: {cases.get('status') or 'none declared'}"
    if reused is not None:
        detail += (f" (the smoke and the empty-input run were the self-check's, "
                   f"{reused['attempt']}, on the same commit)")
    return result(True, detail, stage="pass", smoke=smoke, empty_input=empty,
                  adversarial=cases, **reuse)


#: The model route fields a smoke's model calls depend on (`DshModelClient.context`).
_ROUTE_FIELDS = ("provider", "model", "worker_backend", "effort", "permission_mode",
                 "role_routes", "node_routes", "provider_config")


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
    """What a package check's smoke and empty-input run depend on, besides the person's
    input: the tree of the commit, the brief, the samples, the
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


def _keep_pass(ctx: Any, attempt: str, window: Path, detail: str) -> None:
    """Keep what a passing self-check ran on and found (`SELF_CHECK_PASS`): its key, the
    input baseline its smoke started from, and its receipts, which the check beside the
    reviews archives when it starts."""
    from refactory_dsh import input_guard

    key = _run_key(ctx)
    path = Path(ctx.workdir) / ACCEPT / SELF_CHECK_PASS
    if key is None or not (window / input_guard.BASELINE_FILE).is_file():
        path.unlink(missing_ok=True)
        return
    receipts = {name: ctx.read_json(name, None) for name in REUSED_RECEIPTS if ctx.exists(name)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"attempt": attempt, "key": key, "window": str(window),
                                "inputs": input_guard.baseline(ctx.workdir, [], at=window),
                                "receipts": receipts, "detail": detail}))


def _reusable(ctx: Any, window: Path) -> dict[str, Any] | None:
    """The self-check's pass (`_keep_pass`) when the check may stand on it: the same tree,
    brief, samples and settings, and the person's input as its smoke found it (a fresh
    baseline in the check's own smoke window, ``window``, equal to the self-check's).
    None otherwise, and the check runs the smoke and the empty-input run itself."""
    from refactory_dsh import input_guard

    kept = _json(Path(ctx.workdir) / ACCEPT / SELF_CHECK_PASS)
    key = _run_key(ctx)
    if not kept or key is None or kept.get("key") != key:
        return None
    inputs = input_guard._load_inputs(Path(ctx.workdir), at=Path(kept["window"]))
    window.mkdir(parents=True, exist_ok=True)
    if input_guard.window_baseline(Path(ctx.workdir), window, inputs) != kept.get("inputs"):
        return None
    return kept


# ── the review rounds' input windows ─────────────────────────────────────────────────

#: The input-guard windows a package attempt's runs are judged in, by who ran the package
#: there: the check's own (``smoke``, ``empty-input``, and beside the reviews
#: ``adversarial``), the review round (``reviews``: the three reviews, the
#: verifier and the early asks judge, opened by ``prepare_check`` and closed by
#: ``gate_check``), and the judging after it (``judging``: the probe rerun, a QA coverage
#: re-run, the QA judge and the overwatch, opened by ``gate_check`` and closed by
#: ``gate_overwatch``); a fast mode's focused QA has a ``reviews`` window too. Each is what
#: its step is told, for the builder.
WINDOWS = {
    "smoke": "the smoke run",
    "empty-input": "the empty-input run",
    "adversarial": "the adversarial cases' run",
    "reviews": "a review run of the package",
    "judging": ("a run of the package after the reviews (a probe rerun, a QA re-run, the "
                "QA judge or the overwatch)"),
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
                "else wrote there); restore it from your own copy and rerun") from exc
        return (f"{who} modified the person's input: {'; '.join(exc.changes[:3])}. A created "
                "mode must never write into its input folders")
    return ""


def review_window_damage(ctx: Any, attempt: str) -> str:
    """`window_damage` of the attempt's review round (`design_ops.gate_check`, a fast
    mode's ``gate_qa``)."""
    return window_damage(ctx, attempt, "reviews")


# ── the builder's self-check command ─────────────────────────────────────────────────


def install(workdir: Path, root: Path, prepared: dict[str, Any], facts: dict[str, Any]) -> None:
    """Put `COMMAND` on the PATH of the clone that ``prepared`` describes (`clones.prepare`).

    Its inputs are written afresh on every dispatch: the package's name, the person's
    project, the clone, and what the package is held to, read from the run's brief.
    """
    from refactory_dsh import create_ops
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
    view = build_view(clone / OWN / "package-check" / "view", name,
                      project=Path(context["project"]), source=clone)
    problems = kept_problems(clone, context.get("keep") or ()) + create_ops.check_package(
        name, project_override=view,
        requires_data_node=bool(context.get("requires_data_node")),
        requires_task_refs=tuple(context.get("requires_task_refs") or ()),
        requires_input=tuple(context.get("requires_input") or ()),
        is_new=bool(context.get("is_new", True)),
        requires_adversarial=bool(context.get("is_new", True)))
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
