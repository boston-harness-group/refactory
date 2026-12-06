"""Where a create run's package lives, from its first attempt to its installation.

Create and edit build on design's build loop (`build_loop.wire_build_loop`), which works
in a git worktree. A package is not a repository change, so the run makes its own:

- `open_repo`, called by `create_ops.prepare_create`, makes the scratch repository
  ``<run>/package-repo``: a git repository whose root is the package's root, and whose
  base commit holds the package an edit revises (its files, the README included) or
  nothing for a creation. The run's worktree is opened on it (`repo_change.locate`), so
  every attempt is a commit on the run's branch and the builder edits a clone of it.
- `plan` says where the package will be installed, in ``delivery.md`` and the
  ``delivery`` fact, for the strategy's approval card.
- `report_created` (the loop's ``report``) writes ``create.json`` once the reviews and
  the judges pass, from the reviewed commit, with design's completion rule.
- `install_package` (the loop's ``deliver``) puts the reviewed commit at
  ``<project>/.factory/packages/<name>`` with the conflict check and atomic swap
  ``register`` used (`create_ops.install_conflict`, `create_ops.swap_in`), writes the
  package's provenance (``.origin.json``: the run, the smoke passed, and for an edit the
  comparison ``revision.json`` recorded), and registers it. Nothing is installed before:
  the attempts are checked on views of their commits (`package_check`).
- `gate_install` (the loop's ``delivery_gate``) ends the run there. A conflict (another
  run changed the package since this one's prepare) or a draft (a limit stop) installs
  nothing: the run halts, naming where the work is kept. It never sends the build back.

Create opens no pull request: the scratch repository is the run's own.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from refactory_dsh import registry, worktree
from refactory_dsh.nn import Verdict

#: The run's scratch repository, inside the run directory.
PACKAGE_REPO = "package-repo"

#: What the scratch repository never tracks: bytecode, and the registry's provenance
#: file, which `install_package` writes into the installed package itself.
UNTRACKED = ("__pycache__/", "*.pyc", registry.ORIGIN)

#: The ``install_result`` fact's states.
INSTALLED, CONFLICT, DRAFT = "installed", "conflict", "draft"
#: A draft that was installed with its known issues in the README.
DELIVERED_DRAFT = "delivered-draft"


def open_repo(workdir: Path, name: str, source: Path | None) -> tuple[Path, list[str]]:
    """The run's scratch repository (`PACKAGE_REPO`), made when it does not exist yet.

    Its base commit holds ``source``'s files (an edit: the package it revises, links that
    leave it dropped as `create_ops._copy_package` drops them) or nothing (a creation).
    A repository an earlier visit made is kept as it is: a redo of prepare keeps the base
    it started from. Returns the repository and the links dropped.
    """
    from refactory_dsh.create_ops import _copy_package

    repo = Path(workdir).resolve() / PACKAGE_REPO
    if (repo / ".git").exists():
        return repo, []
    staging = repo.with_name(f".{PACKAGE_REPO}.{uuid.uuid4().hex[:8]}")
    try:
        staging.mkdir(parents=True)
        worktree.git(staging, "init", "-q", "-b", "main")
        (staging / ".git" / "info").mkdir(parents=True, exist_ok=True)
        (staging / ".git" / "info" / "exclude").write_text("\n".join(UNTRACKED) + "\n")
        dropped = _copy_package(source, staging) if source is not None else []
        (staging / registry.ORIGIN).unlink(missing_ok=True)
        worktree.git(staging, "add", "-A")
        worktree.git(staging, *worktree.NO_HOOKS, "-c", "gc.auto=0",
                     "-c", "maintenance.auto=false", "-c", "commit.gpgsign=false",
                     "commit", "-q", "--no-verify", "--allow-empty", "-m",
                     f"The package {source.name} as it is" if source is not None else f"Start {name}",
                     env={**os.environ, **worktree.COMMITTER})
        staging.rename(repo)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return repo, dropped


def destination(project: Path, name: str) -> Path:
    """Where the package is installed."""
    return registry.workspace_root(Path(project)) / name


def plan(project: Path, name: str, revision_of: str) -> str:
    """Where the package goes once its reviews pass, as the approval card says it."""
    where = destination(project, name)
    source = revision_of.split("/", 1)[0] if revision_of else ""
    if source and source != name:
        return (f"the revised package is installed as a new package at {where}, once its "
                f"reviews pass; {source} is left as it is, and no pull request is opened")
    if source:
        return (f"the revised package replaces {where} once its reviews pass (the package "
                "there stays as it is until then), and no pull request is opened")
    return (f"the package is installed at {where} once its reviews pass; nothing is "
            "installed before then, and no pull request is opened")


def delivery_md(text: str, located: dict[str, Any]) -> str:
    """``delivery.md``: where the package goes, and where the run's work is meanwhile."""
    return ("# Delivery\n\n"
            f"Then, {text}.\n\n"
            "Until then the run's work is the branch "
            f"`{located.get('branch')}` of its own scratch repository, "
            f"{located.get('target')}; each attempt is a commit there.\n")


def _kept(ctx: Any) -> tuple[worktree.Worktree, str, str]:
    """The run's worktree, the reviewed commit, and where the work stays: the run's own
    scratch repository, on its branch (`release_worktree` removes only the worktree)."""
    found = worktree.require_current(ctx.workdir)
    commit = str(ctx.facts.get("commit") or found.head)
    return found, commit, f"{found.target} (branch {found.branch}, commit {commit[:12]})"


def release_worktree(found: worktree.Worktree) -> None:
    """Remove the run's worktree of its scratch repository, and its record, once the run is
    over (installed, or halted with the work kept): the branch and its commits stay in the
    run's ``package-repo``, so nothing is left under the worktrees folder for a package."""
    path, target = Path(found.path), Path(found.target)
    if path.exists():
        worktree.git(target, "worktree", "remove", "--force", str(path))
    worktree.git(target, "worktree", "prune")
    record = path.with_name(f"{path.name}.json")
    record.unlink(missing_ok=True)
    try:
        path.parent.rmdir()  # the scratch repository's slot, when nothing else is in it
    except OSError:
        pass


def judged_complete(ctx: Any) -> None:
    """Design's completion rule (`design_ops.report_judged`): every review's sign-off is
    current for the attempt it reports."""
    from refactory_dsh.authoring_evidence import current_problems
    from refactory_dsh.invocations import REVIEWERS

    problems = current_problems(ctx, REVIEWERS[:-1])
    if problems:
        raise ValueError("authoring sign-off is incomplete or stale: " + "; ".join(problems))


def report_created(ctx: Any, *, require: Any = judged_complete) -> dict[str, Any]:
    """create mode's report on the build loop: ``create.json``, once the reviews and the
    judges passed, or for a draft.

    Complete by ``require`` (design's rule, `judged_complete`, by default; create_fast
    passes its own), or, for a draft, when the evidence is current. The package is read
    from a view of the reviewed commit (`package_check.build_view`).
    """
    from refactory_dsh import create_ops, delivery, package_check, repo_change, sandbox
    from refactory_dsh.authoring_evidence import require_current_evidence
    from refactory_dsh.paths import project_for_nodes

    found, commit, _where = _kept(ctx)
    draft = delivery.draft_fact(ctx)
    if draft:
        require_current_evidence(ctx)
    else:
        require(ctx)
    name = str(ctx.facts["name"])
    view = package_check.build_view(package_check.view_root(ctx, "report"), name,
                                    project=project_for_nodes(), repo=Path(found.path),
                                    commit=commit)
    described = sandbox.describe_package(name, project=view, include_contracts=True)
    contracts = (described.payload.get("mode_contracts") or {}) if described.ok else {}
    payload = create_ops.result_payload(ctx, contracts,
                                        package_dir=str(registry.workspace_root(view) / name))
    payload.update({"package_path": str(destination(_project(ctx), name)), "installed": False,
                    "commit": commit})
    if draft:
        payload.update({"draft": True, "draft_reason": draft.get("reason", ""),
                        "draft_unresolved": draft.get("unresolved", [])})
    payload = repo_change.report(ctx, "create.json", payload, record=False)
    return {"created": json.dumps(payload, default=str)}


def _project(ctx: Any) -> Path:
    from refactory_dsh.paths import project_for_writes

    return project_for_writes(workdir=ctx.workdir)


def _origin(ctx: Any, shared: Path) -> dict[str, Any]:
    """The installed package's ``.origin.json``: what the package there had (an edit
    replacing it keeps its history), the run that installed it, its smoke passed, an
    edit's comparison as ``revision.json`` recorded it (`create_ops._revision`), and the
    ``graph_ops`` recorded before (checked again at install, `install_package`). Its trust is
    ``generated``, whatever the package an edit revises had: a model wrote it."""
    from refactory_dsh.create_ops import _invocation_run_id

    revision_of = str(ctx.facts.get("revision_of") or "")
    source = shared.parent / revision_of.split("/", 1)[0] if revision_of else shared
    origin: dict[str, Any] = {}
    for path in (source / registry.ORIGIN, shared / registry.ORIGIN):
        try:
            origin.update(json.loads(path.read_text()))
        except (OSError, ValueError):
            pass
    recorded = ctx.read_json("revision.json", None) if revision_of else None
    if isinstance(recorded, dict) and recorded.get("revision_of"):
        origin.update({key: value for key, value in recorded.items() if key != "note"})
    origin["run_id"] = _invocation_run_id(ctx.workdir)
    origin[registry.SMOKE] = registry.SMOKE_PASSED
    # What this run installs is code a model wrote: never trusted until someone promotes
    # it again, whatever the package it revises was (C45 review).
    origin["trust"] = "generated"
    origin["confined"] = True
    origin.pop("promoted_at", None)
    smoke_receipt = ctx.read_json("smoke.json", None)
    if isinstance(smoke_receipt, dict) and smoke_receipt.get("ok"):
        origin["smoke_receipt"] = {
            "smoke_items": smoke_receipt.get("item_limit"),
            "split": smoke_receipt.get("split"),
            "sampled_items": smoke_receipt.get("sampled_items"),
        }
    return origin


def _update_report(ctx: Any, **fields: Any) -> dict[str, Any]:
    report = ctx.read_json("create.json", {}) or {}
    report.update(fields)
    ctx.write_json("create.json", report)
    return report


def install_package(ctx: Any) -> dict[str, Any]:
    """Install the reviewed commit's package at ``<project>/.factory/packages/<name>``.

    Refused, with nothing installed, when another run changed the package there since
    this run's prepare (`create_ops.install_conflict`), and skipped for a draft; either
    way the work is kept on the run's branch and `gate_install` halts the run there.
    Otherwise the package is swapped in atomically (`create_ops.swap_in`), with its
    provenance (`_origin`) and its smoke recorded as passed, and read back from the
    registry.
    """
    from refactory_dsh import delivery, graph_op, sandbox
    from refactory_dsh.create_ops import install_conflict, swap_in
    from refactory_dsh.package_check import _archive

    from refactory_dsh.delivery import _validate_design_after_corrections

    name = str(ctx.facts["name"])
    project = _project(ctx)
    found, commit, kept = _kept(ctx)
    shared = destination(project, name)
    # As design's delivery does: a correction that lost a section of design.md the run's
    # record is read from is undone.
    _validate_design_after_corrections(Path(ctx.workdir))
    draft = delivery.draft_fact(ctx)
    if draft:
        return _install_draft(ctx, draft, name, project, found, commit, kept, shared)
    try:
        install_conflict(ctx, project, kept)
    except ValueError as conflict:
        report = _update_report(ctx, installed=False, install_result=CONFLICT,
                                install_note=str(conflict))
        release_worktree(found)
        return {"install_result": CONFLICT, "install_note": str(conflict),
                "created": json.dumps(report, default=str)}
    built = Path(ctx.workdir) / "install" / uuid.uuid4().hex
    package = built / name
    try:
        package.mkdir(parents=True)
        _archive(Path(found.path), commit, package)
        from refactory_dsh import package_env
        package_env.ensure(package)
        origin = _origin(ctx, shared)
        # The ops `refactory-graph-op` applied that the delivered code holds, those recorded
        # before included, checked in the sandbox; the record never stops an install, and
        # what it leaves out is said in the install's note.
        ops, dropped = graph_op.run_records(Path(ctx.workdir), package, name,
                                            origin.pop(graph_op.ORIGIN_KEY, None))
        if ops:
            origin[graph_op.ORIGIN_KEY] = ops
        (package / registry.ORIGIN).write_text(json.dumps(origin, indent=2, default=str))
        swap_in(package, shared)
    finally:
        shutil.rmtree(built, ignore_errors=True)
    # refactory's own create put the package there, so the person's later runs from the
    # project folder may run it (`trust`): the record is refactory's, not the project's.
    from refactory_dsh.trust import trust
    trust(project)
    registry.install_workspace(project)
    importlib.invalidate_caches()
    if name not in registry.discover_names(project):
        raise ValueError(f"the registry does not list a package named {name!r}")
    described = sandbox.describe_package(name, project=project)
    if not described.ok:
        raise ValueError(f"the package is installed but not readable: {described.problem()}")
    # Only once the registry reads it back: a read-back that fails leaves the worktree, so
    # a retry of this step finds the reviewed commit where it was.
    release_worktree(found)
    ctx.write_json("registered.json", described.payload["describe"])
    registered = ", ".join(described.payload["ids"])
    report = _update_report(ctx, installed=True, install_result=INSTALLED,
                            package_path=str(shared), registered=registered)
    return {"install_result": INSTALLED,
            "install_note": f"installed at {shared}" + (f"; {dropped}" if dropped else ""),
            "package_path": str(shared), "registered": registered,
            "created": json.dumps(report, default=str), **smoke_facts(ctx)}


def smoke_facts(ctx: Any) -> dict[str, Any]:
    """The smoke's facts, as the smoke gate set them, from the receipts of the check that
    passed (``smoke.json``, and an edit's ``revision.json``): its score, that it passed, a
    model it used, and an edit's comparison."""
    smoke = ctx.read_json("smoke.json", {}) or {}
    facts: dict[str, Any] = {"smoke_score": smoke.get("score"), "smoke_ok": bool(smoke.get("ok"))}
    if smoke.get("model") == "used":
        facts["smoke_model"] = "used"
    revision = ctx.read_json("revision.json", None) if ctx.facts.get("revision_of") else None
    if isinstance(revision, dict) and revision.get("revision_of"):
        before, after = revision.get("before_score"), revision.get("after_score")
        facts.update({"before_score": before, "after_score": after,
                      "regressed": revision.get("regressed"),
                      "revision_note": revision.get("note") or (
                          f"compared with {revision['revision_of']}: {before} → {after}")})
    return facts


def _install_draft(ctx: Any, draft: dict[str, Any], name: str, project: Path,
                   found: worktree.Worktree, commit: str, kept: str,
                   shared: Path) -> dict[str, Any]:
    """Install a draft package: the best attempt, with known issues in the README.

    The package is installed as-is (same swap-in as a passing attempt), but its origin
    is marked ``draft: True``, the smoke is not recorded as passed, and a "Known Issues"
    section is added to the README with the unresolved review findings. The gate
    (`gate_install`) decides whether to auto-proceed or halt for person approval based
    on whether the unresolved items include safety findings.
    """
    from refactory_dsh import graph_op, sandbox
    from refactory_dsh.create_ops import install_conflict, swap_in
    from refactory_dsh.package_check import _archive

    unresolved = draft.get("unresolved", [])
    try:
        install_conflict(ctx, project, kept)
    except ValueError as conflict:
        reason = (f"draft: the reviews did not pass ({draft.get('reason', '')}), "
                  f"and {conflict}; the work is kept at {kept}")
        report = _update_report(ctx, installed=False, install_result=CONFLICT,
                                install_note=reason)
        release_worktree(found)
        return {"install_result": CONFLICT, "install_note": reason,
                "created": json.dumps(report, default=str)}
    built = Path(ctx.workdir) / "install" / uuid.uuid4().hex
    package = built / name
    try:
        package.mkdir(parents=True)
        _archive(Path(found.path), commit, package)
        from refactory_dsh import package_env
        package_env.ensure(package)
        _add_known_issues(package, draft.get("reason", ""), unresolved)
        origin = _origin(ctx, shared)
        origin["draft"] = True
        origin.pop(registry.SMOKE, None)
        ops, dropped = graph_op.run_records(Path(ctx.workdir), package, name,
                                            origin.pop(graph_op.ORIGIN_KEY, None))
        if ops:
            origin[graph_op.ORIGIN_KEY] = ops
        (package / registry.ORIGIN).write_text(json.dumps(origin, indent=2, default=str))
        swap_in(package, shared)
    finally:
        shutil.rmtree(built, ignore_errors=True)
    from refactory_dsh.trust import trust
    trust(project)
    registry.install_workspace(project)
    importlib.invalidate_caches()
    described = sandbox.describe_package(name, project=project)
    registered = ", ".join(described.payload["ids"]) if described.ok else name
    release_worktree(found)
    note = (f"installed as draft at {shared} ({draft.get('reason', '')})"
            + (f"; {dropped}" if dropped else ""))
    report = _update_report(ctx, installed=True, install_result=DELIVERED_DRAFT,
                            package_path=str(shared), registered=registered,
                            draft=True, draft_reason=draft.get("reason", ""),
                            draft_unresolved=[e.get("text", "") for e in unresolved],
                            has_safety_findings=has_safety_findings(unresolved))
    return {"install_result": DELIVERED_DRAFT, "install_note": note,
            "package_path": str(shared), "registered": registered,
            "created": json.dumps(report, default=str)}


#: The marker in a README's known-issues section, so a later edit can replace it.
_KNOWN_ISSUES_START = "<!-- known-issues -->"
_KNOWN_ISSUES_END = "<!-- /known-issues -->"


def _add_known_issues(package: Path, reason: str, unresolved: list[dict[str, Any]]) -> None:
    """Add a "Known Issues" section to the package's README with unresolved findings."""
    readme = package / "README.md"
    items = [str(e.get("text", "")).strip() for e in unresolved if e.get("text")]
    if not items and not reason:
        return
    section_lines = [_KNOWN_ISSUES_START, "", "## Known Issues", "",
                     f"This package was delivered as a draft: {reason}.", ""]
    if items:
        section_lines.append("Unresolved findings:")
        section_lines.append("")
        for item in items:
            section_lines.append(f"- {item}")
        section_lines.append("")
    section_lines.append(_KNOWN_ISSUES_END)
    section = "\n".join(section_lines) + "\n"
    if readme.exists():
        text = readme.read_text()
        if _KNOWN_ISSUES_START in text:
            start = text.index(_KNOWN_ISSUES_START)
            end = text.index(_KNOWN_ISSUES_END) + len(_KNOWN_ISSUES_END)
            text = text[:start] + section.rstrip("\n") + text[end:]
        else:
            text = section + "\n" + text
        readme.write_text(text)
    else:
        readme.write_text(section)


#: Unresolved items from the overwatch reviewer are safety findings.
_SAFETY_SOURCES = frozenset({"judge"})


def has_safety_findings(unresolved: list[dict[str, Any]]) -> bool:
    """Whether any unresolved items are safety findings (from the overwatch reviewer)."""
    return any(e.get("source") in _SAFETY_SOURCES for e in unresolved)


def gate_install(ctx: Any) -> Any:
    """``proceed`` to done once the package is installed; otherwise ``halt``, saying why
    and where the work is kept.

    A draft with safety findings (overwatch) never auto-proceeds: the person must
    explicitly choose to keep it, give guidance, or discard. A draft without safety
    findings proceeds (the person sees the known issues in the README). A conflict
    or a non-installed package halts as before.
    """
    result = str(ctx.facts.get("install_result") or "")
    if result == INSTALLED:
        return "proceed"
    if result == DELIVERED_DRAFT:
        if ctx.facts.get("has_safety_findings"):
            return Verdict("halt",
                           f"draft installed with safety findings; "
                           f"{ctx.facts.get('install_note', '')} — "
                           f"choose: install as-is (proceed), give guidance (reloop), "
                           f"or discard (halt)")
        return "proceed"
    return Verdict("halt", str(ctx.facts.get("install_note") or "the package was not installed"))
