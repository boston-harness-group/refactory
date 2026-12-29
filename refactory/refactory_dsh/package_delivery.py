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
  comparison ``revision.json`` recorded) and its contract card (`CARD_FILE`, also in
  ``delivery.md``), and registers it. Nothing is installed before:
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

from refactory_dsh import adversarial, package_contract, registry, run_state, worktree
from refactory_dsh.nn import Verdict

#: The run's scratch repository, inside the run directory.
PACKAGE_REPO = "package-repo"

#: The installed package's contract card, which `install_package` writes from the reviewed
#: code each time.
CARD_FILE = package_contract.CARD_FILE

#: What the scratch repository never tracks: bytecode, and the registry's provenance
#: file and the contract card, which `install_package` writes into the installed package
#: itself.
UNTRACKED = ("__pycache__/", "*.pyc", registry.ORIGIN, CARD_FILE)

#: The ``install_result`` fact's states.
INSTALLED, CONFLICT, DRAFT = "installed", "conflict", "draft"
#: A draft that was installed with its known issues in the README.
DELIVERED_DRAFT = "delivered-draft"

#: Exit code for a run that delivered a draft with known issues (nothing installed), or a
#: design's draft pull request; defined in the core `run_state`, which the supervisor reads.
EXIT_DELIVERED_DRAFT = run_state.DELIVERED_DRAFT_EXIT_CODE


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
        (staging / CARD_FILE).unlink(missing_ok=True)
        _strip_known_issues(staging)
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
    rel = f".factory/packages/{name}"
    source = revision_of.split("/", 1)[0] if revision_of else ""
    if source and source != name:
        return (f"it is built, reviewed, then installed in this project "
                f"({rel}). No pull request is opened")
    if source:
        return (f"the revised package replaces {rel} once its reviews pass (the package "
                "there stays as it is until then). No pull request is opened")
    return (f"it is built, reviewed, then installed in this project "
            f"({rel}). No pull request is opened")


def delivery_md(text: str, located: dict[str, Any], *,
                name: str = "", where: str = "") -> str:
    """``delivery.md``: where the package goes, and where the run's work is meanwhile.

    When *name* and *where* are given, uses the structured table format from
    the UX spec (§2.7).  Falls back to the prose format for older callers.
    """
    branch = located.get("branch", "")
    if name and where:
        return (
            f"# Delivery — {name}\n"
            "After its reviews pass, the package is installed in this project. Nothing is installed\n"
            "before then, and no pull request is opened.\n\n"
            f"| Goes to               | {where} |\n"
            "| When                  | after the build and reviews pass                    |\n"
            "| If reviews don't pass | kept as a draft, not installed; you choose what next |\n"
            "| Contract              | CONTRACT.md in the package                          |\n"
            f"Technical: work in progress is the branch `{branch}` of the run's own scratch repository.\n"
        )
    return ("# Delivery\n\n"
            f"After its reviews pass, {text}.\n\n"
            f"Technical: work in progress is the branch `{branch}` of its own "
            "scratch repository.\n")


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

    Complete by ``require`` (design's rule, `judged_complete`, by default), or, for a
    draft, when the evidence is current. The package is read
    from a view of the reviewed commit (`package_check.build_view`).
    """
    from refactory_dsh import create_ops, delivery, package_check, repo_change, sandbox
    from refactory_dsh.authoring_evidence import require_current_evidence
    from refactory_dsh.paths import project_for_nodes

    found, commit, _where = _kept(ctx)
    stopped = delivery.draft_fact(ctx)
    if stopped:
        require_current_evidence(ctx)
    else:
        require(ctx)
    # Reviewed and judged, but its trial cases were never judged: a draft all the same.
    draft = stopped or unjudged_draft(Path(ctx.workdir))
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
    from refactory_dsh.create_ops import _staging_lock, install_conflict, swap_in
    from refactory_dsh.package_check import _archive

    from refactory_dsh.delivery import _validate_design_after_corrections

    name = str(ctx.facts["name"])
    project = _project(ctx)
    found, commit, kept = _kept(ctx)
    shared = destination(project, name)
    # As design's delivery does: a correction that lost a section of design.md the run's
    # record is read from is undone.
    _validate_design_after_corrections(Path(ctx.workdir))
    draft = delivery.draft_fact(ctx) or unjudged_draft(Path(ctx.workdir))
    if draft:
        return _deliver_draft(ctx, draft, name, project, found, commit, kept, shared)
    _conflict_result = None
    _approval_note = ""
    with _staging_lock(shared):
        try:
            install_conflict(ctx, project, kept)
        except ValueError as conflict:
            report = _update_report(ctx, installed=False, install_result=CONFLICT,
                                    install_note=str(conflict))
            _conflict_result = {"install_result": CONFLICT, "install_note": str(conflict),
                                "created": json.dumps(report, default=str)}
        if _conflict_result is None:
            built = Path(ctx.workdir) / "install" / uuid.uuid4().hex
            package = built / name
            try:
                package.mkdir(parents=True)
                _archive(Path(found.path), commit, package)
                # The builder's disputes are the run's, never the package's.
                shutil.rmtree(package / adversarial.DISPUTES, ignore_errors=True)
                from refactory_dsh import package_env
                env_path = package_env.ensure(package)
                # What the package takes and gives, as `refactory mode card` prints it from
                # the reviewed code (in a subprocess): in the package and in delivery.md.
                card, why = package_contract.card(
                    package, env_site=(str(package_env.site_packages(env_path))
                                       if env_path is not None else None))
                # Each case that found a defect and changed on an accepted dispute, with
                # the reasons: on the card and in the delivery.
                disputed = adversarial.changed_section(Path(ctx.workdir))
                if card:
                    (package / CARD_FILE).write_text(card + disputed)
                card_section = package_contract.delivery_section(card, why) + disputed
                origin = _origin(ctx, shared)
                # The ops `refactory-graph-op` applied that the delivered code holds, those recorded
                # before included, checked in the sandbox; the record never stops an install, and
                # what it leaves out is said in the install's note.
                ops, dropped = graph_op.run_records(Path(ctx.workdir), package, name,
                                                    origin.pop(graph_op.ORIGIN_KEY, None))
                if ops:
                    origin[graph_op.ORIGIN_KEY] = ops
                from refactory_dsh import secrets as _secrets
                from refactory_dsh.run_confine import declares_network as _dn
                _s_names = _secrets.declared(package)
                _s_net = _dn(package)
                _approval_note = ""
                if _s_names or _s_net:
                    _gate = _secrets.approved_access(Path(ctx.workdir))
                    if _gate is not None:
                        _gate_names, _gate_net = _gate
                        _extra_secrets = set(_s_names) - set(_gate_names)
                        _extra_net = _s_net and not _gate_net
                        if not _extra_secrets and not _extra_net:
                            origin[_secrets.APPROVAL_KEY] = _secrets.approval_hash(_s_names, _s_net)
                        else:
                            parts = []
                            if _extra_secrets:
                                parts.append(f"secrets {sorted(_extra_secrets)}")
                            if _extra_net:
                                parts.append("NETWORK")
                            _approval_note = (
                                f"approval not recorded: the package declares {', '.join(parts)} "
                                "beyond what the design contract approved")
                    else:
                        _approval_note = (
                            "approval not recorded: no access field in the design contract "
                            "(pre-rc7 run or edit without a contract)")
                (package / registry.ORIGIN).write_text(json.dumps(origin, indent=2, default=str))
                _strip_known_issues(package)
                swap_in(package, shared)
            finally:
                shutil.rmtree(built, ignore_errors=True)
    if _conflict_result is not None:
        release_worktree(found)
        return _conflict_result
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
    delivered = ctx.read_text("delivery.md") if ctx.exists("delivery.md") else "# Delivery\n"
    head = delivered.split(package_contract.DELIVERY_HEADING)[0].rstrip("\n") + "\n"
    _delivery_body = head + card_section
    if _approval_note:
        _delivery_body += f"\n\n## Secrets and network approval\n\n{_approval_note}\n"
    ctx.write_text("delivery.md", _delivery_body)
    registered = ", ".join(described.payload["ids"])
    # A platform case the mode failed on the installed commit, upheld or set aside by the
    # judge, is kept with the delivery, and the ending says it (`platform_cases.findings`).
    from refactory_dsh import platform_cases

    open_cases = [f"{row.get('name') or row.get('family')} ({row.get('found_in')}): {row.get('reason') or ''}"
                  for row in platform_cases.open_findings(Path(ctx.workdir))]
    _note_parts = [f"installed at {shared}"]
    if dropped:
        _note_parts.append(dropped)
    if _approval_note:
        _note_parts.append(_approval_note)
    report = _update_report(ctx, installed=True, install_result=INSTALLED,
                            package_path=str(shared), registered=registered,
                            open_platform_cases=open_cases)
    return {"install_result": INSTALLED, "open_platform_cases": open_cases,
            "install_note": "; ".join(_note_parts),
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


def unjudged_draft(workdir: Path) -> dict[str, Any] | None:
    """The draft a package is delivered as when none of its trial cases could be judged.

    The package check ran every declared case, twice when its receipt says ``rerun``, and
    each run ended unjudged (stopped, or it could not run:
    `create_ops.judge_adversarial` records ``unjudged`` with each case's reason). Nothing shows the tool wrong, so nothing goes back to the builder;
    nothing shows it right on those cases either, so it is not installed as checked: the
    delivery is a draft whose reason lists each unjudged case with why. None when the
    cases were judged, or none were declared.
    """
    receipt = _read_receipt(workdir / "adversarial.json")
    if receipt.get("status") != "unjudged":
        return None
    cases = [case for case in receipt.get("unjudged_cases") or [] if isinstance(case, dict)]
    listed = "; ".join(f"{case.get('name') or '?'}: {case.get('reason') or 'no reason kept'}"
                       for case in cases)
    return {"reason": "none of its trial cases could be judged"
                      + (", after one re-run of each" if receipt.get("rerun") else "")
                      + (f" ({listed})" if listed else ""),
            "unresolved": []}


def _deliver_draft(ctx: Any, draft: dict[str, Any], name: str, project: Path,
                   found: worktree.Worktree | None, commit: str, kept: str,
                   shared: Path) -> dict[str, Any]:
    """Deliver a draft package: the best attempt, with known issues in the README, but
    NOT installed.  The person chooses: install as-is, give guidance, or discard.

    The package is archived to ``<workdir>/delivered/<name>/`` with a "Known Issues"
    section in the README (one line per failing check, plus what passed, plus unresolved
    review findings).  It is never installed automatically: interactive or headless, the
    run ends with ``delivered-draft`` status and the person decides.  A draft with safety
    findings (input_guard, input_probe, reach_scan, run fence, credential access) says so
    in plain words.
    """
    unresolved = draft.get("unresolved", [])
    draft_dir = Path(ctx.workdir) / "delivered"
    package = draft_dir / name
    package.mkdir(parents=True, exist_ok=True)
    if found is not None:
        from refactory_dsh.package_check import _archive
        _archive(Path(found.path), commit, package)
        shutil.rmtree(package / adversarial.DISPUTES, ignore_errors=True)
        from refactory_dsh import package_env
        package_env.ensure(package)
    from refactory_dsh import judges
    dismissed = [item for item in (ctx.facts.get("dismissed_blocking") or [])
                 if not judges.sets_aside(item)]
    _add_known_issues(package, draft.get("reason", ""), unresolved,
                      workdir=Path(ctx.workdir),
                      check_failure=str(draft.get("check_failure") or "")
                      if draft.get("check_failing") else "",
                      dismissed=dismissed)
    origin: dict[str, Any] = {"draft": True, "commit": commit}
    (package / registry.ORIGIN).write_text(json.dumps(origin, indent=2, default=str))
    if found is not None:
        release_worktree(found)
    safety = has_safety_findings(Path(ctx.workdir))
    draft_path = str(package)
    note = (f"delivered as draft at {draft_path} ({draft.get('reason', '')}); "
            f"not installed — the person chooses")
    if safety:
        note += "; has safety findings — install only on explicit approval"
    report = _update_report(ctx, installed=False, install_result=DELIVERED_DRAFT,
                            draft_path=draft_path,
                            package_path=str(shared),
                            draft=True, draft_reason=draft.get("reason", ""),
                            draft_unresolved=[e.get("text", "") for e in unresolved],
                            has_safety_findings=safety)
    return {"install_result": DELIVERED_DRAFT, "install_note": note,
            "draft_path": draft_path, "package_path": str(shared),
            "has_safety_findings": safety,
            "created": json.dumps(report, default=str)}


#: The marker in a README's known-issues section, so a later edit can replace it.
_KNOWN_ISSUES_START = "<!-- known-issues -->"
_KNOWN_ISSUES_END = "<!-- /known-issues -->"


def _strip_known_issues(package: Path) -> None:
    """Remove a previous run's known-issues block from the README."""
    readme = package / "README.md"
    if not readme.exists():
        return
    text = readme.read_text()
    if _KNOWN_ISSUES_START not in text:
        return
    start = text.index(_KNOWN_ISSUES_START)
    end = text.index(_KNOWN_ISSUES_END) + len(_KNOWN_ISSUES_END)
    before = text[:start].rstrip("\n")
    after = text[end:].lstrip("\n")
    if before and after:
        cleaned = before + "\n\n" + after
    else:  # the block was at the start or the end: keep the file's final newline
        cleaned = (before + "\n") if before else after
    readme.write_text(cleaned)


def _add_known_issues(package: Path, reason: str, unresolved: list[dict[str, Any]],
                      *, workdir: Path | None = None, check_failure: str = "",
                      dismissed: list[dict[str, Any]] | None = None,
                      follow_ups: list[str] | None = None) -> None:
    """Add a "Known Issues" section to the package's README.

    What the failing check said last (``check_failure``: its cause, not only that the
    attempts ran out), then one plain line per failing stage, with how to reproduce it,
    plus what passed (e.g. "runs on samples A, B").  Unresolved review findings are
    listed after the check results.  Dismissed blocking findings from the judge are
    listed with the judge's stated reason.  Follow-ups from the reviews are listed last.
    """
    readme = package / "README.md"
    section_lines = [_KNOWN_ISSUES_START, "", "## Known Issues", ""]
    if reason:
        section_lines.extend([f"This package was delivered as a draft: {reason}.", ""])
    if check_failure.strip():
        section_lines.append(f"The check failed: {check_failure.strip()}")
        section_lines.append("")
    if workdir is not None:
        passed, failed = _check_summary(workdir)
        if passed:
            section_lines.append(f"Passed: {'; '.join(passed)}.")
            section_lines.append("")
        for line in failed:
            section_lines.append(f"- {line}")
        if failed:
            section_lines.append("")
    items = [str(e.get("text", "")).strip() for e in unresolved if e.get("text")]
    if items:
        section_lines.append("Open review findings:")
        section_lines.append("")
        for item in items:
            section_lines.append(f"- {item}")
        section_lines.append("")
    if dismissed:
        section_lines.append("Dismissed review findings (the judge set these aside):")
        section_lines.append("")
        for item in dismissed:
            line = f"- {item.get('finding', '')}"
            why = item.get("why", "")
            if why:
                line += f" — judge: {why}"
            section_lines.append(line)
        section_lines.append("")
    if follow_ups:
        section_lines.append("Follow-ups (non-blocking findings from the reviews):")
        section_lines.append("")
        for item in follow_ups:
            section_lines.append(f"- {item}")
        section_lines.append("")
    disputed = adversarial.changed_section(workdir) if workdir is not None else ""
    if disputed:
        section_lines.extend(disputed.strip("\n").replace(
            adversarial.CHANGED_HEADING, "Adversarial cases changed on a dispute:").splitlines())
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
            text = text.rstrip("\n") + "\n\n" + section
        readme.write_text(text)
    else:
        readme.write_text(section)


def _check_summary(workdir: Path) -> tuple[list[str], list[str]]:
    """What the package check's stages passed and failed, from the run's receipts.

    Returns (passed_lines, failed_lines): each stage that ran, with its result and
    how to reproduce a failure.
    """
    passed: list[str] = []
    failed: list[str] = []
    smoke = _read_receipt(workdir / "smoke.json")
    if smoke.get("ok"):
        samples = smoke.get("sampled_items") or []
        label = f"runs on samples {', '.join(str(s) for s in samples)}" if samples else "smoke passed"
        score = smoke.get("score")
        if score is not None:
            label += f" (score {score})"
        passed.append(label)
    elif smoke.get("status"):
        failed.append(f"smoke failed: {smoke.get('error') or smoke.get('status')}"
                      f" — see smoke.json in the run directory")
    empty = _read_receipt(workdir / "empty-input.json")
    if empty.get("status") == "pass":
        passed.append("empty-input check passed")
    elif empty.get("status"):
        failed.append(f"empty-input check failed: {empty.get('error') or empty.get('status')}")
    adversarial = _read_receipt(workdir / "adversarial.json")
    if adversarial.get("status") == "pass":
        passed.append("adversarial cases passed")
    elif adversarial.get("status") and adversarial["status"] != "none declared":
        cases = adversarial.get("cases") or []
        failing = [c.get("name", "?") for c in cases
                   if c.get("status") not in ("pass", None)]
        detail = f" ({', '.join(failing)})" if failing else ""
        failed.append(f"adversarial cases: {adversarial['status']}{detail}")
    probe = _read_receipt(workdir / "probe.json")
    if probe.get("status") == "pass":
        passed.append("input probe passed")
    elif probe.get("status") and probe["status"] != "not_applicable":
        failed.append(f"input probe: {probe.get('status')}"
                      f" — the mode ran a script on the person's folder")
    return passed, failed


def _read_receipt(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


#: The safety categories a draft's banner can name, in the order it names them.
SAFETY_CATEGORIES = ("the mode ran on the person's folder",
                     "an agent reached outside its run", "credential access")


def safety_categories(workdir: Path) -> list[str]:
    """The safety problems the package check actually found in the run's check records.

    Safety problems are what the check reports about the built tool's behaviour:
    a run on the person's own folder (input_guard / input_probe), an agent reaching
    outside its run (reach_scan / run fence), or credential access.  Overwatch findings
    are ordinary open problems unless they are one of these kinds. The ending names only
    the categories found (`SAFETY_CATEGORIES`).
    """
    found: set[str] = set()
    probe = _read_receipt(workdir / "probe.json")
    if probe.get("status") not in (None, "", "not_applicable", "pass", "not run"):
        found.add(SAFETY_CATEGORIES[0])
    from refactory_dsh import input_guard
    from refactory_dsh.run import BuildLoopStop
    try:
        damaged = bool(input_guard.damage(workdir))
    except BuildLoopStop:
        damaged = True  # a record that cannot be read never says the input is untouched
    if damaged:
        found.add(SAFETY_CATEGORIES[0])
    check = _read_receipt(workdir / "check-record.json")
    validation = str(check.get("validation") or "").lower()
    if "reached outside" in validation or "run fence" in validation:
        found.add(SAFETY_CATEGORIES[1])
    if "credential" in validation:
        found.add(SAFETY_CATEGORIES[2])
    return [category for category in SAFETY_CATEGORIES if category in found]


def has_safety_findings(workdir: Path) -> bool:
    """Whether the package check found any safety problem (`safety_categories`)."""
    return bool(safety_categories(workdir))


def gate_install(ctx: Any) -> Any:
    """``proceed`` to done once the package is installed or delivered as a draft;
    otherwise ``halt``, saying why and where the work is kept.

    A draft is never installed automatically.  It is delivered (kept at a stated path
    with known issues in the README) and the run ends with ``delivered-draft`` status.
    The person chooses: install as-is, give guidance, or discard.  A draft with safety
    findings (input_guard, input_probe, reach_scan, run fence) says so in the ending.
    """
    result = str(ctx.facts.get("install_result") or "")
    if result == INSTALLED:
        return "proceed"
    if result == DELIVERED_DRAFT:
        return "proceed"
    return Verdict("halt", str(ctx.facts.get("install_note") or "the package was not installed"))
