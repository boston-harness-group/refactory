"""Agent workspaces: where an agent node changes files and runs commands.

An agent node may declare a workspace (``Node.workspace``, in the canonical form
`nn.graph.workspace_declaration` gives it). The graph still decides what crosses into
shared state: the runtime collects the node's output from its workspace before delivery
checks it, so what a later step reads -- materialise, the check, the reviews, the
target guard -- is what it always read.

``none`` (the default)
    The run directory is the node's working folder, as before workspaces.
``scratch``
    A fresh empty folder per dispatch. Its declared writes are copied out of it.
``clone`` (``of: attempt`` or ``of: base``)
    A prepared clone of the run's worktree, at its last attempt or at its base, with
    the installs, setup and generate done. ``collect: diff`` writes the clone's diff
    into the node's answer file as ``===FILE:`` and ``===DELETE:`` blocks;
    ``collect: files`` copies its declared writes out of it, as a scratch folder's are.

Both runtimes run a workspace node through this module: the spine's worker
(`worker_node.execute`) and the walker (`nn.executor.Executor._visit_agent`) each
prepare (`dispatched`), run the session there (`ask`) and collect (`collect`) before
`agent_delivery.finish`, which would otherwise capture the reply text into the answer
file.

A clone is prepared once per node per run, and persists across commands, fix-ups and
attempts. Its preparation belongs to the product, because it needs the run's worktree:
this module is core, and reaches it through the ``refactory.workspace_clone`` entry
point, as it reaches the worktree's state through ``refactory.worktree_state``.

A workspace is local by default: a folder on this machine, with DSH's sandbox policy
``workspace-write`` rooted at it wherever DSH can enforce that (`confinement`). On the
``openshell`` worker backend the same folder is packed into a kernel-confined OpenShell
sandbox, the agent runs there, and the folder comes back to the same collect step
(`_complete_in_openshell`).
"""

from __future__ import annotations

import errno
import fcntl
import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Iterator, Mapping, Sequence

from refactory_dsh import git_exe
from refactory_dsh.emitted_paths import unprintable_refusal
from refactory_dsh.nn.graph import workspace_declaration
from refactory_dsh.seal import CLAUDE_CODE_TOOLS, SEALED_TOOLS

#: Where a run keeps its workspaces, one directory per node.
ROOT = Path(".refactory") / "workspaces"


def is_sealed(node: Any) -> bool:
    """Whether an agent node (a `Node` or its state) runs sealed: a ``tools`` list from
    `SEALED_TOOLS` (DSH's shell) or from `CLAUDE_CODE_TOOLS` (Claude Code's Read and Bash,
    `sealed_backend`), no other tool policy, in a ``scratch`` workspace."""
    get = node.get if isinstance(node, dict) else lambda key: getattr(node, key, None)
    tools = list(get("tools") or ())
    declared = workspace_declaration(get("workspace"))
    return (get("kind") == "agent" and bool(tools) and sealed_backend(tools) != ""
            and get("tool_policy") is None and declared is not None
            and declared["kind"] == "scratch")


def optional_reads(graph: Any, node_id: str) -> tuple[str, ...]:
    """The reads of agent ``node_id`` it runs without when they are absent, on both
    runtimes: none unless it is a sealed Claude Code step, and then each read that only
    sealed Claude Code steps write, each as a file it may leave out (a write after its
    reply, `optional_writes`). What such a step may not leave, its reader may not find:
    one step's notes that a session stopped at its turn cap never wrote. Every other read
    is required, as before (``required worker input is missing``)."""
    node = graph.nodes[node_id]
    if not is_sealed(node) or sealed_backend(node.tools) != "claude_code":
        return ()
    writers: dict[str, list[Any]] = {}
    for other in graph.nodes.values():
        for name in other.writes:
            writers.setdefault(name, []).append(other)
    return tuple(name for name in node.reads
                 if writers.get(name) and all(
                     is_sealed(w) and sealed_backend(w.tools) == "claude_code"
                     and name in w.writes[1:] for w in writers[name]))


#: Beside a pass's files: each sealed step's optional reads that were absent when it ran
#: (`present_reads`), ``{node: [file, ...]}``, so nothing a step ran without goes unsaid.
ABSENT_READS = ".refactory-absent-reads.json"


def present_reads(workdir: Path, reads: Any, optional: Any, node: str = "") -> list[str]:
    """``reads`` without the optional ones (`optional_reads`) the run directory lacks:
    what a sealed step's workspace is given. Each one left out is recorded for ``node``
    in `ABSENT_READS` (`absent_reads`), on both runtimes."""
    from refactory_dsh.agent_delivery import _path

    optional = set(optional or ())
    kept, absent = [], []
    for name in reads or ():
        (absent if name in optional and not _path(Path(workdir), name).exists()
         else kept).append(name)
    if absent and node:
        from refactory_dsh.items import update_record_file

        def add(existing: dict[str, Any]) -> None:
            seen = existing.setdefault(node, [])
            seen.extend(name for name in absent if name not in seen)

        update_record_file(Path(workdir) / ABSENT_READS, add, dict)
    return kept


def absent_reads(workdir: Path) -> dict[str, list[str]]:
    """What `present_reads` recorded in ``workdir``: each step's optional reads that were
    absent when it ran, ``{}`` for none."""
    path = Path(workdir) / ABSENT_READS
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): [str(n) for n in v] for k, v in data.items() if isinstance(v, list)} \
        if isinstance(data, dict) else {}


def sealed_backend(tools: Any) -> str:
    """The worker backend a sealed step with ``tools`` runs on: ``dsh`` for tools from
    `SEALED_TOOLS`, ``claude_code`` for tools from `CLAUDE_CODE_TOOLS` (Claude Code's own,
    confined by the adapter's hook, `seal`), "" for any other list (never a mix)."""
    tools = set(tools or ())
    if tools and tools <= set(SEALED_TOOLS):
        return "dsh"
    if tools and tools <= set(CLAUDE_CODE_TOOLS):
        return "claude_code"
    return ""


#: The permission modes a sealed Claude Code step runs under: Claude Code's own
#: ``bypassPermissions`` (``skip`` is its name on every backend), as a harness running
#: ``claude -p --permission-mode bypassPermissions`` does; the seal, not a permission
#: prompt, is what confines its tools.
CLAUDE_SEALED_MODES = ("skip", "bypassPermissions")

#: Refactory's own directory inside a workspace: the agent's HOME and the files of its
#: session live there, inside the folder the sandbox lets it write, and none of it is
#: ever collected (git is told to ignore it too).
OWN = ".refactory"

#: Never part of what a workspace delivers, at any depth, whether or not the repository
#: ignores them: the environments an install makes, and what running the project's
#: tools leaves (a builder that runs the tests in its workspace makes them). With
#: ``OWN`` at the top, these are what `collect` leaves out.
EXCLUDED_DIRS = (".venv", "node_modules", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
                 ".hypothesis", ".coverage", ".tox", ".nox")

#: What a path in an emission header may hold (`repo_change.EMISSION_PATH`, which
#: materialise parses with; a test keeps the two the same): no whitespace, ``=``, quotes or
#: backticks. Collect refuses another path by name rather than write a header materialise
#: would refuse whole (`derive_emission`).
EMISSION_PATH = r"[^\s=`'\"]+"

#: The most one collected file, and all of them together, may hold. A hosting service
#: refuses a file over 100 MB, and a review cannot read either.
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 200 * 1024 * 1024

#: Run-scoped variables a workspace's shell commands never see, as the check never sees
#: them (#330 E1): the DSH process keeps them, since its observer reads them, and the
#: shell drops them (`TOOL_ENV`). Patterns, matched against every exported name.
RUN_VARIABLES = ("REFACTORY_*", "SRF_*", "VENV_BIN", "PYTHONPATH")

#: The file a workspace's shell sources before every command (bash reads ``BASH_ENV`` for
#: each non-interactive shell, and DSH's bash tool runs ``bash -c``): it unsets the run's
#: variables, and itself, so a nested shell does not read it again.
TOOL_ENV = "tool-env.sh"

#: Opt-ins for what a person may choose and refactory does not do by default: a workspace
#: node on a machine where nothing can confine its shell (``unconfined``), and a workspace
#: on the experimental OpenShell route (``1``), which has had no live run.
UNCONFINED_OPT_IN = ("REFACTORY_WORKSPACE_SANDBOX", "unconfined")
OPENSHELL_OPT_IN = ("REFACTORY_OPENSHELL_WORKSPACE", "1")

#: Where `collect` leaves a refusal for materialise: the emission it wrote could not
#: carry the workspace's change, and why (`refusal_for`).
REFUSAL = Path(".refactory") / "workspace-refusal.json"

#: Seconds a workspace's preparation is given beyond its node's session: a scratch
#: folder, or a clone's own git work. A clone's installs, generate and setup are
#: budgeted on top (`preparation_budget_s`).
SCRATCH_S = 30
CLONE_S = 120

#: What generate and setup are each given in a clone when the mode declares no
#: ``check_timeout_s``, the knob a mode's check gives them.
DEFAULT_COMMAND_S = 600

#: The blocks an emission is written in. A line of a workspace file that starts with one
#: would be read as a new block, so such a file cannot be carried (`derive_emission`).
_HEADER = re.compile(r"^===(FILE|EDIT|DELETE):", re.MULTILINE)

_UNSET: object = object()
_clone_preparer: Any = _UNSET


class WorkspaceError(ValueError):
    """A workspace could not be prepared, used or collected; the message says why."""


@dataclass
class Workspace:
    """One node's workspace for one dispatch."""

    node: str
    kind: str
    collect: str
    #: The node's directory under the run's ``.refactory/workspaces``.
    root: Path
    #: Where the agent works: its working directory, and the root its tools may write.
    path: Path
    of: str = ""
    #: The commit (or tree) a clone's diff is taken from.
    base: str = ""
    #: What the agent's environment overrides: its PATH, HOME and virtual environment.
    env: dict[str, str | None] = field(default_factory=dict)
    #: The DSH sandbox runner that confines it, or "" when none can here.
    confine: str = ""
    #: Why it is not confined, when it is not.
    unconfined: str = ""
    #: How a clone was brought to this dispatch: cloned, kept, verified, reset or seeded.
    synced: str = ""
    #: Files a pending merge left conflicted: always part of the emission.
    conflicts: tuple[str, ...] = ()
    #: Whether the emission may delete a file; a run without a worktree cannot.
    deletes: bool = True
    #: What the preparation ran: installs and setup, or generate alone.
    prepared: str = ""
    #: What an install, generate or setup reported when it failed. The node still runs.
    problems: tuple[str, ...] = ()
    #: Files the preparation made or rewrote, by path, with their content's digest: left out
    #: of the emission while the agent leaves them as they were made.
    skip: dict[str, str] = field(default_factory=dict)
    #: Files whose line endings or end-of-file blank lines the last emission normalised,
    #: which the agent is told on its next dispatch.
    normalised: tuple[str, ...] = ()
    #: Files the run's generate command wrote while preparing the workspace, by digest as
    #: it left them. They are never carried: the run regenerates them, and an agent's edit
    #: to one is reported.
    generate_owned: dict[str, str] = field(default_factory=dict)
    #: Files in ``generate_owned`` the agent then changed, which it is told about.
    prepared_edits: tuple[str, ...] = ()
    #: A sealed step's cap on the whole of what its commands start (`seal.step_cap`):
    #: whether it has one, and what it is or why not.
    whole_step_cap: tuple[bool, str] | None = None
    #: A sealed step's own cgroup, where a delegated one caps it (`seal.step_cap`): removed
    #: once its processes are ended (`release_cgroup`); "" for any other.
    cgroup: str = ""
    #: A sealed step's tools (`is_sealed`), and the runner each of its commands runs
    #: under (`seal.runner_command`); empty for any other workspace.
    tools: tuple[str, ...] = ()
    runner: tuple[str, ...] = ()
    #: The backend that puts the runner in front of a sealed step's commands
    #: (`sealed_backend`): ``dsh`` (its sandbox provider) or ``claude_code`` (the
    #: adapter's hook); "" for any other workspace.
    backend: str = ""
    #: A sealed step's tool environment, where the item's Task declares one
    #: (`task.Task.tool_environment`): the Task, what the request says of it, and the
    #: interpreter its commands run as ``python3``; empty otherwise.
    tool_environment: dict[str, str] = field(default_factory=dict)
    #: A sealed step an operator added (`hand_on`): the steps that receive its reply, for
    #: the files it leaves without declaring them (`collect`); None for any other step.
    hand_on: dict[str, Any] | None = None
    #: The files a sealed step's workspace was given (`_seal`), each with its digest.
    laid: dict[str, str] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        """The workspace as the execution contract and the receipt record it."""
        return {
            "kind": self.kind, **({"of": self.of} if self.of else {}), "collect": self.collect,
            "path": str(self.path), **({"base": self.base} if self.base else {}),
            **({"sealed": True, "tools": list(self.tools)} if self.runner else {}),
            **({"backend": self.backend} if self.runner and self.backend == "claude_code" else {}),
            **({"added": True} if self.hand_on is not None and self.backend == "claude_code"
               else {}),
            **({"whole_step_cap": self.whole_step_cap[0], "cap": self.whole_step_cap[1]}
               if self.runner and self.whole_step_cap is not None else {}),
            **({"cgroup": self.cgroup} if self.runner and self.cgroup else {}),
            **({"tool_environment": dict(self.tool_environment)}
               if self.runner and self.tool_environment else {}),
            "sandbox": ("sealed: its files only, no network" if self.runner
                        else self.confine and f"workspace-write ({self.confine})"
                        or f"not confined: {self.unconfined}"),
            **({"synced": self.synced} if self.synced else {}),
            **({"prepared": self.prepared} if self.prepared else {}),
            **({"problems": list(self.problems)} if self.problems else {}),
            **({"normalised": list(self.normalised)} if self.normalised else {}),
            **({"prepared_edits": list(self.prepared_edits)} if self.prepared_edits else {}),
        }


def get_clone_preparer() -> Any | None:
    """The product's clone preparation, discovered through its entry point on first call."""
    global _clone_preparer
    if _clone_preparer is _UNSET:
        eps = importlib.metadata.entry_points(group="refactory.workspace_clone")
        if len(eps) > 1:
            raise RuntimeError(
                f"expected at most one 'refactory.workspace_clone' entry point, "
                f"got {len(eps)}: {[ep.name for ep in eps]}"
            )
        _clone_preparer = next(iter(eps)).load() if eps else None
    return _clone_preparer


def preparation_budget_s(declaration: Any, command_timeout_s: Any = None) -> int:
    """Seconds a node's dispatch reserves to prepare its workspace, beyond its session.

    A clone may run three installs (`invocations.INSTALL_TIMEOUT_S` each, as a check's
    envelope reserves), generate and setup (``command_timeout_s`` each, the mode's
    ``check_timeout_s``), and its own git work. A scratch folder is only made.
    """
    from refactory_dsh.invocations import INSTALL_TIMEOUT_S

    declared = workspace_declaration(declaration)
    if declared is None:
        return 0
    if declared["kind"] == "scratch":
        return SCRATCH_S
    command = int(float(command_timeout_s)) if command_timeout_s else DEFAULT_COMMAND_S
    return CLONE_S + 3 * INSTALL_TIMEOUT_S + 2 * command


def _slug(node: str) -> str:
    """A directory name for a node id: the id when it is one, else a digest of it."""
    if re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", node) and node not in (".", ".."):
        return node
    return hashlib.sha256(node.encode()).hexdigest()[:16]


@contextmanager
def dispatched(workdir: Path, node: str, declaration: Any, *, knobs: dict[str, Any] | None = None,
               facts: dict[str, Any] | None = None, route: dict[str, Any] | None = None,
               runtime_root: Path | None = None, budget: Any = None,
               fresh: bool = False, tools: Any = (), reads: Any = (),
               earlier: Sequence[str] = (),
               hand_on: Mapping[str, Any] | None = None) -> Iterator[Workspace | None]:
    """Prepare ``node``'s workspace for one dispatch and hold it until the block ends.

    Yields None when the node declares none, and the caller dispatches as before. The
    node's workspace is locked for the block: one dispatch at a time works in it.
    ``fresh`` discards only this node's previous workspace under that same lock, for
    a retry after a settled timeout. Ordinary dispatches retain their clone reuse.
    ``earlier`` names the files a sealed step sent back by a gate wrote on its previous
    visit (`agent_delivery.earlier_outputs`): copied in beside its reads, from where
    each is now.
    """
    declared = workspace_declaration(declaration)
    if declared is None:
        yield None
        return
    workdir = Path(workdir).resolve()
    root = workdir / ROOT / _slug(node)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if fresh:
                _release_recorded(root)
                # Keep the lock inode: removing it would let another dispatch acquire
                # a new lock while this one is still preparing the replacement.
                for entry in root.iterdir():
                    if entry.name == "lock":
                        continue
                    if entry.is_dir() and not entry.is_symlink():
                        failures = _remove_tree(entry)
                        if failures:
                            raise WorkspaceError(f"cannot discard timed-out workspace {entry}: {failures[0]}")
                    else:
                        entry.unlink()
            place = prepare(workdir, node, declared, knobs=knobs, facts=facts, route=route,
                            runtime_root=runtime_root, budget=budget, tools=tools, reads=reads,
                            earlier=earlier)
            if place is not None and place.runner and hand_on is not None:
                place.hand_on = dict(hand_on)
            if place is not None and place.kind == "clone":
                _clear_stale_git_locks(place.path)
            try:
                yield place
            finally:
                # However the dispatch ended (collected, failed, timed out): a sealed step's
                # cgroup goes with it, once what it left running is ended.
                if place is not None and place.cgroup:
                    release_cgroup(place.path, place.cgroup)
                # The copies a sealed Claude Code step's Reads were given (the adapter's
                # hook, `<workspace>.reads`) go with the dispatch too.
                if place is not None and place.backend == "claude_code":
                    for reads in root.glob("*.reads"):
                        shutil.rmtree(reads, ignore_errors=True)
                    # And the adapter's session facts beside it, collected or not.
                    for facts in root.glob(f"*{SESSION_SUFFIX}"):
                        facts.unlink(missing_ok=True)
                # And the step's own /tmp (`task.ToolEnvironment.private_tmp`).
                if place is not None and place.runner:
                    shutil.rmtree(root / SEAL_TMP, ignore_errors=True)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def prepare(workdir: Path, node: str, declaration: Any, *, knobs: dict[str, Any] | None = None,
            facts: dict[str, Any] | None = None, route: dict[str, Any] | None = None,
            runtime_root: Path | None = None, budget: Any = None, tools: Any = (),
            reads: Any = (), earlier: Sequence[str] = ()) -> Workspace | None:
    """``node``'s workspace, made ready for a dispatch; None when it declares none.

    A scratch folder is made afresh. With ``tools`` the node runs sealed (`is_sealed`):
    its ``reads`` are copied in, and each command runs under the seal (`seal`). A clone is prepared by the product's preparer: once
    per run, then brought to the run's last attempt (or kept at its base) on each later
    dispatch. Raises `WorkspaceError` when it cannot be.
    """
    declared = workspace_declaration(declaration)
    if declared is None:
        return None
    workdir = Path(workdir).resolve()
    root = workdir / ROOT / _slug(node)
    root.mkdir(parents=True, exist_ok=True)
    # An earlier dispatch's cgroup that outlived it (its runner or its run died) goes first.
    _release_recorded(root)
    route = route or {}
    if route.get("worker_backend") == "openshell" and not _opted_in(OPENSHELL_OPT_IN):
        raise WorkspaceError(
            f"agent node {node!r} works in a workspace, and a workspace on the openshell backend is "
            "experimental: it has had no live run. Set "
            f"{OPENSHELL_OPT_IN[0]}={OPENSHELL_OPT_IN[1]} to use it anyway, or route the node to dsh")
    tools = tuple(tools or ())
    if tools:
        _check_sealed(node, declared, tools, route)
    # A sealed step's commands run under refactory's runner, never DSH's (`seal`).
    confine, unconfined = ("seal", "") if tools else confinement(route, runtime_root)
    if not confine and _needs_confinement(route) and not _opted_in(UNCONFINED_OPT_IN):
        # Its shell would run with full access to the person's files and DSH home while the
        # prompt asks it to install and run things: refused, unless the person chose that.
        raise WorkspaceError(
            f"agent node {node!r} works in a workspace with a shell, and nothing on this machine "
            f"can confine it ({unconfined}). Install bubblewrap, or run where Landlock is enabled; "
            f"or set {UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} to let it run with full access")
    if declared["kind"] == "scratch":
        workspace = _prepare_scratch(root, node, declared)
    else:
        preparer = get_clone_preparer()
        if preparer is None:
            raise RuntimeError(
                f"agent node {node!r} works in a clone, and no 'refactory.workspace_clone' entry point "
                "is installed to prepare one; re-run `uv sync` or `./install.sh`")
        knobs = dict(knobs or {})
        command_s = int(float(knobs.get("check_timeout_s") or DEFAULT_COMMAND_S))
        prepared = preparer(workdir, root, declared["of"], facts=dict(facts or {}),
                            command_timeout_s=command_s, budget=budget)
        workspace = Workspace(
            node=node, kind="clone", of=declared["of"], collect=declared["collect"], root=root,
            path=Path(prepared["path"]), base=str(prepared["base"]), env=dict(prepared.get("env") or {}),
            synced=str(prepared.get("synced", "")), conflicts=tuple(prepared.get("conflicts") or ()),
            deletes=bool(prepared.get("deletes", True)), prepared=str(prepared.get("prepared", "")),
            problems=tuple(str(problem) for problem in prepared.get("problems") or ()),
            skip=dict(prepared.get("skip") or {}),
            generate_owned=dict(prepared.get("generate_owned") or {}))
        if workspace.problems:
            _warn(f"preparing agent node {node!r}'s workspace reported: " + "; ".join(workspace.problems))
    workspace.confine, workspace.unconfined = confine, unconfined
    if tools:
        _seal(workspace, workdir, tools, reads, earlier)
    workspace.env["BASH_ENV"] = str(_tool_env(root))
    previous = _json(root / "collected.json")
    workspace.normalised = tuple(previous.get("normalised") or ())
    workspace.prepared_edits = tuple(previous.get("prepared_edits") or ())
    _write_json(root / "dispatch.json", workspace.describe())
    if not workspace.confine:
        _warn(f"agent node {node!r} works in {workspace.path} without DSH's workspace-write policy "
              f"({workspace.unconfined}); its tools keep the access a node has without a workspace")
    return workspace


def sealed_steps(model: Any) -> tuple[bool, str]:
    """Whether a step that runs its tools sealed can run in a run on ``model``: the seal
    runs on this machine (`seal.available`), and the run's client can move the step onto
    the dsh backend with its model (`DshModelClient.for_sealed`; a client without routes,
    a test's scripted model, runs it where it is). The request's offer and an attempt's
    acceptance both take this answer, and each runtime moves a sealed step the same way."""
    from refactory_dsh import seal

    ok, why = seal.available()
    if not ok:
        return False, why
    sealed = getattr(model, "for_sealed", None)
    if callable(sealed):
        try:
            sealed()
        except ValueError as exc:
            return False, str(exc)
    return True, ""


def sealed_step(model: Any, node_id: str, node: Mapping[str, Any]) -> tuple[bool, str]:
    """Whether the sealed step ``node`` (a node state) can run in a run on ``model``, on the
    client its dispatch takes: its node's and role's route (`for_node`), its own route
    (`with_step_route`), then the sealed route (`for_sealed_step`), as both runtimes take
    them. An attempt refuses a new sealed step on this answer (``E-new-node-tools``)."""
    ok, why = sealed_steps(None)
    if not ok:
        return False, why
    client = model
    try:
        if callable(getattr(client, "for_node", None)):
            client = client.for_node(node_id, role=str(node.get("role") or "ceo"))
        if node.get("route") and callable(getattr(client, "with_step_route", None)):
            client = client.with_step_route(node["route"])
        for_sealed_step(client, node_id, True, node.get("tools") or ())
    except (WorkspaceError, ValueError) as exc:
        return False, str(exc)
    return True, ""


def for_sealed_step(client: Any, node: str, sealed: bool, tools: Any = ()) -> Any:
    """``client`` for agent node ``node``'s dispatch: moved to the sealed route
    (`sealed_steps`) when it runs its tools sealed (``sealed``, `is_sealed`), else as it is.
    A step with Claude Code's tools (`sealed_backend` ``claude_code``) stays on its route,
    which must be the claude_code backend in a mode `CLAUDE_SEALED_MODES` names
    (`DshModelClient.for_claude_sealed`); a client without routes (a test's scripted model)
    runs it where it is."""
    if sealed and sealed_backend(tools) == "claude_code":
        check = getattr(client, "for_claude_sealed", None)
        if not callable(check):
            return client
        try:
            return check()
        except ValueError as exc:
            raise WorkspaceError(f"agent node {node!r} runs Claude Code's tools sealed: {exc}") from None
    if sealed and callable(getattr(client, "for_sealed", None)):
        try:
            return client.for_sealed()
        except ValueError as exc:
            raise WorkspaceError(f"agent node {node!r} runs its tools sealed: {exc}") from None
    return client


def _check_sealed(node: str, declared: dict[str, str], tools: tuple[str, ...],
                  route: dict[str, Any]) -> None:
    """Refuse a sealed step that cannot run sealed here: never run it with less."""
    from refactory_dsh import seal

    backend = sealed_backend(tools)
    if not backend or declared["kind"] != "scratch":
        raise WorkspaceError(
            f"agent node {node!r} lists tools {list(tools)}: a step runs only tools from "
            f"{', '.join(SEALED_TOOLS)} (or Claude Code's {', '.join(CLAUDE_CODE_TOOLS)}), "
            "sealed in a 'scratch' workspace")
    if backend == "claude_code":
        if route and (route.get("worker_backend") != "claude_code"
                      or (route.get("permission_mode") or "skip") not in CLAUDE_SEALED_MODES):
            raise WorkspaceError(
                f"agent node {node!r} runs Claude Code's tools sealed, which only the claude_code "
                f"worker backend in {' or '.join(map(repr, CLAUDE_SEALED_MODES))} permission mode "
                f"can do; this route is {route.get('worker_backend')!r} "
                f"({route.get('permission_mode') or 'skip'})")
    elif (route.get("worker_backend") or "dsh") != "dsh" or (route.get("permission_mode") or "skip") != "skip":
        raise WorkspaceError(
            f"agent node {node!r} runs its tools sealed, which only the dsh worker backend in "
            f"'skip' permission mode can do; this route is {route.get('worker_backend')!r} "
            f"({route.get('permission_mode') or 'skip'})")
    ok, why = seal.available()
    if not ok:
        raise WorkspaceError(f"agent node {node!r} runs its tools sealed, and the seal cannot run "
                             f"here: {why}")


def _seal(workspace: Workspace, workdir: Path, tools: tuple[str, ...], reads: Any,
          earlier: Sequence[str] = ()) -> None:
    """Make ``workspace`` sealed: copy in the files the node reads (by their names, inside
    the run directory only; a folder, the run directory itself, or a file the run
    directory lacks is refused), keep its temporary files inside it, and set its runner.

    ``earlier`` (`agent_delivery.earlier_outputs`) names the node's own files from its
    previous visit: each copied in under its name from where it is in the run directory
    now (`agent_delivery.earlier_file`), held to the same rules; one that is gone, or
    that a read already put there, is left out."""
    from refactory_dsh import seal

    workdir = Path(workdir).resolve()
    ws_root = workspace.path.resolve()

    def copy_in(name: str, where: str, *, required: bool) -> None:
        source = (workdir / where).resolve()
        target = (workspace.path / name).resolve()
        if (not str(name).strip() or source == workdir or not source.is_relative_to(workdir)
                or ws_root.is_relative_to(source) or target == ws_root
                or not target.is_relative_to(ws_root)):
            raise WorkspaceError(f"agent node {workspace.node!r} reads {name!r}, which is not a file "
                                 "of the run directory")
        try:
            # Opened without following a link, so a link swapped in after the check is
            # refused rather than copied from wherever it points.
            fd = os.open(source, _NOFOLLOW)
        except FileNotFoundError:
            if not required:
                return
            raise WorkspaceError(f"agent node {workspace.node!r} reads {name!r}, which the run "
                                 "directory does not have; a sealed step sees only the files "
                                 "it reads, so it does not run without one") from None
        try:
            mode = os.fstat(fd).st_mode
            if not stat.S_ISREG(mode):
                # A folder could hold other items' answers: a read names one file an
                # upstream step writes.
                raise WorkspaceError(f"agent node {workspace.node!r} reads {name!r}, which is not "
                                     "a file; a sealed step reads files an upstream step writes, "
                                     "one by one, never a folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                made = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
            except FileExistsError:
                if required:
                    raise
                return
            digest = hashlib.sha256()
            with os.fdopen(made, "wb") as copy:
                while chunk := os.read(fd, 1 << 20):
                    copy.write(chunk)
                    digest.update(chunk)
            workspace.laid[str(PurePosixPath(name))] = digest.hexdigest()
        finally:
            os.close(fd)

    for name in reads or ():
        copy_in(name, name, required=True)
    if earlier:
        from refactory_dsh.agent_delivery import earlier_file

        for name in earlier:
            where = earlier_file(workdir, workspace.node, name)
            if where is not None:
                copy_in(name, str(where.relative_to(workdir)), required=False)
    # What a step an operator added left without declaring it, for this step: exactly
    # what `handed_for` computes, which the prompt and the records say too. A path that
    # is there already was laid on an earlier dispatch into this workspace.
    try:
        handed = handed_for(workdir, workspace.node)["laid"]
    except Exception:  # noqa: BLE001 - handing on never fails a step
        handed = []
    for writer, name, target in handed:
        try:
            copy_in(target, str(HANDED / _slug(writer) / "files" / name), required=False)
        except (WorkspaceError, OSError) as error:
            _warn(f"agent node {workspace.node!r}: a file the step {writer!r} left for it "
                  f"could not be laid in its workspace ({type(error).__name__})")
    workspace.tools = tools
    workspace.backend = sealed_backend(tools)
    tool_path = _tool_path(workspace, workdir)
    cap = seal.step_cap(workspace.path)
    try:
        workspace.runner = tuple(seal.runner_command(workspace.path, cap, tool_path))
    except BaseException:
        if cap.cgroup:
            release_cgroup(workspace.path, cap.cgroup)
        raise
    workspace.whole_step_cap = (cap.capped, cap.how)
    workspace.cgroup = cap.cgroup
    # What the runner records beside the workspace belongs to this dispatch alone.
    from refactory_dsh.seal_reaper import incidents_path, notes_path

    for record in (incidents_path(str(workspace.path)), notes_path(str(workspace.path)),
                   session_path(workspace.path)):
        Path(record).unlink(missing_ok=True)


#: Beside a sealed step's workspaces: the folder holding its Task's interpreter as
#: ``python3`` and ``python`` (`seal.tool_path`).
TOOL_BIN = "tool-bin"
#: The declared write a sealed Claude Code step's session facts are collected under: the
#: Claude Code adapter writes them beside the workspace (`session_path`), where no sealed
#: command can read or write them, never inside it; a file of this name the session left in
#: its workspace is never collected.
SEALED_SESSION = ".refactory-session.json"
#: What follows the workspace's path in the adapter's file beside it.
SESSION_SUFFIX = ".session.json"


def is_session_log(name: str) -> bool:
    """Whether the declared write ``name`` is a sealed step's session facts: `SEALED_SESSION`
    itself, or that name in a folder of the pass (``inspect/.refactory-session.json``), so
    several sealed steps of one pass each keep their own."""
    return PurePosixPath(str(name)).name == SEALED_SESSION


def own_session_log(node: str, writes: Sequence[str]) -> str | None:
    """Where the session facts of a sealed step that declares no session log are kept:
    ``<node>/.refactory-session.json``, where a mode's own steps declare theirs, so a
    step an edit added leaves its tool calls beside them. None when it declares one, or
    when its id is no plain name."""
    if any(is_session_log(name) for name in writes) or not re.fullmatch(r"[A-Za-z0-9_.-]+", node) \
            or node.strip(".") == "":
        return None
    return f"{node}/{SEALED_SESSION}"


def _keep_own_session(workspace: "Workspace", workdir: Path, writes: Sequence[str],
                      source: Path | None = None) -> None:
    """Keep a sealed Claude Code step's session facts in its item's pass folder when it
    declares no session log (`own_session_log`): on every dispatch, answered or not.
    Nothing outside a data pass, where no item record reads them."""
    from refactory_dsh.items import PASS_MARKER

    if not workspace.runner or workspace.backend != "claude_code":
        return
    name = own_session_log(workspace.node, writes)
    if name is not None and (Path(workdir) / PASS_MARKER).exists():
        # ``source``: where the adapter wrote them, when the workspace has moved since.
        _collect_session(source or session_path(workspace.path), Path(workdir) / name)


def asked_writes(workspace: Any, writes: Sequence[str]) -> list[str]:
    """The declared ``writes`` a dispatch in ``workspace`` (a `Workspace`, or None in the run
    directory) is asked for, held to and collected: all of them for a sealed Claude Code
    step, whose adapter writes its session log; all but session logs (`is_session_log`) for
    any other. Nothing writes that record there, so the agent is never asked for one in
    its prompt, a missing one never fails the step, and a file of that name it wrote is
    never taken (`node_retry.deliver`, both runtimes)."""
    if workspace is not None and workspace.runner and workspace.backend == "claude_code":
        return list(writes)
    return [name for name in writes if not is_session_log(name)]


def session_path(workspace: str | Path) -> Path:
    """Where the Claude Code adapter leaves a sealed session's facts: beside its workspace
    (the adapter's ``recordSealedSession``)."""
    return Path(os.path.realpath(workspace) + SESSION_SUFFIX)


#: Beside it: the step's own folder bound at ``/tmp`` where the Task asks for one
#: (`task.ToolEnvironment.private_tmp`).
SEAL_TMP = "seal-tmp"


def _tool_path(workspace: Workspace, workdir: Path) -> Any:
    """The tool environment of ``workspace``'s sealed step (`seal.step_environment`): the one
    the Task of the item's pass ``workdir`` declares, else the run's package's own
    libraries; made ready for ``workspace`` (`seal.tool_path`) and recorded on it; ``None``
    when there is neither. One that cannot be given (its interpreter is missing, fails the
    Task's check, or runs from a folder the seal must not show) is refused: never run with
    less than declared."""
    from refactory_dsh import seal
    from refactory_dsh.package_env import PackageEnvError
    from refactory_dsh.task import TaskError

    try:
        found = seal.step_environment(workdir, node_id=workspace.node or '')
    except (TaskError, ImportError, PackageEnvError) as exc:
        raise WorkspaceError(f"agent node {workspace.node!r}: the Task's tool environment "
                             f"cannot be read: {exc}") from exc
    if found is None:
        return None
    ref, environment, own_env = found
    from refactory_dsh.items import run_roots

    try:
        tool_path = seal.tool_path_from_environment(
            environment, workspace.root / TOOL_BIN, workspace=workspace.path,
            runs=run_roots(workdir), tmp_dir=workspace.root / SEAL_TMP, workdir=workdir,
            own_env=own_env)
    except Exception as exc:  # noqa: BLE001 - the Task's own check, said with its reason
        whose = ref if own_env else f"Task {ref!r}'s"
        raise WorkspaceError(f"agent node {workspace.node!r} runs its tools sealed with "
                             f"{whose} tool environment, which cannot be given: "
                             f"{type(exc).__name__}: {exc}") from exc
    workspace.tool_environment = {("package_env" if own_env else "task"): own_env or ref,
                                  "summary": environment.summary, "python": tool_path.python}
    return tool_path


def _opted_in(opt_in: tuple[str, str]) -> bool:
    return os.environ.get(opt_in[0], "") == opt_in[1]


def _needs_confinement(route: dict[str, Any]) -> bool:
    """Whether refactory sets this node's sandbox policy: the dsh backend in ``skip`` mode.

    ``default`` keeps DSH's own policy (workspace-write at the session's folder), and a
    native backend (codex, Claude Code) runs under its own settings. A client with no
    route (a test's scripted model) runs nothing to confine.
    """
    return bool(route) and (route.get("worker_backend") or "dsh") == "dsh" and \
        (route.get("permission_mode") or "skip") == "skip"


def _tool_env(root: Path) -> Path:
    """The ``BASH_ENV`` file that drops the run's variables from the workspace's shell."""
    patterns = "|".join(RUN_VARIABLES)
    path = root / TOOL_ENV
    path.write_text(
        "# Written by refactory (workspace.py): the run's own variables are not the project's.\n"
        "for __refactory_name in $(compgen -e); do\n"
        f"  case \"$__refactory_name\" in {patterns}) unset \"$__refactory_name\" ;; esac\n"
        "done\n"
        "unset __refactory_name BASH_ENV\n")
    return path


def tool_dsh_home(cwd: Path) -> Path:
    """The DSH home a workspace's shell is given (`workers.write_patch`): its own, inside it.

    DSH hands its bash tool the DSH home its process runs with; a command the builder runs
    there (an installer that registers a profile, say) would then change the person's.
    """
    return Path(cwd) / OWN / "dsh-home"


#: What a mode run says in the shell of a package's reviewers (`in_tool_shell`), where the
#: QA director's live runs are the check's (`qa_cases`): one line, with no profile path
#: and no command that makes one (X29: the old error taught an agent to build a DSH
#: profile, and one then read the person's).
TOOL_SHELL_REFUSAL = ("This shell cannot run a mode: it has no model. Write your inputs to "
                      "`qa-cases/` and the run executes them; results land in "
                      "`qa-live-runs.json`.")

#: The same, in any other agent's shell (a builder's, design's reviewers'), and for any
#: command there that needs a model (`dsh_profile.requirement`, `refactory doctor`).
TOOL_SHELL_REFUSAL_ANY = ("This shell cannot run a mode: it has no model. The run runs "
                          "the mode itself, in its check.")


class ToolShellRefused(SystemExit):
    """A mode run asked for in an agent's shell: exits non-zero with its one line
    (`tool_shell_refusal`), past any ``except Exception`` on the way out."""

    def __init__(self, message: str = "") -> None:
        super().__init__(message or tool_shell_refusal())


def _is_tool_home(value: str) -> bool:
    if not value.strip():
        return False
    path = Path(value.strip()).expanduser()
    try:
        path = path.resolve()
    except OSError:
        pass
    return path.name == "dsh-home" and path.parent.name == OWN


#: Set, to the run's folder, in the environment of every command an agent runs through the
#: run's ``in-worktree`` wrapper (`worktree.write_wrapper`). The wrapper starts the command
#: with ``env -i``, which takes ``DSH_HOME`` away with everything else: this is what still
#: says the command is an agent's. Not a secret; passed on by the sandbox's and the check's
#: allowlists (`sandbox._ALLOWED_ENV`, `worktree.CHECK_ENV`).
AGENT_SHELL_ENV = "REFACTORY_AGENT_SHELL"


def in_tool_shell(environ: Mapping[str, str] | None = None) -> bool:
    """Whether this process runs in an agent's shell: it is marked as one
    (`AGENT_SHELL_ENV`, a command run through the run's ``in-worktree`` wrapper), or its
    ``DSH_HOME`` (or the model home a nested command is told,
    ``REFACTORY_MODEL_DSH_HOME``) is a workspace's own (`tool_dsh_home`,
    ``<workspace>/.refactory/dsh-home``), which holds no profile and no key. Not the
    person's home, and not a confined run's (``<run>/.agent/dsh-home``,
    `run_confine.prepare_dsh_home`), whose agents have the run's model."""
    env = os.environ if environ is None else environ
    if (env.get(AGENT_SHELL_ENV) or "").strip():
        return True
    return any(_is_tool_home(env.get(name) or "") for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME"))


def tool_shell_refusal(environ: Mapping[str, str] | None = None) -> str:
    """The one line an agent's shell is told (`in_tool_shell`): `TOOL_SHELL_REFUSAL` in a
    package run's own folder, whose QA writes ``qa-cases/`` (its ``facts.json`` says
    ``acceptance`` ``package``); `TOOL_SHELL_REFUSAL_ANY` anywhere else."""
    env = os.environ if environ is None else environ
    runs: list[Path] = []
    # The run the wrapper's mark names, then the run each tool home lies in.
    marked = (env.get(AGENT_SHELL_ENV) or "").strip()
    if marked.startswith(("/", "~")):
        runs.append(Path(marked).expanduser())
    for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME"):
        value = env.get(name) or ""
        if _is_tool_home(value):
            runs.append(Path(value.strip()).expanduser().resolve().parent.parent)
    for run in runs:
        try:
            facts = json.loads((run / "facts.json").read_text())
        except (OSError, ValueError):
            continue
        if isinstance(facts, dict) and facts.get("acceptance") == "package":
            return TOOL_SHELL_REFUSAL
    return TOOL_SHELL_REFUSAL_ANY


def refuse_in_tool_shell() -> None:
    """Raise `ToolShellRefused` in an agent's shell (`in_tool_shell`); return elsewhere."""
    if in_tool_shell():
        raise ToolShellRefused()


def ensure_tool_profiles() -> None:
    """Fill the tool shell's DSH home with profiles on first use.

    Triggered only when ``REFACTORY_TOOL_DSH_HOME`` and
    ``REFACTORY_TOOL_DSH_HOME_SOURCE`` are set — explicit markers the dispatch
    path sets only for workspace workers (`model.DshModelClient._complete`).
    Fills only when ``DSH_HOME`` resolves to the marked tool home, so a command
    that redirects ``DSH_HOME`` elsewhere does not get an unexpected write.
    """
    marked_home = os.environ.get("REFACTORY_TOOL_DSH_HOME", "").strip()
    source = os.environ.get("REFACTORY_TOOL_DSH_HOME_SOURCE", "").strip()
    if not marked_home or not source:
        return
    dsh = os.environ.get("DSH_HOME", "").strip()
    if not dsh:
        return
    dsh_path = Path(dsh).resolve()
    if dsh_path != Path(marked_home).resolve():
        return
    source_path = Path(source).resolve()
    if dsh_path == source_path:
        return
    if (dsh_path / "profiles").is_dir():
        return
    from refactory_dsh.run_confine import _copy_dsh_profiles
    dsh_path.mkdir(parents=True, exist_ok=True)
    _copy_dsh_profiles(source_path, dsh_path)


def cache_environment(home: Path) -> dict[str, str | None]:
    """Tool caches inside ``home``, which the agent may write, and none outside it.

    The sandbox lets the agent write only its workspace: pnpm's store, uv's cache and the
    XDG cache directory that a person's environment or the check's (which names the store
    the install used) points elsewhere are read-only there, and pnpm and uv then fail.
    """
    return {"pnpm_config_store_dir": None, "UV_CACHE_DIR": str(Path(home) / ".cache" / "uv"),
            "XDG_CACHE_HOME": str(Path(home) / ".cache")}


def strip_run_paths(env: dict[str, str], run_worktree: str | Path | None) -> dict[str, str]:
    """``env`` with the run worktree's ``.venv/bin`` and ``node_modules/.bin`` off its PATH.

    A workspace imports its own code: the run worktree's environment first on PATH would
    make ``python`` and the project's tools the worktree's, whose editable install
    imports the worktree and not the workspace.
    """
    if not run_worktree:
        return dict(env)
    worktree = Path(run_worktree)
    exclude = {str(worktree / ".venv" / "bin"), str(worktree / "node_modules" / ".bin")}
    kept = [entry for entry in env.get("PATH", "").split(os.pathsep) if entry and entry not in exclude]
    return {**env, "PATH": os.pathsep.join(kept)}


def _run_worktree(workdir: Path) -> str | None:
    """The run worktree's path, through the product's worktree-state bridge, when the run has one."""
    from refactory_dsh.agent_delivery import get_worktree_state

    state = get_worktree_state()
    found = state.recorded(workdir) if state is not None else None
    return str(found.path) if found is not None else None


def _prepare_scratch(root: Path, node: str, declared: dict[str, str]) -> Workspace:
    """A fresh empty folder for this dispatch; an earlier dispatch's is removed first.

    Its HOME is the folder itself, so the folder is empty when the agent starts and
    nothing outside it is the agent's to write. The run worktree's environment is taken
    off its PATH, as a clone's is.
    """
    previous = sorted(entry for entry in root.glob("scratch-*") if entry.is_dir())
    for entry in previous:
        shutil.rmtree(entry, ignore_errors=True)
    number = 1 + max((int(entry.name.removeprefix("scratch-")) for entry in previous
                      if entry.name.removeprefix("scratch-").isdigit()), default=0)
    path = root / f"scratch-{number}"
    path.mkdir(parents=True)
    from refactory_dsh.invocations import HOOK_SUPPRESS

    run_worktree = _run_worktree(root.parent.parent.parent)
    env: dict[str, str | None] = {"HOME": str(path), **HOOK_SUPPRESS, **cache_environment(path)}
    if run_worktree:
        env["PATH"] = strip_run_paths(dict(os.environ), run_worktree)["PATH"]
        # The worktree's own virtual environment, which the run's environment overlay
        # names, is not this folder's.
        env["VIRTUAL_ENV"] = None
    return Workspace(node=node, kind="scratch", collect=declared["collect"], root=root, path=path,
                     env=env, synced="fresh", deletes=False)


# ── confinement ───────────────────────────────────────────────────────────────

def confinement(route: dict[str, Any] | None, runtime_root: Path | None = None) -> tuple[str, str]:
    """Which DSH sandbox runner confines a workspace's tools here, or "" and why none does.

    Only the ``dsh`` backend in ``skip`` mode is given a policy row (`workers.permission_patch`):
    another backend brings its own sandbox, and ``default`` keeps DSH's own default.
    DSH fails a confined command closed where its runner chain has no working runner, so
    the policy is set only where one works here: bubblewrap or Landlock on Linux,
    Seatbelt on macOS. Elsewhere the node keeps today's full access, and the dispatch
    record and a warning say so.
    """
    route = route or {}
    backend = route.get("worker_backend", "dsh") or "dsh"
    if backend != "dsh":
        return "", f"the {backend} worker backend runs the agent under its own sandbox settings"
    if (route.get("permission_mode") or "skip") != "skip":
        return "", "the route's permission mode is 'default', so DSH's own policy applies"
    if _opted_in(UNCONFINED_OPT_IN):
        return "", f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]}"
    if runtime_root is None:
        from refactory_dsh.paths import dsh_root

        runtime_root = dsh_root()
    return _sandbox_runner(str(Path(runtime_root).expanduser().resolve()))


@functools.lru_cache(maxsize=8)
def _sandbox_runner(runtime_root: str) -> tuple[str, str]:
    """The first runner of DSH's chain that works on this machine, probed once per process."""
    if sys.platform == "darwin":
        return ("seatbelt", "") if shutil.which("sandbox-exec") else ("", "sandbox-exec is not available")
    if not sys.platform.startswith("linux"):
        return "", f"DSH has no local sandbox runner for {sys.platform} here"
    bwrap = shutil.which("bwrap")
    if bwrap and _runs([bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--unshare-pid", "--proc", "/proc",
                        "--die-with-parent", "--", "true"]):
        return "bwrap", ""
    launcher = _landlock_launcher(Path(runtime_root))
    if launcher is not None and _runs([str(launcher), "--probe"]):
        return "landlock", ""
    return "", "neither bubblewrap nor DSH's Landlock launcher can confine a command on this machine"


def _runs(argv: list[str]) -> bool:
    try:
        return subprocess.run(argv, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _landlock_launcher(runtime_root: Path) -> Path | None:
    """DSH's Landlock launcher in the runtime's installed packages, as DSH resolves it."""
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(
        platform.machine().lower(), platform.machine().lower())
    package = f"node-addon-system-linux-{arch}"
    candidates = [runtime_root / "node_modules" / "@deepseek-ai" / package / "bin" / "landlock-run",
                  *sorted((runtime_root / "node_modules" / ".pnpm").glob(
                      f"@deepseek-ai+{package}@*/node_modules/@deepseek-ai/{package}/bin/landlock-run"))]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


# ── the session ───────────────────────────────────────────────────────────────

def ask(workspace: Workspace, client: Any, prompt: str, *, workdir: Path, system: str | None = None) -> str:
    """One completion with the agent working in ``workspace``.

    ``workdir`` stays the run directory, where the client writes its receipt. The client
    must take ``cwd``: a text-only client has nowhere to put the agent, and asking it
    anyway would collect a workspace nothing worked in.
    """
    route = client.route() if callable(getattr(client, "route", None)) else {}
    if route.get("worker_backend") == "openshell":
        return _complete_in_openshell(workspace, client, prompt, workdir=Path(workdir), system=system or "")
    import inspect

    try:
        parameters = dict(inspect.signature(client.complete).parameters)
    except (TypeError, ValueError):  # pragma: no cover - a builtin
        parameters = {}
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        parameters.update(dict.fromkeys(("cwd", "env", "confine", "system", "seal")))
    if "cwd" not in parameters:
        raise WorkspaceError(
            f"agent node {workspace.node!r} works in a workspace, and its model client cannot run an "
            "agent anywhere but its own directory: its complete() takes no cwd")
    kwargs: dict[str, Any] = {"workdir": Path(workdir), "cwd": workspace.path}
    if system is not None:
        kwargs["system"] = system
    if "env" in parameters:
        kwargs["env"] = agent_env(workspace, route)
    if "confine" in parameters:
        kwargs["confine"] = bool(workspace.confine)
    if workspace.runner:
        if "seal" not in parameters:
            raise WorkspaceError(f"agent node {workspace.node!r} runs its tools sealed, and its "
                                 "model client cannot seal them: its complete() takes no seal")
        kwargs["confine"] = True
        kwargs["seal"] = {"tools": list(workspace.tools), "runner": list(workspace.runner),
                          **({"backend": workspace.backend}
                             if workspace.backend == "claude_code" else {})}
    try:
        return str(client.complete(prompt, **kwargs))
    except Exception:
        if workspace.runner:
            # A seal that failed while the session ran (a Claude Code step whose tool call
            # passed no hook, the adapter's `sealGuard`) is the harness's failure, not the
            # model's: said as one (`SealFailed`) wherever the session's own error came from.
            from refactory_dsh.seal_reaper import incidents_path

            _raise_seal_incidents(workspace.node, Path(incidents_path(str(workspace.path))))
        raise


def agent_env(workspace: Workspace, route: dict[str, Any]) -> dict[str, str | None]:
    """What the agent's process environment overrides for ``workspace``.

    A native backend (codex, Claude Code) keeps the person's HOME and cache directory:
    its CLI finds its login there, and its own sandbox, not DSH's, confines its tools.
    """
    env = dict(workspace.env)
    if (route.get("worker_backend") or "dsh") not in ("dsh", "openshell"):
        for name in ("HOME", "XDG_CACHE_HOME"):
            env.pop(name, None)
    return env


#: The agent an OpenShell sandbox runs: Claude Code, the binary the gateway's
#: ``claude-code`` provider lets reach the model, with the prompt and the reply as files
#: of the uploaded workspace, so both travel with it.
OPENSHELL_AGENT = ("claude -p --permission-mode bypassPermissions "
                   "< .refactory/session/prompt.md > .refactory/session/response.md")


def _complete_in_openshell(workspace: Workspace, client: Any, prompt: str, *, workdir: Path,
                           system: str = "") -> str:
    """Run the session in an OpenShell sandbox holding ``workspace``, then bring it back.

    The workspace is packed with `openshell_backend.pack_workspace`, the agent runs
    inside the sandbox, and `openshell_backend.download_artifacts` returns the folder,
    whose files `sync_back` lays over the workspace here. `collect` then reads it as it
    reads a local one, so both backends deliver through one collect path.
    """
    from refactory_dsh import openshell_backend
    from refactory_dsh.model import DEFAULT_TIMEOUT_S, node_session_budget_s

    session = workspace.path / OWN / "session"
    session.mkdir(parents=True, exist_ok=True)
    (session / "prompt.md").write_text(f"{system}\n\n{prompt}" if system else prompt)
    (session / "response.md").unlink(missing_ok=True)
    context = client.context() if callable(getattr(client, "context", None)) else {}
    attempts = (client.retry_attempts() if callable(getattr(client, "retry_attempts", None))
                else int(context.get("attempts") or 1))
    timeout = node_session_budget_s(attempts,
                                    int(context.get("timeout_s") or DEFAULT_TIMEOUT_S))
    staging = workspace.root / "openshell"
    shutil.rmtree(staging, ignore_errors=True)
    if workspace.kind == "clone":
        # The clone borrows the target's objects through a path on this machine, which the
        # sandbox does not have: it gets its own copy of them first.
        dissociate(workspace.path)
    code, downloaded = openshell_backend.run_workspace_session(
        workspace.path, ["sh", "-c", OPENSHELL_AGENT], context=context, timeout=timeout,
        dest=staging, receipts=Path(workdir))
    if downloaded is None:
        raise WorkspaceError(f"agent node {workspace.node!r}: the OpenShell sandbox's workspace could not "
                             "be downloaded, so its work cannot be collected")
    sync_back(downloaded, workspace.path)
    response = downloaded / OWN / "session" / "response.md"
    if code != 0:
        raise WorkspaceError(f"agent node {workspace.node!r}: the agent in the OpenShell sandbox exited {code}")
    return response.read_text() if response.is_file() else ""


def dissociate(repo: Path) -> None:
    """Give a clone made with ``--shared`` its own objects, so it is a repository anywhere."""
    alternates = Path(repo) / ".git" / "objects" / "info" / "alternates"
    if not alternates.is_file():
        return
    _git(Path(repo), "repack", "-a", "-d", "-q")
    alternates.unlink()


def _excluded(relative: Path) -> bool:
    """Whether a workspace path is never delivered: git's state, refactory's own, an environment."""
    parts = relative.parts
    if not parts:
        return False
    if parts[0] in (".git", OWN):
        return True
    return any(part in EXCLUDED_DIRS for part in parts)


def sync_back(source: Path, workspace: Path) -> list[str]:
    """Make ``workspace``'s files ``source``'s: what changed, what was added and removed.

    For a workspace that came back from elsewhere (an OpenShell sandbox's download):
    git's state, refactory's own directory and the environments stay as they are here,
    so `collect` diffs against the same base. The sandbox's run artifacts
    (``.factory/run.*``) are not part of the work. Returns the paths it changed.
    """
    from refactory_dsh.openshell_backend import RUN_ARTIFACTS

    source, workspace = Path(source), Path(workspace)
    # A folder that is not the workspace's copy -- the download's staging directory, an
    # empty one -- would read as every file deleted: refused before anything is touched.
    if source.resolve() == workspace.resolve() or not (source / ".git").exists():
        raise WorkspaceError(f"{source} is not a copy of the workspace {workspace} (it has no .git), so "
                             "nothing was synced from it")

    def files(root: Path) -> dict[Path, Path]:
        found: dict[Path, Path] = {}
        for folder, directories, names in os.walk(root):
            here = Path(folder).relative_to(root)
            # Pruned, not filtered: an environment can hold more files than the work.
            kept = []
            for name in directories:
                if _excluded(here / name):
                    continue
                if (Path(folder) / name).is_symlink():
                    names.append(name)
                    continue
                kept.append(name)
            directories[:] = kept
            for name in names:
                relative = here / name
                if _excluded(relative):
                    continue
                if relative.parts[:1] == (".factory",) and relative.name in RUN_ARTIFACTS:
                    continue
                found[relative] = Path(folder) / name
        return found

    theirs, ours = files(source), files(workspace)
    changed: list[str] = []
    for relative in sorted(set(ours) - set(theirs)):
        ours[relative].unlink()
        changed.append(str(relative))
    for relative, path in sorted(theirs.items()):
        target = workspace / relative
        if relative in ours and not path.is_symlink() and not target.is_symlink() and \
                target.read_bytes() == path.read_bytes() and \
                (target.stat().st_mode & 0o111) == (path.stat().st_mode & 0o111):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() or target.exists():
            target.unlink()
        shutil.copy2(path, target, follow_symlinks=False)
        changed.append(str(relative))
    return changed


# ── collect ───────────────────────────────────────────────────────────────────

def _git(repo: Path, *args: str) -> str:
    result = subprocess.run([git_exe.program(*args), "-C", str(repo), *args], capture_output=True, timeout=300,
                            env={**os.environ, "GIT_LITERAL_PATHSPECS": "0"})
    if result.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args[:3])} failed in {repo}: "
                             f"{result.stderr.decode(errors='replace').strip()}")
    return result.stdout.decode("utf-8", errors="surrogateescape")


#: What a diff of a workspace leaves out (`_excluded`), as git pathspecs.
_PATHSPECS = (".", f":(exclude,top){OWN}", ":(exclude,top).git",
              *(spec for name in EXCLUDED_DIRS
                for spec in (f":(exclude,glob)**/{name}", f":(exclude,glob)**/{name}/**")))


def file_state(path: Path) -> dict[str, str]:
    """What differs in the working tree at ``path`` from its HEAD: each changed or untracked
    file's content digest, or ``deleted``. Refactory's own directory, the environments and
    the caches are left out, as `collect` leaves them out."""
    listing = _git(path, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames")
    found: dict[str, str] = {}
    for entry in listing.split("\0"):
        if len(entry) < 4:
            continue
        name = entry[3:]
        if _excluded(Path(name)):
            continue
        target = Path(path) / name
        found[name] = (_content_digest(target) if target.is_file() or target.is_symlink() else "deleted")
    return found


def _content_digest(target: Path) -> str:
    if target.is_symlink():
        return "symlink:" + os.readlink(target)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def derive_emission(path: Path, base: str, *, conflicts: tuple[str, ...] = (), deletes: bool = True,
                    skip: dict[str, str] | None = None,
                    generate_owned: dict[str, str] | None = None,
                    prepared_edits: list[str] | None = None) -> tuple[str, list[str], list[str]]:
    """The workspace's change from ``base`` as ``===FILE:`` and ``===DELETE:`` blocks.

    ``git diff --raw --no-renames <base>`` gives what tracked files did (committed or
    not), and ``git ls-files --others --exclude-standard`` the new files; refactory's own
    directory, ``.venv`` and ``node_modules`` are left out. A whole file is written for
    each change, so materialise applies it unchanged. Returns the emission, what cannot
    be carried (a binary file, a symlink, a mode change, a submodule, a line the
    emission would read as a block header, a deletion a run without a worktree cannot
    make) and what was carried only approximately (line endings or blank lines at the
    ends of a file, which a block normalises). A file in ``skip`` whose content is still
    the digest recorded there is left out while the agent leaves it as it was made. A file
    in ``generate_owned`` is left out always, and appended to ``prepared_edits`` when the
    caller passes one and the agent's content differs from the digest the command left: the
    run rebuilds it, so carrying it would credit the agent with the generator's work.
    Setup's output is not in that set: a lockfile setup refreshed is the agent's to change.
    """
    skip = skip or {}
    # Stat information the agent's tools left stale must not read as a change.
    subprocess.run(["git", "-C", str(path), "update-index", "-q", "--refresh"], capture_output=True, timeout=300)
    raw = _git(path, "diff", "--raw", "-z", "--no-renames", "--no-abbrev", base, "--", *_PATHSPECS)
    entries: dict[str, tuple[str, str, str]] = {}
    fields = raw.split("\0")
    index = 0
    while index < len(fields) - 1:
        meta = fields[index]
        if not meta.startswith(":"):
            index += 1
            continue
        old_mode, new_mode, _old, _new, status = meta[1:].split(" ")[:5]
        entries[fields[index + 1]] = (status[:1], old_mode, new_mode)
        index += 2
    untracked = [name for name in _git(path, "ls-files", "--others", "--exclude-standard", "-z", "--",
                                        *_PATHSPECS).split("\0") if name]
    # In ``base`` but not in the clone's index, and on disk: a file the agent added that a
    # later commit took (materialise's), so the index never held it. It is a change only
    # when its content or mode differs from the base's.
    readded = [name for name in untracked if entries.get(name, ("",))[0] == "D"]
    unchanged = _same_as(path, base, readded)
    for name in untracked:
        if name in unchanged:
            entries.pop(name, None)
        elif entries.get(name, ("",))[0] == "D":
            entries[name] = ("M", entries[name][1], "")
        else:
            entries.setdefault(name, ("A", "000000", ""))
    for name in conflicts:
        if name not in entries:
            mode = "100755" if (path / name).is_file() and (path / name).stat().st_mode & 0o111 else "100644"
            entries[name] = ("M", mode, mode)

    blocks: list[str] = []
    refused: list[str] = []
    approximate: list[str] = []
    edits_out = prepared_edits if prepared_edits is not None else []
    total = 0
    for name in sorted(entries):
        status, old_mode, new_mode = entries[name]
        relative = Path(name)
        if _excluded(relative):
            continue
        target = path / relative
        present = target.exists() or target.is_symlink()
        if name in (generate_owned or {}):
            current = _content_digest(target) if present else "deleted"
            if (generate_owned or {})[name] != current:
                edits_out.append(name)
            continue
        if name in skip and skip[name] == (_content_digest(target) if present else "deleted"):
            continue
        # The same refusal an emitted block's path gets (`emitted_paths`, dm-278): a control
        # character, DEL or a bidirectional control, named.
        if refusal := unprintable_refusal(name):
            refused.append(refusal)
            continue
        if not re.fullmatch(EMISSION_PATH, name) or "\\" in name:
            refused.append(f"{name!r} has a whitespace, '=', quote, backtick or backslash in its path, "
                           "which an emission header cannot carry: rename it")
            continue
        if status == "D" or not present:
            if not deletes:
                refused.append(f"{name} is deleted, and a run without a worktree can only write files")
            else:
                blocks.append(f"===DELETE: {name}===\n")
            continue
        if target.is_symlink() or new_mode == "120000":
            refused.append(f"{name} is a symlink")
            continue
        if new_mode == "160000" or old_mode == "160000" or target.is_dir():
            refused.append(f"{name} is a submodule or a directory, not a file")
            continue
        size = target.stat().st_size
        if size > MAX_FILE_BYTES:
            refused.append(f"{name} is {size / 2**20:.0f} MB, over the {MAX_FILE_BYTES // 2**20} MB a collected "
                           "file may be")
            continue
        total += size
        executable = bool(target.stat().st_mode & 0o111)
        was = {"100755": True, "100644": False}.get(old_mode)
        if was is not None and was != executable:
            refused.append(f"{name} changes its file mode ({old_mode} to {'100755' if executable else '100644'})")
            continue
        if was is None and executable:
            refused.append(f"{name} is executable")
            continue
        data = target.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = None
        if text is None or "\0" in text:
            refused.append(f"{name} is a binary file")
            continue
        header = _HEADER.search(text)
        if header:
            line = text.count("\n", 0, header.start()) + 1
            refused.append(f"{name} has a line starting with {header.group(0)} (line {line}), "
                           "which the emission would read as a block of its own")
            continue
        if "\r" in text or text != text.strip("\n") + "\n":
            approximate.append(name)
        blocks.append(f"===FILE: {name}===\n{text.strip(chr(10))}\n")
    if total > MAX_TOTAL_BYTES:
        refused.append(f"the change's files add up to {total / 2**20:.0f} MB, over the "
                       f"{MAX_TOTAL_BYTES // 2**20} MB one emission may carry")
    return "".join(blocks), refused, approximate


def _same_as(path: Path, base: str, names: list[str]) -> set[str]:
    """Which of ``names`` hold, on disk, exactly the content and mode they have in ``base``."""
    if not names:
        return set()
    listing = _git(path, "ls-tree", "-z", base, "--", *names)
    same: set[str] = set()
    for entry in listing.split("\0"):
        if not entry or "\t" not in entry:
            continue
        meta, name = entry.split("\t", 1)
        mode, kind, blob = meta.split(" ")[:3]
        target = path / name
        if kind != "blob" or target.is_symlink() or not target.is_file():
            continue
        data = target.read_bytes()
        digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        executable = bool(target.stat().st_mode & 0o111)
        if digest == blob and (mode == "100755") == executable:
            same.add(name)
    return same


def _read_lines(path: Path, key: str) -> list[str]:
    """Each JSON line's ``key`` of a runner's record beside a workspace, which is then
    removed: a record belongs to the one dispatch that made it."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    path.unlink(missing_ok=True)
    out = []
    for line in lines:
        try:
            out.append(str(json.loads(line).get(key) or "unknown"))
        except (ValueError, AttributeError):
            out.append(line.strip() or "unknown")
    return out


def release_cgroup(path: Path | str, cgroup: str) -> None:
    """End every process still sealed in the workspace at ``path`` (as it was prepared;
    `seal_reaper.reap`), then remove its step's ``cgroup`` (`seal_cgroup.remove`): at the
    end of its dispatch, at the next prepare of its node, and at the run's end. One that
    cannot be removed is warned about, never raised: the step's outcome stands."""
    if not cgroup:
        return
    from refactory_dsh.seal_reaper import reap

    sealed = str(path).removesuffix(".collected")
    if sealed:
        reap(sealed)
    _remove_cgroup(f"the sealed workspace {sealed}", cgroup)


def _remove_cgroup(whose: str, cgroup: str) -> None:
    from refactory_dsh import seal_cgroup

    left = seal_cgroup.remove(cgroup)
    if left:
        _warn(f"{whose}: its step's cgroup was left: {left}")


def _release_recorded(root: Path) -> None:
    """Release the cgroup the last dispatch in node directory ``root`` recorded, if any."""
    record = _json(root / "dispatch.json")
    if not record.get("cgroup"):
        return
    if not _recorded_cgroup_is_its_own(root, record):
        return
    release_cgroup(str(record["path"]), str(record["cgroup"]))


def _recorded_cgroup_is_its_own(root: Path, record: dict[str, Any]) -> bool:
    """Whether a dispatch record's ``cgroup`` is the one `seal_cgroup.make` gives its own
    workspace, a sealed scratch folder of ``root``, in this process's delegated cgroup
    (`seal_cgroup.delegated_base`), its path resolved: a record anything else wrote (a
    step with tools in the run directory) never names another step's cgroup or workspace,
    another unit's cgroup, or one reached through ``..`` or a link, for ending and removal."""
    from refactory_dsh import seal_cgroup

    path, cgroup = Path(str(record.get("path") or "")), Path(str(record["cgroup"]))
    name = path.name.removesuffix(".collected")
    try:
        base = seal_cgroup.delegated_base().resolve()
    except seal_cgroup.Unavailable:
        base = None
    if (base is None or path.parent != Path(root).resolve() or not name.startswith("scratch-")
            or cgroup.name != seal_cgroup.step_name(path.parent / name)
            or cgroup.resolve().parent != base):
        _warn(f"{root}: its dispatch record names a cgroup that is not its own sealed step's "
              f"({cgroup}), so it was left")
        return False
    return True


def _record_seal_notes(workspace: Workspace, notes: Path) -> None:
    """Put what the runner noted of how the step's commands ran (`seal_reaper.record_note`:
    one ran without the whole-step cap) in the step's dispatch record."""
    found = _read_lines(notes, "note")
    if not found:
        return
    workspace.whole_step_cap = (False, found[0])
    _write_json(workspace.root / "dispatch.json", workspace.describe())


def _raise_seal_incidents(node: str, incidents: Path) -> None:
    """Raise `incidents.SealFailed` when a command of the sealed step could not start in
    its seal (`seal_reaper.record_incident`): the step then ran without what it asked
    for, so its outcome is the harness's failure, on both runtimes (`node_retry.deliver`
    collects for each)."""
    reasons = _read_lines(incidents, "reason")
    if reasons:
        from refactory_dsh.incidents import HARNESS_INCIDENT_TEXT, SealFailed

        raise SealFailed(f"{HARNESS_INCIDENT_TEXT}agent node {node!r}: {len(reasons)} sealed "
                         f"command(s) could not start in the seal: {reasons[0]}")


def collect(workspace: Workspace, workdir: Path, writes: list[str], *,
            final_response: str | None = None,
            write_renames: dict[str, str] | None = None) -> dict[str, Any]:
    """Make ``workspace``'s work the node's declared outputs, before delivery checks them.

    ``diff``: the answer file (the first write) is written from the clone's diff
    (`derive_emission`). A change it cannot carry leaves a refusal beside it that
    materialise sends back to the node with the reasons (`refusal_for`); the next
    dispatch finds its workspace as it left it, so it can fix what was named. Any other
    write the node declares is its final response, unless the agent wrote it.
    ``files``: each declared write found in the workspace is copied to the run directory;
    one that is, or lies under, a link is refused, so nothing outside the workspace is
    copied out of it. A sealed Claude Code step (`sealed_backend`) answers in its reply,
    which is its first write (captured as a DSH step's is), so that one is never taken
    from its workspace; each later write is a file it may leave there (`optional_writes`),
    and one it did not leave is absent from the run directory too, never an earlier
    visit's copy. A sealed workspace is collected after every process its commands
    left is ended and it is moved off the one path its sandbox may write, so nothing
    sealed changes it while it is read.

    ``write_renames`` maps the name the step's code or agent produces (the built name)
    to the declared name it is collected under.  When a takeover renames a step's
    output (output.xlsx -> implement_own_output.xlsx), the agent still writes the
    built name; collection looks for it there and copies it under the declared name.
    """
    from refactory_dsh.agent_delivery import _path

    session = session_path(workspace.path)
    if workspace.runner:
        from refactory_dsh.seal_reaper import incidents_path, notes_path, reap

        incidents = Path(incidents_path(str(workspace.path)))
        notes = Path(notes_path(str(workspace.path)))
        reap(str(workspace.path))
        moved = workspace.path.with_name(workspace.path.name + ".collected")
        os.rename(workspace.path, moved)
        workspace.path = moved
        # Its PID namespace is killed and reaped: its cgroup can go.
        _remove_cgroup(f"agent node {workspace.node!r}", workspace.cgroup)
        _record_seal_notes(workspace, notes)
        _raise_seal_incidents(workspace.node, incidents)
        size = _tree_bytes(workspace.path)
        if size > SEALED_WORKSPACE_MAX_BYTES:
            raise WorkspaceError(f"agent node {workspace.node!r} left {size >> 20} MiB in its sealed "
                                 f"workspace, over the {SEALED_WORKSPACE_MAX_BYTES >> 30} GiB a "
                                 "sealed step may leave; nothing of it was collected")

    workdir = Path(workdir).resolve()
    summary: dict[str, Any] = {"collect": workspace.collect, "path": str(workspace.path)}
    if workspace.collect == "diff":
        if not writes:
            raise WorkspaceError(f"agent node {workspace.node!r} collects its workspace's diff and declares "
                                 "no output to write it into")
        prepared_edits: list[str] = []
        emission, refused, approximate = derive_emission(
            workspace.path, workspace.base, conflicts=workspace.conflicts, deletes=workspace.deletes,
            skip=workspace.skip, generate_owned=workspace.generate_owned,
            prepared_edits=prepared_edits)
        answer = _path(workdir, writes[0])
        answer.parent.mkdir(parents=True, exist_ok=True)
        answer.write_text(emission)
        record = workdir / REFUSAL
        reason = ""
        if refused:
            reason = ("the workspace's change cannot be carried as text files, so nothing of it was applied: "
                      + "; ".join(refused) + ". The runtime commits text files only, without file modes; "
                      "remove these from your workspace or make them plain text, then stop")
            summary["refused"] = refused
        elif not emission:
            reason = (f"your workspace at {workspace.path} has no change from the last attempt, so there was "
                      "nothing to apply: make the change there, then stop")
            summary["refused"] = ["no change"]
        if reason:
            _write_json(record, {"file": writes[0], "digest": _digest(emission), "reason": reason})
        else:
            record.unlink(missing_ok=True)
        if prepared_edits:
            _warn(f"agent node {workspace.node!r}: these files are rebuilt by the run's generate "
                  f"command, so they were left out of the emission: {', '.join(prepared_edits)}")
            summary["prepared_edits"] = prepared_edits
        if approximate:
            _warn(f"agent node {workspace.node!r}: these files' line endings or end-of-file newlines are "
                  f"normalised in the emission, as every ===FILE: block's are: {', '.join(approximate)}")
            # The next dispatch tells the agent (`prepare`, the execution contract).
            summary["normalised"] = approximate
        for name in writes[1:]:
            extra = _path(workdir, name)
            if not extra.exists():
                extra.parent.mkdir(parents=True, exist_ok=True)
                extra.write_text(final_response or "")
        summary["files"] = len(re.findall(r"^===(?:FILE|DELETE): ", emission, re.MULTILINE))
    else:
        copied = []
        left = optional_writes(workspace.describe(), writes)
        replies = workspace.runner and workspace.backend == "claude_code"
        _keep_own_session(workspace, workdir, writes, session)
        # Reverse map: declared name -> built name the agent actually wrote.
        _built_as: dict[str, str] = {}
        if write_renames:
            for built, declared in write_renames.items():
                if declared is not None:
                    _built_as[declared] = built
        root = os.open(workspace.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            for name in (writes[1:] if replies else writes):
                if replies and is_session_log(name):
                    # The adapter's record of the session, from beside the workspace: what
                    # the session left inside it under this name is never taken.
                    _collect_session(session, _path(workdir, name))
                    continue
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise WorkspaceError(f"output {name!r} must be relative")
                try:
                    source = _open_beneath(root, relative.parts)
                except _Linked:
                    raise WorkspaceError(f"agent node {workspace.node!r} left {name} in its workspace as a "
                                         "symlink, or under one; an output is a file or a directory of "
                                         "files") from None
                if source is None and name in _built_as:
                    built = _built_as[name]
                    try:
                        source = _open_beneath(root, Path(built).parts)
                    except _Linked:
                        raise WorkspaceError(
                            f"agent node {workspace.node!r} left {built} (collected as "
                            f"{name}) as a symlink") from None
                if source is None:
                    if name in left:
                        stale = _path(workdir, name)
                        if stale.is_dir() and not stale.is_symlink():
                            shutil.rmtree(stale)
                        else:
                            stale.unlink(missing_ok=True)
                    continue
                destination = _path(workdir, name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if stat.S_ISDIR(os.fstat(source).st_mode):
                        if destination.exists():
                            shutil.rmtree(destination)
                        _copy_dir_beneath(source, destination)
                    elif stat.S_ISREG(os.fstat(source).st_mode):
                        _copy_file(source, destination)
                    else:
                        raise WorkspaceError(f"agent node {workspace.node!r} left {name} in its workspace "
                                             "as neither a file nor a directory")
                finally:
                    os.close(source)
                copied.append(name)
            if workspace.runner and workspace.hand_on is not None:
                _collect_undeclared(workspace, workdir, root, [*writes, *_built_as.values()])
        finally:
            os.close(root)
        summary["copied"] = copied
    _write_json(workspace.root / "collected.json", summary)
    return summary


def _collect_session(source: Path, destination: Path) -> None:
    """Copy the adapter's session facts to ``destination`` (a regular file, never through a
    link), or leave ``destination`` absent when the adapter wrote none. The source goes with
    the dispatch (`dispatched`)."""
    destination.unlink(missing_ok=True)
    try:
        fd = os.open(source, os.O_RDONLY | _NOFOLLOW)
    except FileNotFoundError:
        return
    try:
        if stat.S_ISREG(os.fstat(fd).st_mode):
            destination.parent.mkdir(parents=True, exist_ok=True)
            _copy_file(fd, destination)
    finally:
        os.close(fd)


def salvage_session(workspace: Workspace, workdir: Path, writes: list[str]) -> None:
    """Collect only the session facts from a failed sealed Claude Code dispatch.

    Called before the workspace context manager cleans up the adapter's file
    beside it.  Regular collection (`collect`) happens only on success; this
    ensures a capped or crashed step's facts survive into the pass directory."""
    if not workspace.runner or workspace.backend != "claude_code":
        return
    from refactory_dsh.agent_delivery import _path

    source = session_path(workspace.path)
    for name in writes[1:]:
        if is_session_log(name):
            _collect_session(source, _path(workdir, name))
    _keep_own_session(workspace, workdir, writes)


def optional_writes(workspace: Mapping[str, Any] | None, writes: list[str]) -> tuple[str, ...]:
    """The declared writes of a dispatch in ``workspace`` (`Workspace.describe`) that it may
    leave out: a sealed Claude Code step's after its first (its reply), files it leaves in
    its workspace when it makes them (`collect`); none for any other step."""
    if (workspace or {}).get("sealed") and (workspace or {}).get("backend") == "claude_code":
        return tuple(writes[1:])
    return ()


#: The most a sealed step may leave in its workspace (copied inputs included); beyond it
#: nothing is collected.
SEALED_WORKSPACE_MAX_BYTES = 4 << 30
#: The most one file a step left without declaring it may hold to be handed on, the
#: most all such files of one visit may hold together, and the most files one visit may
#: leave: over that none of them is handed on (`_collect_undeclared`).
HANDED_FILE_MAX_BYTES = 16 << 20
HANDED_VISIT_MAX_BYTES = 64 << 20
HANDED_MAX_FILES = 50
#: Beside a pass's files: what each step an operator added left without declaring it on
#: its last delivered visit (``<step>/files/...`` and ``<step>/record.json``), and where a
#: visit's is kept until its reply is delivered (`deliver_handed`).
HANDED = Path(".refactory") / "handed"
HANDED_STAGED = Path(".refactory") / "handed-new"
#: Why a file was not handed on.
NAME_TAKEN = "name taken"
RECEIVED_CHANGED = "received file changed"
TOO_LARGE = "too large"
UNREADABLE = "could not be read"
NO_WORKSPACE = "the receiving step has no workspace"
NO_RECEIVER = "no step receives its reply"
#: Folders that hold caches, never a step's work.
CACHE_FOLDERS = frozenset({"__pycache__", "node_modules"})
#: What a step that is handed such files is told, once per step that wrote them.
HANDED_LINE = "The step `{step}` also wrote {files}; {they} in your workspace."


def _shown(name: str) -> bool:
    """Whether a file name can be said in a prompt and a record as it is: text that
    encodes, every character printable, and no backtick (a name is quoted in them)."""
    try:
        name.encode("utf-8")
    except UnicodeError:
        return False
    return bool(name) and name.isprintable() and "`" not in name


def _clash(one: str, other: str) -> bool:
    """Whether two paths cannot both be in one folder as they are: the same, or one
    under the other."""
    return one == other or one.startswith(f"{other}/") or other.startswith(f"{one}/")


def _taken(name: str, has: Iterable[str]) -> bool:
    return any(_clash(name, str(PurePosixPath(held))) for held in has if held)


def hand_on(graph: Any, node_id: str, knob_values: Mapping[str, Any] | None = None
            ) -> dict[str, Any] | None:
    """For a step with a sealed workspace that an operator added (`graph.Node.added`):
    the steps that receive its reply (its first write, the facts it produces) -- those
    with a sealed workspace, each with the names it has or declares (``receivers``: what
    it reads and writes, under the names it is given them and the names it gives them,
    `Node.renames`), and the others (``without``). None for any other step: nothing of
    it is handed on."""
    from refactory_dsh.nn.validate import consumed

    node = graph.nodes[node_id]
    if node.kind != "agent" or not node.added or not is_sealed(node):
        return None
    reply = {("file", name) for name in node.writes[:1]} | {("fact", f) for f in node.produces}
    receivers: dict[str, list[str]] = {}
    without: list[str] = []
    for other in sorted(graph.nodes.values(), key=lambda n: n.id):
        if other.id == node_id or not consumed(other, knob_values or {}) & reply:
            continue
        if other.kind == "agent" and is_sealed(other):
            renamed = [name for kind in ("reads", "files")
                       for pair in ((other.renames or {}).get(kind) or {}).items()
                       for name in pair if isinstance(name, str) and name]
            receivers[other.id] = sorted({*other.reads, *other.required_reads, *other.writes,
                                          *renamed})
        else:
            without.append(other.id)
    return {"receivers": receivers, "without": without}


def _collect_undeclared(workspace: Workspace, workdir: Path, root: int,
                        declared: Sequence[str]) -> None:
    """Keep, for the steps that receive ``workspace``'s step's reply (`hand_on`), each
    regular file it left that it neither received (`Workspace.laid`) nor declared: under
    `HANDED_STAGED` until the visit's reply is delivered (`deliver_handed`), with a
    record of what is handed to whom and what is not and why. Never a hidden file or one
    in a hidden or cache folder, never a link; never a name that is, or lies under or
    above, a file of the pass or a name the receiver has or declares; never a file it
    received and changed; never one over the size limits; none at all when it left more
    than `HANDED_MAX_FILES`. A name that cannot be shown (`_shown`) is left out and
    counted. Nothing is written when it left no such file. It never fails the step:
    what cannot be read is recorded as that."""
    stage = workdir / HANDED_STAGED / _slug(workspace.node)
    shutil.rmtree(stage, ignore_errors=True)
    receivers = {str(name): [str(h) for h in has]
                 for name, has in ((workspace.hand_on or {}).get("receivers") or {}).items()}
    try:
        record = _undeclared(workspace, workdir, root, declared, stage, receivers)
    except Exception as error:  # noqa: BLE001 - handing on never fails a step
        shutil.rmtree(stage, ignore_errors=True)
        record = {"files": [], "not_handed": [], "error": type(error).__name__}
    if any(record.get(key) for key in ("files", "not_handed", "unshown", "too_many", "error")):
        try:
            stage.mkdir(parents=True, exist_ok=True)
            _write_json(stage / "record.json", {
                "step": workspace.node, **record, "has": receivers})
        except Exception:  # noqa: BLE001
            shutil.rmtree(stage, ignore_errors=True)


def _undeclared(workspace: Workspace, workdir: Path, root: int, declared: Sequence[str],
                stage: Path, receivers: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """`_collect_undeclared`'s record of one visit, the handed files copied under ``stage``."""
    spec = workspace.hand_on or {}
    names = [str(PurePosixPath(name)) for name in declared if name]
    files: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []
    total = count = unshown = 0

    def in_pass(name: str) -> bool:
        # A file of the pass under this name, or one this name would lie under or above.
        parts = PurePosixPath(name).parts
        return os.path.lexists(workdir / name) or any(
            os.path.lexists(workdir.joinpath(*parts[:n])) and not workdir.joinpath(*parts[:n]).is_dir()
            for n in range(1, len(parts)))

    def unread(error: OSError) -> None:
        # A folder that cannot be listed: recorded, as a file that cannot be opened is.
        nonlocal unshown
        try:
            name = Path(os.fsdecode(error.filename)).relative_to(workspace.path).as_posix()
        except (TypeError, ValueError):
            return
        if all(_shown(part) for part in PurePosixPath(name).parts):
            left.append({"name": name, "why": UNREADABLE})
        else:
            unshown += 1

    for folder, dirs, entries in os.walk(workspace.path, followlinks=False, onerror=unread):
        kept = [d for d in sorted(dirs) if not d.startswith(".") and d not in CACHE_FOLDERS]
        unshown += sum(1 for d in kept if not _shown(d))
        dirs[:] = [d for d in kept if _shown(d)]
        relative = PurePosixPath(Path(folder).relative_to(workspace.path).as_posix())
        for entry in sorted(entries):
            if entry.startswith("."):
                continue
            if not _shown(entry):
                unshown += 1
                count += 1
                if count > HANDED_MAX_FILES:
                    break
                continue
            name = str(relative / entry)
            if name in names or any(name.startswith(f"{d}/") for d in names):
                continue
            fd = None
            try:
                fd = _open_beneath(root, PurePosixPath(name).parts)
                if fd is None:
                    continue
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode):
                    continue
                if name in workspace.laid:
                    digest = hashlib.sha256()
                    while chunk := os.read(fd, 1 << 20):
                        digest.update(chunk)
                    if digest.hexdigest() != workspace.laid[name]:
                        left.append({"name": name, "why": RECEIVED_CHANGED})
                    continue
                count += 1
                if count > HANDED_MAX_FILES:
                    break
                to = [step for step, has in receivers.items() if not _taken(name, has)]
                if info.st_size > HANDED_FILE_MAX_BYTES or total + info.st_size > HANDED_VISIT_MAX_BYTES:
                    left.append({"name": name, "why": TOO_LARGE, "bytes": info.st_size})
                elif in_pass(name):
                    left.append({"name": name, "why": NAME_TAKEN})
                elif not receivers:
                    left.append({"name": name,
                                 "why": NO_WORKSPACE if spec.get("without") else NO_RECEIVER})
                elif not to:
                    left.append({"name": name, "why": NAME_TAKEN})
                else:
                    destination = stage / "files" / name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    _copy_file(fd, destination)  # (an OSError: recorded below)
                    total += info.st_size
                    files.append({"name": name, "bytes": info.st_size, "to": to})
                    left += [{"name": name, "why": NAME_TAKEN, "to": step}
                             for step in receivers if step not in to]
            except _Linked:
                continue
            except OSError:  # it cannot be opened, read or kept
                left.append({"name": name, "why": UNREADABLE})
            finally:
                if fd is not None:
                    os.close(fd)
        if count > HANDED_MAX_FILES:
            # Too many to hand on: none is, and the walk stops here, so only that there
            # were more than the limit is known.
            shutil.rmtree(stage, ignore_errors=True)
            return {"files": [], "not_handed": [], "too_many": HANDED_MAX_FILES}
    record: dict[str, Any] = {"files": files, "not_handed": left}
    if unshown:
        record["unshown"] = unshown
    return record


def deliver_handed(workdir: Path, node: str) -> dict[str, Any] | None:
    """``node``'s reply is delivered: what this visit left without declaring it
    (`_collect_undeclared`) takes the place of what its earlier visit left, or that goes
    when this visit left none. Returns what the visit left, as `handed_report` without
    where each file is laid (that is known when the step handed it runs: `handed_for`);
    None when it left nothing. A visit that failed, timed out or is retried never comes
    here, and nothing here fails the step."""
    workdir = Path(workdir)
    try:
        stage, kept = (workdir / base / _slug(node) for base in (HANDED_STAGED, HANDED))
        if not stage.is_dir() and not kept.is_dir():
            return None
        shutil.rmtree(kept, ignore_errors=True)
        if not stage.is_dir():
            return None
        kept.parent.mkdir(parents=True, exist_ok=True)
        os.rename(stage, kept)
        record = _json(kept / "record.json")
        if not record.get("step"):
            return None
        return _left(record)
    except Exception:  # noqa: BLE001
        return None


def clear_handed(pass_dir: Path) -> None:
    """A fresh attempt at an item begins in ``pass_dir``: what the steps of an earlier
    attempt left is not this attempt's (`items.prepare_pass_dir`). Every step of the pass
    runs again in it, so nothing a later step is owed is lost."""
    for base in (HANDED, HANDED_STAGED):
        shutil.rmtree(Path(pass_dir) / base, ignore_errors=True)


def _handed_records(workdir: Path) -> list[dict[str, Any]]:
    folder = Path(workdir) / HANDED
    try:
        if not folder.is_dir():
            return []
        records = [_json(path) for path in sorted(folder.glob("*/record.json"))]
    except Exception:  # noqa: BLE001
        return []
    return [record for record in records if isinstance(record, dict) and record.get("step")]


def handed_for(workdir: Path, node: str) -> dict[str, list[tuple[str, str, str]]]:
    """What ``node`` is handed of the files other steps left without declaring them:
    ``laid`` as ``(step, file, path in its workspace)`` and ``not`` as ``(step, file,
    why)``. The one computed result: a sealed step's workspace is laid from it
    (`_seal`), its prompt says it (`with_handed`) and every record reports it
    (`handed_report`). A file is laid under its own name; files of two steps whose
    names are the same, or one under the other, are laid as ``<step>/<file>`` each, so
    neither replaces the other. A path that is, or lies under or above, another laid
    path or a name ``node`` has or declares is not laid (`NAME_TAKEN`)."""
    out: dict[str, list[tuple[str, str, str]]] = {"laid": [], "not": []}
    has: list[str] = []
    mine: list[tuple[str, str]] = []
    for record in _handed_records(workdir):
        has = has or [str(h) for h in (record.get("has") or {}).get(node) or ()]
        mine += [(str(record["step"]), str(entry["name"])) for entry in record.get("files") or ()
                 if node in (entry.get("to") or ())]
    mine.sort()
    target = {key: key[1] for key in mine}

    def clashing() -> set[tuple[str, str]]:
        keys = list(target)
        return {key for key in keys for other in keys
                if other != key and _clash(target[key], target[other])}

    # Files of several steps in each other's way go under each step's own name; one that
    # is then in the way of such a path does too; what still is, is not laid.
    for _again in range(2):
        for key in sorted(clashing()):
            if target[key] == key[1]:
                target[key] = f"{key[0]}/{key[1]}"
    for key in sorted(clashing()):
        del target[key]
    for key in mine:
        if key not in target or _taken(target[key], has):
            out["not"].append((*key, NAME_TAKEN))
        else:
            out["laid"].append((*key, target[key]))
    return out


def with_handed(prompt: str, workdir: Path, node: str) -> str:
    """``prompt`` with one sentence per step whose undeclared files ``node`` is handed
    (`handed_for`, `HANDED_LINE`), naming the files as they are in its workspace; the
    prompt as it is when it is handed none."""
    try:
        laid = handed_for(workdir, node)["laid"]
    except Exception:  # noqa: BLE001 - handing on never fails a step
        return prompt
    by_step: dict[str, list[str]] = {}
    for step, _name, target in laid:
        by_step.setdefault(step, []).append(target)
    lines = [HANDED_LINE.format(step=step, files=", ".join(f"`{name}`" for name in names),
                                they="it is" if len(names) == 1 else "they are")
             for step, names in sorted(by_step.items())]
    return f"{prompt.rstrip()}\n\n" + "\n".join(lines) if lines else prompt


def _left(record: Mapping[str, Any]) -> dict[str, Any]:
    """What one visit's record says it left, before any file is laid: the files it
    ``wrote``, those ``not_handed`` with why, and, when it left some, how many had a name
    that cannot be shown (``unshown``), that there were too many (``too_many``: the
    limit) or that they could not be read (``error``)."""
    names = [entry["name"] for key in ("files", "not_handed") for entry in record.get(key) or ()]
    out: dict[str, Any] = {"step": str(record["step"]), "wrote": sorted(set(names)),
                           "not_handed": [dict(entry) for entry in record.get("not_handed") or ()]}
    for key in ("unshown", "too_many", "error"):
        if record.get(key):
            out[key] = record[key]
    return out


def handed_report(workdir: Path, node: str | None = None) -> Any:
    """What the steps an operator added left without declaring it on their last delivered
    visit in ``workdir``, as plain facts, one entry per step (``node``'s alone, or None,
    when one is named): the files it ``wrote``, each one ``handed`` to which step and
    where in that step's workspace (`handed_for`), and each ``not_handed`` with why (and
    to which step, when only that step is not handed it); see `_left` for the rest."""
    reports = []
    plans: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
    for record in _handed_records(workdir):
        report = {**_left(record), "handed": []}
        step = report["step"]
        for entry in record.get("files") or ():
            for receiver in entry.get("to") or ():
                got = plans.setdefault(receiver, handed_for(workdir, receiver))
                where = [t for s, n, t in got["laid"] if (s, n) == (step, entry["name"])]
                if where:
                    report["handed"].append({"name": entry["name"], "to": receiver, "as": where[0]})
                else:
                    report["not_handed"].append({"name": entry["name"], "why": NAME_TAKEN,
                                                 "to": receiver})
        reports.append(report)
    if node is None:
        return reports
    return next((report for report in reports if report["step"] == node), None)


def handed_lines(report: Mapping[str, Any]) -> list[str]:
    """One step's `handed_report` in words, for a try's result: facts only."""
    lines = [f"{report['step']} wrote without declaring: "
             + (", ".join(f"`{name}`" for name in report["wrote"]) or "no file that is listed")]
    for entry in report.get("handed") or ():
        lines.append(f"  `{entry['name']}` was handed to {entry['to']}"
                     + (f" as `{entry['as']}`" if entry["as"] != entry["name"] else ""))
    for entry in report["not_handed"]:
        lines.append(f"  `{entry['name']}` was not handed "
                     + (f"to {entry['to']}" if entry.get("to") else "on") + f": {entry['why']}")
    if report.get("unshown"):
        lines.append(f"  {report['unshown']} file(s) or folder(s) with a name that cannot be shown "
                     "were not handed on")
    if report.get("too_many"):
        lines.append(f"  it left more than {report['too_many']} files: none was handed on")
    if report.get("error"):
        lines.append(f"  its files could not be read ({report['error']}): none was handed on")
    return lines


def _tree_bytes(path: Path) -> int:
    """The bytes of every file under ``path``, links not followed."""
    total = 0
    for folder, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                found = os.lstat(os.path.join(folder, name))
            except OSError:
                continue
            if stat.S_ISREG(found.st_mode):
                total += max(found.st_size, found.st_blocks * 512)
    return total


class _Linked(Exception):
    """An output is a symlink, or lies under one."""


#: Opens a file of the workspace without following a link and without blocking on a FIFO.
_NOFOLLOW = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK


def _open_beneath(root: int, parts: tuple[str, ...]) -> int | None:
    """A descriptor for ``parts`` under the directory ``root``, opened one name at a time
    relative to its parent's descriptor, never following a link (`_Linked`); ``None``
    where it does not exist. Nothing a still-running process does to the paths after a
    name is opened changes what that descriptor reads."""
    parent = os.dup(root)
    try:
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            try:
                fd = os.open(part, _NOFOLLOW if last else _NOFOLLOW | os.O_DIRECTORY, dir_fd=parent)
            except FileNotFoundError:
                return None
            except OSError as exc:
                if exc.errno not in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
                    raise
                try:
                    found = os.stat(part, dir_fd=parent, follow_symlinks=False)
                except FileNotFoundError:
                    return None
                if stat.S_ISLNK(found.st_mode):
                    raise _Linked from None
                return None  # under a file, not a directory: no such output
            os.close(parent)
            parent = fd
        result, parent = parent, -1
        return result
    finally:
        if parent >= 0:
            os.close(parent)


def _copy_file(source: int, destination: Path) -> None:
    src_mode = os.fstat(source).st_mode
    with open(destination, "wb") as copy:
        while chunk := os.read(source, 1 << 20):
            copy.write(chunk)
    if stat.S_IMODE(src_mode) & 0o100:
        os.chmod(destination, destination.stat().st_mode | 0o100)


def _copy_dir_beneath(source: int, destination: Path, *,
                      refuse_links: bool = False) -> None:
    """Copy the directory open at ``source`` to ``destination``, each entry opened
    relative to its directory's descriptor without following a link.

    When ``refuse_links`` is False (the default), symlinks and other non-regular,
    non-directory entries are silently left out.  When True, a symlink raises
    `_Linked` so the caller can treat it as an error (the sealed code-step path
    uses this)."""
    destination.mkdir(parents=True, exist_ok=True)
    for name in sorted(os.listdir(source)):
        try:
            fd = os.open(name, _NOFOLLOW, dir_fd=source)
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                if refuse_links:
                    raise _Linked from None
                continue
            if exc.errno in (errno.ENOENT, errno.ENXIO):
                continue
            raise
        try:
            mode = os.fstat(fd).st_mode
            if stat.S_ISDIR(mode):
                _copy_dir_beneath(fd, destination / name, refuse_links=refuse_links)
            elif stat.S_ISREG(mode):
                _copy_file(fd, destination / name)
        finally:
            os.close(fd)


def refusal_for(workdir: Path, name: str, text: str) -> str | None:
    """The reason `collect` could not carry a workspace's change, when ``text`` is what it wrote.

    Materialise asks before applying an emission. Keyed by the emission's digest, so a
    refusal never outlives the emission it was about.
    """
    record = Path(workdir) / REFUSAL
    try:
        loaded = json.loads(record.read_text())
    except (OSError, ValueError):
        return None
    if isinstance(loaded, dict) and loaded.get("file") == name and loaded.get("digest") == _digest(text):
        return str(loaded.get("reason") or "the workspace's change could not be collected")
    return None


def _digest(text: str) -> str:
    """The emission's digest, over its text as a reader with universal newlines sees it."""
    return hashlib.sha256(text.replace("\r\n", "\n").replace("\r", "\n").encode()).hexdigest()


# ── clean-up ──────────────────────────────────────────────────────────────────


_log = logging.getLogger(__name__)


def _git_process_uses_path(pid: int, resolved: str) -> bool:
    """Return True if git process *pid* may be working inside *resolved*.

    Checks command-line arguments, cwd, and ``GIT_DIR``/``GIT_WORK_TREE`` env vars.
    If the process isn't git (or its cmdline is unreadable), returns False.
    Once identified as git, returns True on any read error — fail safe.
    """
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    args = cmdline.decode("utf-8", errors="replace").split("\0")
    if not args or "git" not in os.path.basename(args[0]):
        return False
    if resolved in " ".join(args):
        return True
    try:
        cwd = os.readlink(f"/proc/{pid}/cwd")
        if cwd.startswith(resolved):
            return True
    except OSError:
        return True
    try:
        env_bytes = Path(f"/proc/{pid}/environ").read_bytes()
        env_str = env_bytes.decode("utf-8", errors="replace")
        for var in env_str.split("\0"):
            if var.startswith(("GIT_DIR=", "GIT_WORK_TREE=")):
                val = var.split("=", 1)[1]
                if val.startswith(resolved):
                    return True
    except OSError:
        return True
    return False


def _any_git_holds_path_linux(resolved: str) -> bool:
    """Linux: scan ``/proc`` for a git process whose args, cwd, or env reference *resolved*."""
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        if _git_process_uses_path(int(entry), resolved):
            return True
    return False


def _any_git_holds_path_fallback(resolved: str) -> bool | None:
    """Non-Linux: use ``ps`` to find git processes, then check args.

    Returns None if detection itself fails (ps unavailable etc.), signalling
    the caller to keep the locks.
    """
    try:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,command="],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return None
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        cmd = parts[1]
        first_word = cmd.split()[0] if cmd.split() else ""
        if "git" not in os.path.basename(first_word):
            continue
        if resolved in cmd:
            return True
    return False


def _clear_stale_git_locks(workspace_path: Path) -> None:
    """Remove ``*.lock`` files in the workspace's ``.git/`` when no git process is alive for it."""
    git_dir = workspace_path / ".git"
    if not git_dir.is_dir():
        return
    locks = list(git_dir.glob("*.lock"))
    if not locks:
        return
    resolved = str(workspace_path.resolve())
    has_proc = Path("/proc").is_dir()
    if has_proc:
        if _any_git_holds_path_linux(resolved):
            return
    else:
        held = _any_git_holds_path_fallback(resolved)
        if held is None:
            _log.warning("cannot detect git processes; keeping %d lock(s) in %s", len(locks), git_dir)
            return
        if held:
            return
    for lock in locks:
        lock.unlink(missing_ok=True)


def sweep(workdir: Path) -> None:
    """Remove the run's workspaces, at the run's end however it ended -- but the workspace
    of a step the person's pause stopped, which is kept for it.

    Registered as a ``refactory.run_end`` cleanup, so the walker and the DSH evaluator
    run it, and called by a spine run's owner. A workspace another process holds is in
    use and is left; one that cannot be removed is named in the error raised once every
    other was tried.
    """
    base = Path(workdir) / ROOT
    if not base.is_dir():
        return
    # A step the person's pause stopped keeps its workspace: its work is there, and it
    # carries on from it when the run is resumed (`interruption`).
    from refactory_dsh import interruption

    stopped = {_slug(node) for node in interruption.marked(workdir)}
    left: list[str] = []
    for entry in sorted(base.iterdir()):
        if not entry.is_dir() or entry.name in stopped:
            continue
        try:
            lock = open(entry / "lock", "w")
        except OSError as exc:
            left.append(f"{entry}: {exc}")
            continue
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            _release_recorded(entry)
            failures = _remove_tree(entry)
            if failures:
                left.append(f"{entry}: {failures[0]}")
    try:
        base.rmdir()
    except OSError:
        pass
    if left:
        raise OSError("could not remove workspace(s): " + "; ".join(left))


def release_pass(pass_dir: Path) -> None:
    """Remove what the steps of a finished item's pass left in their workspaces: each
    folder under the pass's own ``.refactory/workspaces/<step>/`` (a sealed step's
    ``scratch-N.collected`` with its caches and tool folders). Each step's records there
    (``dispatch.json``, ``collected.json``) stay, as does everything outside: the pass's
    files, receipts, transcripts, session logs, earlier visits and handed files.

    For a pass nothing reads a workspace of again: `items.mark_pass_complete` calls it
    once the item's record and ``.done`` are written, for an outer-loop evaluation. Never
    through a link, and a step folder another process holds is left. Nothing here fails
    the item: what could not be removed is warned about.
    """
    pass_dir = Path(pass_dir)
    base = pass_dir / ROOT
    if any(part.is_symlink() for part in (pass_dir / ROOT.parts[0], base)) or not base.is_dir():
        return
    for entry in sorted(base.iterdir()):
        if entry.is_symlink() or not entry.is_dir():
            continue
        try:
            lock = open(entry / "lock", "a")
        except OSError as exc:
            _warn(f"{entry}: its workspace was left: {exc}")
            continue
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            _release_recorded(entry)
            for left in sorted(entry.iterdir()):
                if left.is_symlink() or not left.is_dir():
                    continue
                failures = _remove_tree(left)
                if failures:
                    _warn(f"{left}: its workspace was left: {failures[0]}")


# ── helpers ───────────────────────────────────────────────────────────────────

def _remove_tree(path: Path) -> list[str]:
    """Remove ``path`` as far as it can be removed; what could not be, as messages."""
    failures: list[str] = []

    def record(_function: Any, _name: str, error: Any) -> None:
        failures.append(str(error[1] if isinstance(error, tuple) else error))

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=record)
    else:  # pragma: no cover - Python 3.11 names the handler onerror
        shutil.rmtree(path, onerror=record)
    return failures


def _json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def _warn(message: str) -> None:
    print(f"refactory: workspace: {message}", file=sys.stderr)
