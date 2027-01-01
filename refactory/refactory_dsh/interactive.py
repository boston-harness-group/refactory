"""Run one mode with a person in the loop, on the runtime that ships.

Level 3. The outer loop *searches* a mode (level 2); this is a person **using** one.
The mode's graph is lowered with the run's intent ledger folded into every agent
node, the CEO drives it on DSH, and a `user` gate is put to the person at the
terminal by the runtime — not by the model, which cannot invent an answer it cannot
give.

    python -m refactory_dsh.interactive review_pack/review \
        --intent "draft a note about circle packing and let me approve it"

The answer is written into the run's ledger, so `console steer --run <workdir>`
shows its history. Each later interactive visit requires a fresh answer. Nothing here changes
the mode: the graph is the author's, plus what the person said.
"""

from __future__ import annotations

import contextlib
import functools
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

from refactory_dsh import lowering, registry, steering
from refactory_dsh.dsh_runtime import TASK
from refactory_dsh.paths import (REPO_ROOT, dsh_command, person_project, require_build, venv_bin,
                                 project_for_nodes)
from refactory_dsh.run_ownership import ownership
from refactory_dsh.owned_process import run_owned

#: Where an interactive run lives when no work directory is named.
DEFAULT_ROOT = Path(".factory/interactive")

#: Wall-clock ceiling is the person's, so there is none: the run waits for them.


def _parse_knob_overrides(overrides: list[str]) -> dict[str, str]:
    """Parse ``NAME=VALUE`` pairs from ``--knob`` into a dict."""
    parsed: dict[str, str] = {}
    for pair in overrides:
        name, separator, value = str(pair).partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name:
            raise ValueError(f"--knob takes NAME=VALUE, not {pair!r}")
        parsed[name] = value
    return parsed


def with_knobs(mode_or_state: type | dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """A state dict with ``NAME=VALUE`` knob overrides applied.

    When passed a **Mode class** (the code-authority path), ``build()`` and
    ``declare()`` define graph and specs; only values are set from overrides.

    When passed a **state dict** (the old path, used by create/edit/design until
    the deletion), knobs are applied through ``nn.edits.configure``.

    A frozen knob is settable — frozen means the search may not move it, not
    that the person running the mode may not say what it is.
    """
    if isinstance(mode_or_state, type):
        mode = mode_or_state()
        parsed = _parse_knob_overrides(overrides)
        if parsed:
            mode._apply_knob_values(parsed)
        return mode.state_dict()
    from refactory_dsh import nn
    state = dict(mode_or_state)
    for pair in overrides:
        name, separator, value = str(pair).partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name:
            raise ValueError(f"--knob takes NAME=VALUE, not {pair!r}")
        state = nn.edits.configure(state, name, value)
    return state


#: Mode identifiers whose runs write packages into a project.
_PACKAGE_AUTHORING_PREFIXES = ("default_pack/create", "default_pack/edit")


def _is_package_authoring(identifier: str) -> bool:
    return any(identifier.startswith(prefix) for prefix in _PACKAGE_AUTHORING_PREFIXES)


def _knob_value(knobs: list[str] | None, name: str) -> str:
    """The last value of ``name`` in a knob list, or ``""``."""
    value = ""
    for pair in knobs or []:
        key, sep, val = str(pair).partition("=")
        if sep and key.strip() == name:
            value = val.strip()
    return value


def calls_models(state: Any) -> bool:
    """Whether a mode's graph has an agent node anywhere, nested bodies included."""
    if isinstance(state, dict):
        return state.get("kind") == "agent" or any(calls_models(value) for value in state.values())
    if isinstance(state, list):
        return any(calls_models(value) for value in state)
    return False


def _start_refusal(run_mode: Any, model_context: dict[str, Any]) -> str:
    """Why ``run_mode`` -- a design variant -- refuses to start on the route
    ``model_context`` resolved (`DesignMode.start_refusal`); empty for any other mode, and
    for one that starts."""
    from refactory_dsh.design import DesignMode

    if not isinstance(run_mode, DesignMode):
        return ""
    from refactory_dsh.model import DshModelClient

    return run_mode.start_refusal(DshModelClient(**model_context))


def require_route(model_context: dict[str, Any], *, interactive: bool = False) -> dict[str, Any]:
    """``model_context`` with a complete DSH route, or ``ModelChoiceError`` (dm-258).

    A route a flag, the environment, the project file or the stored choice completed
    passes unchanged; an empty one gets the visible first-run choice or is refused.
    Another worker backend keeps its native settings.
    """
    if model_context.get("worker_backend", "dsh") != "dsh":
        return model_context
    from refactory_dsh.model import complete_route

    provider, model = complete_route(str(model_context.get("provider") or ""), str(model_context.get("model") or ""),
                                     interactive=interactive, home=model_context.get("dsh_home") or None)
    return {**model_context, "provider": provider, "model": model}


#: What an OpenShell run says about its model, once, at launch (dm-258).
OPENSHELL_MODEL_NOTE = (
    "refactory: an openshell run's model is the OpenShell gateway's verified claude-code "
    "provider, inside the sandbox; the stored model choice does not apply to it"
)


def ceo_route(model_context: dict[str, Any], *, interactive: bool = False, required: bool = True) -> tuple[str, str]:
    """The DSH route the CEO runs on, passed to it as ``--provider``/``--model``.

    A DSH run's own route. With an external worker backend (Codex, Claude Code) the
    workers keep their native settings, but the CEO is still a local DSH agent, so it
    runs on the one choice rather than on the graph profile's default.

    An OpenShell run is the exception, and out of the one choice's scope: its whole
    graph command runs in the sandbox, whose only inference path is the gateway's
    `claude-code` provider (verified at dispatch; credentials never enter the
    sandbox). No route is passed in, and none can fall back silently: the dispatch
    refuses a gateway without that provider, and the graph runner refuses a CEO
    launched with no route.
    """
    backend = model_context.get("worker_backend", "dsh")
    if backend == "openshell":
        return "", ""
    if backend == "dsh":
        return str(model_context.get("provider") or ""), str(model_context.get("model") or "")
    from refactory_dsh.dsh_profile import stored_model_choice
    from refactory_dsh.model import complete_route

    home = model_context.get("dsh_home") or None
    stored = stored_model_choice(home)
    if stored["provider"] or not required:
        return stored["provider"], stored["model"]
    return complete_route("", "", interactive=interactive, home=home)


def ceo_effort(model_context: dict[str, Any] | None) -> str:
    """The reasoning effort the CEO runs at, passed to it as ``--effort``: a DSH run's own
    effort (the route its coordinator receipt records, `workers.GraphTelemetry`), else none.
    Another backend's effort is that product's setting, not a DSH reasoning level."""
    context = model_context or {}
    if context.get("worker_backend", "dsh") != "dsh":
        return ""
    return str(context.get("effort") or "")


def prepare(
    identifier: str,
    *,
    workdir: Path,
    intent: str = "",
    project: Path | None = None,
    knobs: list[str] | None = None,
    model_context: dict[str, Any] | None = None,
    resource_limits: dict[str, Any] | None = None,
    resume: bool = False,
    headless: bool = False,
    omit_steering: bool = False,
    claude_code_checked: bool = False,
) -> tuple[str, Path]:
    """Lower the mode for a person to use, and leave the run ready to start.

    Returns the graph name the profile loads and the directory it lives in. The
    ledger is seeded **before** the lowering, because the lowering is what folds it
    into the agent prompts; seeding afterwards would produce a run nobody steered.

    ``claude_code_checked`` says the caller already ran `workers.claude_code_preflight`
    before creating anything (`run` does), so it is not run twice.
    """
    workdir = Path(workdir).expanduser().resolve()
    project = Path(project or person_project())
    if not resume:
        if "/" not in identifier:
            raise ValueError(f"{identifier!r} is not a <package>/<mode> identifier")
        Mode = registry.resolve(project, identifier)[1]
        mode = Mode()
        overrides = _parse_knob_overrides(list(knobs or []))
        if overrides:
            mode._apply_knob_values(overrides)
        state = mode.state_dict()
        # A required knob's default is only a placeholder. A headless run has nobody to
        # give the value later, so one with no value, or an empty or blank one, is refused
        # here, before ownership creates the run directory. A session a person opens may
        # start without it -- the idea comes in the conversation -- so there only a value
        # given explicitly blank is refused. Every mode that declares one is covered.
        from refactory_dsh.brief_guard import check_required_knobs
        from refactory_dsh.nn.validate import declared_knobs

        values = {name: entry["value"] for name, entry in (state.get("knobs") or {}).items()}
        given = {str(part).partition("=")[0].strip() for part in knobs or [] if "=" in str(part)}
        violations = [(name, message) for name, message in check_required_knobs(declared_knobs(state), values)
                      if headless or name in given]
        if violations:
            raise ValueError(f"refactory: {violations[0][1]}")
        from refactory_dsh.model import DshModelClient
        routing_context = dict(model_context or {})
        if resource_limits:
            routing_context.pop('budget_ledger', None)
        # Persist a concrete policy before lowering, including console/API opens. A run
        # whose workers call a model has its route complete before anything is written:
        # every lowered node then names the provider and model it runs on (dm-258).
        model_context = DshModelClient(project=project, **routing_context).context()
        if calls_models(state):
            model_context = require_route(model_context)
            if not claude_code_checked:
                # A Claude Code too old for a node's model fails at its first call, after
                # setup; the console's open and `run` both refuse it here instead.
                from refactory_dsh.workers import agent_roles, claude_code_preflight
                claude_code_preflight(model_context, roles=agent_roles(state),
                                      pins=mode.claude_code_versions())
    with ownership(workdir):
        if resume:
            if knobs or intent or model_context:
                raise ValueError('resume retains saved knobs, instructions and route; changes require explicit invalidation')
            from refactory_dsh.recovery import prepare as recover
            name = identifier.replace('/', '-')
            return name, recover(workdir, name, resource_limits=resource_limits)
        package, mode_name = identifier.split("/", 1)

        # Absolute, because this directory becomes DSH's session cwd and DSH refuses a
        # relative one: `interactive <mode>` with no `--workdir` used to fail before the
        # graph started, on the default root that is relative by design.
        workdir.mkdir(parents=True, exist_ok=True)
        from refactory_dsh import invocations, workers
        assert model_context is not None
        if resource_limits:
            from refactory_dsh.budgets import LEDGER, ResourceLimits
            ResourceLimits.from_dict(resource_limits)
            model_context['budget_ledger'] = str(workdir / LEDGER)

        name = f"{package}-{mode_name}"
        # A mode create built runs its agents confined to the run folder (`run_confine`),
        # on copies of its inputs made here, before anything is lowered (`run_inputs`).
        from refactory_dsh.run_confine import mark_run, package_root
        from refactory_dsh import secrets as _secrets
        import os as _os
        _pkg_name, _pkg_root = package_root(mode)
        _secret_names, _granted = _secrets.grant_at_start(_pkg_root, _pkg_name, dict(_os.environ))
        try:
            if _secret_names:
                _secrets.record_names(workdir, _secret_names)
            if mark_run(workdir, mode, granted_secrets=_secret_names, graph=mode.graph(),
                        require=True):
                from refactory_dsh.run_confine import copy_inputs_state
                state = copy_inputs_state(workdir, mode, state, project=project)
            from refactory_dsh.run_preparation import prepare_run
            graphs = prepare_run(
                state, workdir,
                invocation_name=name,
                mode_id=identifier,
                intent=intent.strip() or f"Run {identifier}.",
                transform=lambda workflow, stage_dir=None: workers.lower_workflow(
                    steering.for_run(workflow, stage_dir or workdir, omit_steering=omit_steering),
                    workdir, model_context, lowering.node_declarations(state)),
                runtime="spine",
                command="refactory run",
                resume_command=f"refactory graph-control resume --run {workdir}",
                worker_backend=model_context.get("worker_backend", "dsh"),
                resource_limits=resource_limits,
                project=project,
                knobs=list(knobs or []),
                model_context=model_context,
                owner_argv=['-m', 'refactory_dsh.interactive', identifier],
                omit_steering=omit_steering,
            )
            return name, graphs
        except BaseException:
            _secrets.cleanup()
            raise


def command(
    identifier: str,
    *,
    workdir: Path,
    graphs: Path,
    name: str,
    knobs: list[str] | None = None,
    project: Path | None = None,
    provider: str = "",
    model: str = "",
    effort: str = "",
    headless: bool = False,
) -> list[str]:
    """The DSH run whose stdin is the person's terminal.

    The run is a live session by default: the graph profile is asked for `--chat`, so
    each of the CEO's turns prints as it happens and a line typed between turns reaches
    it. ``headless`` builds exactly the one-shot argv this command has always built —
    the flag is *left out*, not set to false — because `--headless` is a promise to a
    script that the run it gets is the run it got before.
    """
    _, mode_name = identifier.split("/", 1)
    _profile = "graph"
    try:
        from refactory_dsh import pin as _pin_mod
        _profile = _pin_mod.driver_profile(workdir)
    except Exception:
        pass
    argv = [
        *dsh_command(),
        "--profile", _profile, "run",
        "--mode", name,
        "--task", TASK,
        "--budget", "1",
        "--graphs", str(graphs),
        # DSH takes this as the session cwd and refuses a relative one.
        "--workdir", str(Path(workdir).expanduser().resolve()),
        "--python-bin", str(venv_bin()),
        # Already the JSON string `--knobs` wants; see `run_on_dsh`.
        "--knobs", lowering.knob_environment(
            with_knobs(
                registry.resolve(Path(project or project_for_nodes()), identifier)[1],
                list(knobs or []),
            )
        )[lowering.KNOBS_ENV],
    ]
    # The graph profile takes these for the CEO agent it creates; the mode's own
    # agent nodes run through that same agent, so this is *the* model a run uses.
    if provider:
        argv += ["--provider", provider]
    if model:
        argv += ["--model", model]
    # The CEO's effort is part of the selection it is created with: DSH fixes a step's
    # selection before any request, and refuses a request that changes its effort.
    if effort:
        argv += ["--effort", effort]
    # A live session is the default for a person at a terminal. `--headless` is the
    # script's run, so it must not carry the flag that starts a conversation.
    if not headless:
        argv.append("--chat")
    return argv


def default_workdir(identifier: str) -> Path:
    """The run directory a mode gets when the caller names none: under the project the
    person names or stands in and trusts (`paths.trusted_project`), where a created
    package's ending and README say its results land; else under the working directory.

    One owner for the default, because a reader that has to find the run afterwards —
    the console attaching the run to its JSON, a person looking for the evidence, a
    created package's ending saying where its results land — must compute the same
    directory this run used.
    """
    from refactory_dsh.paths import trusted_project

    base = trusted_project() or Path.cwd()
    return (base / DEFAULT_ROOT / identifier.replace("/", "-")).expanduser().resolve()


def _sweep_run_end(workdir: Path) -> None:
    """The spine run's end, once its DSH child has exited however the run ended (an
    interrupt too): no builder probe's warm clone and no agent's workspace outlives it.
    One left on disk is named."""
    import logging

    try:
        from refactory_dsh.builder_probe import sweep_warm_clones
        sweep_warm_clones(workdir)
    except Exception as exc:
        logging.getLogger(__name__).warning("run-end cleanup under %s: %s", workdir, exc)
    try:
        from refactory_dsh.workspace import sweep as sweep_workspaces
        sweep_workspaces(workdir)
    except Exception as exc:
        logging.getLogger(__name__).warning("run-end cleanup under %s: %s", workdir, exc)


class _Interrupted:
    """A person's Ctrl-C that ends a run's ownership block, caught so the run still ends
    as a run does. Without it the interrupt skipped the run's end: warm clones, workspaces
    and a detached code graph build outlived the run, and nothing said that the run's
    folder and worktree were kept or how to continue. Entered before ``ownership``, so
    ownership is released first; ``end`` then returns the interrupt's exit status before
    anything that could start the run again (inline supervision)."""

    def __init__(self, workdir: Path) -> None:
        self.workdir = workdir
        self.caught = False

    def __enter__(self) -> "_Interrupted":
        return self

    def __exit__(self, kind: Any, _value: Any, _traceback: Any) -> bool:
        self.caught = kind is not None and issubclass(kind, KeyboardInterrupt)
        return self.caught

    def end(self) -> int:
        """Clean up as any run's end does, stop a code graph build still going, and say
        what was kept and the command that continues the run. 130, as an interrupt."""
        import logging

        _sweep_run_end(self.workdir)
        lines = [f"refactory: stopped. The run's folder is kept: {self.workdir}"]
        try:
            from refactory_dsh.code_graph import stop_build
            if stop_build(self.workdir):
                lines.append("Its code graph build was stopped too.")
        except Exception as exc:
            logging.getLogger(__name__).warning("code graph build under %s: %s", self.workdir, exc)
        try:
            from refactory_dsh.worktree import recorded
            tree = recorded(self.workdir)
        except Exception:
            tree = None
        if tree is not None:
            lines.append(f"Its worktree is kept: {tree.path} (branch {tree.branch})")
        from refactory_dsh.recovery import next_resume_command
        command = next_resume_command(self.workdir)
        if command:
            lines.append(f"Continue it: {command}")
        print("\n".join(lines), file=sys.stderr)
        return 130


def _write_token_summary(workdir: Path) -> None:
    """Persist per-step token breakdown to run-summary.json at run end."""
    import json as _json
    from refactory_dsh.console import _authoring, _spine

    spine = _spine(workdir)
    if not spine:
        return
    authoring = _authoring(workdir, spine)
    step_tokens = authoring.get("step_tokens")
    breakdown = authoring.get("step_token_breakdown")
    total = authoring.get("total_tokens")
    if not step_tokens and not breakdown:
        return
    from refactory_dsh.workers import RUN_SUMMARY
    summary_path = workdir / RUN_SUMMARY
    try:
        existing = _json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    except (OSError, _json.JSONDecodeError):
        existing = {}
    if not isinstance(existing, dict):
        existing = {}
    existing["step_tokens"] = step_tokens
    existing["step_token_breakdown"] = breakdown
    existing["total_tokens"] = total
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(_json.dumps(existing, indent=2) + "\n")


def _grant_ends_with_the_run(run: Callable[..., int]) -> Callable[..., int]:
    """A spine run's secrets are its own, however it ends.

    `prepare` grants the package's declared secrets (`secrets.grant_at_start` sets
    ``REFACTORY_GRANTED_SECRETS`` and each value in this process's environment and turns
    masking on), and the run's DSH child and the respawns its inline supervision starts
    inherit that environment. Once the run is over, ending said, they are put back as they
    were (`secrets.cleanup`), as the walker's and the DSH evaluator's run ends do. Left in
    place, a later run in this process got them too: its op runner hands package code every
    name on that list (`run.main`), even when the later package declares no secrets."""

    @functools.wraps(run)
    def scoped(*args: Any, **kwargs: Any) -> int:
        try:
            return run(*args, **kwargs)
        finally:
            from refactory_dsh import secrets

            secrets.cleanup()

    return scoped


@_grant_ends_with_the_run
def run(
    identifier: str,
    *,
    workdir: Path | None = None,
    source: str = "",
    source_format: str = "directory",
    intent: str = "",
    project: Path | None = None,
    timeout_s: int | None = None,
    model_timeout_s: int | None = None,
    knobs: list[str] | None = None,
    approve: list[str] | None = None,
    provider: str = "",
    model: str = "",
    headless: bool = False,
    worker_backend: str = "",
    effort: str = "",
    permission_mode: str = "",
    setting_sources: str = "",
    claude_executable: str = "",
    role_routes: dict[str, Any] | None = None,
    node_routes: dict[str, Any] | None = None,
    model_context: dict[str, Any] | None = None,
    resource_limits: dict[str, Any] | None = None,
    resume: bool = False,
    omit_steering: bool = False,
) -> int:
    """Lower, then run the mode under the CEO with the terminal attached.

    ``approve`` states a gate's answer before the run starts. It explicitly authorizes that gate throughout this run, unlike a one-visit
    terminal answer. It is recorded in the same ledger, so a run nobody is
    sitting at can still be given a person's decision -- explicitly, by name.

    A live session is the default: the CEO's turns print as they happen and a line
    typed between them reaches it. ``headless`` asks for the older one-shot run, which
    is what a script or CI wants.
    """
    # An agent's shell has no model and no profile (X29): one plain line, before anything
    # that would name a profile or how to make one.
    from refactory_dsh.workspace import refuse_in_tool_shell
    refuse_in_tool_shell()
    if workdir is None:
        workdir = default_workdir(identifier)
    workdir = Path(workdir).expanduser().resolve()
    _LAST_WORKDIR.append(workdir)
    # Pre-flight: both checks raise on failure before ownership() creates
    # the run directory, so a refused start leaves nothing behind.
    # On resume and respawn, use check_only so a stale build warns instead
    # of rebuilding (the supervisor would respawn repeatedly on a failed build).
    require_build(check_only=resume)
    from refactory_dsh.steer_probe import find_steer_module
    if find_steer_module() is None:
        if not resume:
            raise RuntimeError(
                f"no refactory.steer entry point is installed in {sys.executable}; "
                "run `uv sync` to register it"
            )
        else:
            import logging
            logging.getLogger(__name__).warning(
                "no refactory.steer entry point is installed in %s; "
                "steering will be unavailable — run `uv sync`",
                sys.executable,
            )
    from refactory_dsh import dsh_profile
    _profile_name = 'graph'
    _pin_checkout_for_check: Path | None = None
    if resume and workdir:
        try:
            from refactory_dsh import pin as _pin_mod
            _profile_name = _pin_mod.driver_profile(workdir)
            if _profile_name.startswith('graph-pin-'):
                import json as _json
                _rc = _json.loads((Path(workdir) / '.refactory' / 'run-config.json').read_text())
                _pco = _rc.get('driver', {}).get('pin_checkout')
                if _pco:
                    _pin_checkout_for_check = Path(_pco)
        except Exception:
            pass
    dsh_profile.require(name=_profile_name, checkout=_pin_checkout_for_check)
    # The run's model, settled before the run directory exists (dm-258). A live run
    # talks to the CEO and a run with agent nodes dispatches workers, so either one
    # needs a model: the route a flag, a route map or the stored choice gives, else
    # the visible first-run choice, else a refusal. A headless run of deterministic
    # nodes needs none; if its graph still needs the CEO, the graph runner refuses.
    interactive = not headless and sys.stdin.isatty()
    if not resume:
        # The project is settled once, here: the lowering, the knobs the DSH argv carries
        # and the run's `REFACTORY_PROJECT` all resolve the mode against the same one, so a
        # run started from a folder inside a project finds the packages installed there.
        # Create and edit write packages into a project; when the person names none, a new
        # one is made in ~/refactory-projects/<name> (the same folder design uses).
        # Resolve the model from the person's current project before an authoring
        # project may replace it: a new project has no refactory.workers.json, so
        # provider_config (the endpoint the provider needs) would be lost.
        invoking_project = Path(project or person_project())
        if project is None and _is_package_authoring(identifier):
            pkg_name = _knob_value(knobs, "name")
            if pkg_name:
                from refactory_dsh.projects import ensure_project_for_authoring
                project = ensure_project_for_authoring(pkg_name)
        project = Path(project or person_project())
        if model_context is None:
            from refactory_dsh.model import DshModelClient
            timeout_kwargs = {"timeout_s": model_timeout_s} if model_timeout_s is not None else {}
            model_context = DshModelClient(project=invoking_project, provider=provider, model=model, worker_backend=worker_backend,
                                           effort=effort, permission_mode=permission_mode,
                                           setting_sources=setting_sources,
                                           claude_executable=claude_executable,
                                           role_routes=role_routes, node_routes=node_routes, **timeout_kwargs).context()
        RunMode = registry.resolve(invoking_project, identifier)[1]
        run_mode = RunMode()
        overrides = _parse_knob_overrides(list(knobs or []))
        if overrides:
            run_mode._apply_knob_values(overrides)
        state = run_mode.state_dict()
        needed = not headless or calls_models(state)
        if needed:
            model_context = require_route(model_context, interactive=interactive)
            # A Claude Code too old for a node's model fails at its first call, after
            # setup and the worktrees; refuse it here, before ownership creates the run
            # directory (`prepare` is then told it was checked).
            from refactory_dsh.workers import agent_roles, claude_code_preflight
            claude_code_preflight(model_context, roles=agent_roles(state),
                                  pins=run_mode.claude_code_versions())
        # A design variant whose steps need more than design's (a sealed session, a
        # worktree) refuses here, before the run directory exists, not after its paid steps.
        refusal = _start_refusal(run_mode, model_context)
        if refusal:
            raise ValueError(refusal)
        provider, model = ceo_route(model_context, interactive=interactive, required=not headless)
        if model_context.get("worker_backend", "dsh") == "dsh" and (needed or provider):
            # A provider no route serves is refused here, in plain words naming the
            # workers file a run started here reads, instead of DSH's NO_ADAPTER later.
            from refactory_dsh.model import ModelChoiceError, undefined_provider_refusal
            routed = provider or str(model_context.get("provider") or "")
            refusal = undefined_provider_refusal(
                routed, project=invoking_project,
                declared=model_context.get("provider_config") or {}, check_key=True,
                home=model_context.get("dsh_home") or None)
            if refusal:
                raise ModelChoiceError(refusal)
        if model_context.get("worker_backend") == "openshell":
            print(OPENSHELL_MODEL_NOTE, file=sys.stderr)
    # Outermost, so a person's Ctrl-C is caught once ownership is released (`_Interrupted`).
    with _Interrupted(workdir) as stop, ownership(workdir) as owner:
        if resume:
            if source or source_format not in ('', 'directory') or approve or knobs or intent or model_context or provider or model or bool(worker_backend) or effort or permission_mode or setting_sources or claude_executable or role_routes or node_routes or model_timeout_s is not None:
                raise ValueError('resume retains saved inputs, knobs, instructions and routes; changes require explicit invalidation')
            import json

            saved = json.loads((workdir / '.refactory/run-config.json').read_text())
            # ── pin: detect drift and re-exec under the pin ──
            from refactory_dsh import pin as _pin
            _drift = _pin.detect_drift(saved)
            if _drift is not None:
                _pin_checkout = _pin.resolve_pin(saved['driver'], run_dir=workdir)
                if REPO_ROOT.resolve() != Path(_pin_checkout).resolve():
                    _pin_py = str(_pin.pin_python(_pin_checkout))
                    os.execv(_pin_py, [_pin_py, '-m', 'refactory_dsh.interactive', *sys.argv[1:]])
            if saved.get('mode') != identifier:
                raise ValueError('saved run belongs to a different mode')
            # Resource allocation is the only override accepted by recovery.
            effective_limits = resource_limits or saved.get('resource_limits')
            name, graphs = prepare(identifier, workdir=workdir, resource_limits=effective_limits, resume=True)
            project = Path(saved['project'])
            knobs = saved.get('knobs') or []
            model_context = saved.get('model_context')
            if model_context is None:
                from refactory_dsh.model import DshModelClient
                # Old unrouted runs still need a concrete native policy in the
                # child environment, even when no shared budget was configured.
                # They also did not opt into any ambient role or node overrides.
                model_context = DshModelClient(worker_backend='dsh', permission_mode='default',
                                               role_routes={}, node_routes={}).context()
            else:
                model_context = {**model_context, 'permission_mode': model_context.get('permission_mode') or 'default'}
            # A run saved before there was a choice resumes on the stored one, never on the
            # profile default it used to get (dm-258). Without one nothing is guessed: the
            # graph runner and each worker refuse an empty route.
            if (model_context.get('worker_backend', 'dsh') == 'dsh'
                    and not model_context.get('provider') and not model_context.get('model')):
                from refactory_dsh.dsh_profile import stored_model_choice
                model_context = {**model_context, **stored_model_choice(model_context.get('dsh_home') or None)}
            provider, model = ceo_route(model_context, required=False)
            # When pinned, rewrite runtime_root and python_bin so workers
            # use the pin's venv, not the original checkout's.
            _driver_rec = saved.get('driver', {})
            if model_context and _driver_rec.get('pin_checkout'):
                _pin_co = _driver_rec['pin_checkout']
                model_context = {
                    **model_context,
                    'runtime_root': _pin_co,
                    'python_bin': str(Path(_pin_co) / '.venv' / 'bin'),
                }
            resource_limits = effective_limits
        if source:
            from refactory_dsh.items import write_source

            # The harness's input port, fed at run time: the mode keeps the Task it was
            # built for and this run says which items to read instead.
            write_source(workdir, source_path=source, source_format=source_format or "directory")
        # The graph's own argv names the CEO route (`provider`, `model` above), and it is
        # the route the resolved context selected -- from a flag, a project file, a saved
        # run or the stored choice -- not the empty CLI flags a person left unset.
        # Without this the CEO ran the runtime's default provider while every node
        # dispatch honored the project's selection.
        if not resume:
            # A new run in a reused folder must not end with an earlier run's item scores:
            # the spine writes the records only when a run is done (`ending.score_line`).
            from refactory_dsh.items import RECORDS_FILE
            (workdir / RECORDS_FILE).unlink(missing_ok=True)
            name, graphs = prepare(
                identifier, workdir=workdir, intent=intent, project=project, knobs=knobs, model_context=model_context, resource_limits=resource_limits, headless=headless,
                omit_steering=omit_steering, claude_code_checked=True,
            )
        for pair in list(approve or []):
            gate, separator, value = str(pair).partition("=")
            if not separator or not gate.strip() or not value.strip():
                raise ValueError(f"--approve takes GATE=VALUE, not {pair!r}")
            # After prepare(), so the intent seed and the verdicts are both in the ledger.
            steering.Ledger(workdir).verdict(gate.strip(), value.strip(), approval=True)
        from refactory_dsh.run_flags import is_design

        # Design, or a design variant (`refactory design --mode`, #15).
        if not resume and is_design(identifier):
            # The approval gate shows delivery.md; one answered up front shows nothing,
            # so the person is told here instead (#350).
            from refactory_dsh import delivery

            approved = any(str(pair).partition("=")[0].strip() == "gate_strategy" for pair in approve or [])
            (delivery.announce if approved else delivery.forget)(
                dict(str(pair).split("=", 1) for pair in knobs or [] if "=" in str(pair)), workdir)
            unseen = run_mode.approved_unseen() if approved else ""
            if unseen:
                print(f"refactory: warning: {unseen}", file=sys.stderr)
        argv = command(
            identifier, workdir=workdir, graphs=graphs, name=name, knobs=knobs, project=project,
            provider=provider, model=model, effort=ceo_effort(model_context), headless=headless,
        )
        # stdin is inherited on purpose: the graph profile chats on it -- and its answerer
        # reads a gate's answer from it -- while a captured stdin is not a person.
        # A killed Python parent must not free the directory while its DSH child
        # continues. POSIX inherits this one descriptor, not ambient open files.
        inherited = {"pass_fds": (owner,)} if os.name != "nt" else {}
        from refactory_dsh.workers import RUN_SUMMARY
        summary_path = workdir / RUN_SUMMARY
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        # Only a headless run's stdout is the runner's JSON report, and goes to the file.
        # A live run's stdout is the person's terminal -- the CEO's messages, a `user`
        # gate's card and its `> ` prompt, the chat prompt -- and stays theirs; its
        # runner writes the report to the file itself (`reportResult`, dsh-graph).
        # Sending it to the file too hid every gate of a live run (#879's R2).
        summary_file = open(summary_path, 'w') if headless else None
        if summary_file is not None:
            inherited["stdout"] = summary_file
        else:
            # An earlier run's report must not stand in for this one's.
            summary_path.unlink(missing_ok=True)
        env = dict(os.environ)
        from refactory_dsh.workers import environment
        env.update(environment(model_context))
        if project:
            env["REFACTORY_PROJECT"] = str(project)
        budget = None
        if resource_limits:
            from refactory_dsh.budgets import RunBudget
            budget = RunBudget.open(workdir)
            try:
                budget.checkpoint()
            except BaseException:
                budget.pause()
                raise
            env["REFACTORY_BUDGET_LEDGER"] = str(budget.path)
            remaining = budget.remaining_s('final_validation')
            if remaining is not None:
                timeout_s = min(timeout_s, remaining) if timeout_s else remaining
        owner_start = int(time.time() * 1000) / 1000
        # dm-93: for headless runs, provide a stop condition that polls
        # spine-status.json. When the status is terminal, close stdin so the
        # coordinator's final report still gets written, wait a grace period,
        # then end the owner's process group the way run_owned/run_graph_command
        # already end it on a timeout.
        stop_condition = None
        if headless:
            from refactory_dsh import run_state as _rs

            def _terminal_stop() -> bool:
                return _rs.spine_status(workdir) in _rs.TERMINAL
            stop_condition = _terminal_stop
        # A headless run prints nothing of its own for an hour; a line per phase change
        # says where it is (`narration`). A live session prints each step already.
        from refactory_dsh import narration
        narrating = narration.follow(workdir) if headless else contextlib.nullcontext()
        try:
            with narrating:
                if model_context is not None or resource_limits:
                    from refactory_dsh.model import DshModelClient
                    from refactory_dsh.workers import run_graph_command
                    # Older unrouted checkpoints did not record a worker policy.
                    # Keep their native policy instead of upgrading them to skip.
                    context = model_context or DshModelClient(permission_mode='default').context()
                    code = run_graph_command(argv, workdir=workdir, context=context, cwd=str(REPO_ROOT),
                                             timeout=timeout_s, env=env,
                                             stop_condition=stop_condition, **inherited).returncode
                else:
                    code = run_owned(argv, cwd=str(REPO_ROOT), timeout=timeout_s, env=env,
                                     stop_condition=stop_condition, **inherited).returncode
        finally:
            if summary_file is not None:
                summary_file.close()
            if budget is not None:
                budget.pause()
    if stop.caught:
        return stop.end()
    # ── dm-94: ownership released; inline supervision runs outside ──
    try:
        _write_token_summary(workdir)
    except Exception:
        pass  # token summary is best-effort
    # dm-95: promote ready+last_failure to run-level failed before any reader
    # (status, supervisor) sees an unretried node failure as still active.
    try:
        from refactory_dsh.run_state import promote_unretried_failure
        promote_unretried_failure(workdir)
    except Exception:
        pass  # promotion is best-effort; do not mask the run's exit code
    # The spine is authoritative: when it says "done", the graph completed
    # regardless of the DSH process's exit code (the model's last turn may
    # have been aborted after the graph finished, or shutdown timed out).
    if code != 0:
        from refactory_dsh.run_state import spine_status as _spine_status
        if _spine_status(workdir) == 'done':
            code = 0
    _sweep_run_end(workdir)
    # In headless mode, when the run stopped at a user gate, print the exact
    # command a person uses to answer it and resume. Printed once, only here.
    # The human-facing ending leads with the actionable lines; the gate's
    # prompt and CEO notes follow, so the commands are never buried.
    if headless and code != 0:
        try:
            from refactory_dsh import console
            due_gates = console.gates(workdir)
            for gate_info in due_gates:
                gate_id = gate_info["id"]
                prompt = gate_info.get("prompt", "")
                verdicts = gate_info.get("verdicts", [])
                verdicts_str = ", ".join(verdicts)
                # Read the resume command from run-config.json when available.
                graph_resume = f"refactory graph-control resume --run {workdir}"
                resume_cmd = graph_resume
                config_path = workdir / ".refactory/run-config.json"
                if config_path.exists():
                    try:
                        import json as _json
                        _cfg = _json.loads(config_path.read_text())
                        resume_cmd = _cfg.get("resume_command", resume_cmd)
                    except (OSError, ValueError):
                        pass
                steer = f"refactory steer --run {workdir} --verdict {gate_id}="
                plan = workdir / "design.md"
                plan_path = str(plan) if plan.is_file() else str(workdir)
                print(f"Waiting for your approval of the plan: {plan_path}", file=sys.stderr)
                if resume_cmd != graph_resume:
                    print(f"Approve:        {steer}proceed", file=sys.stderr)
                    print(f"Give feedback:  {steer}reloop --note \"...\"", file=sys.stderr)
                    print(f"Then resume:    {resume_cmd}", file=sys.stderr)
                else:
                    print(f"Approve:        {steer}proceed --resume", file=sys.stderr)
                    print(f"Give feedback:  {steer}reloop --note \"...\" --resume", file=sys.stderr)
                print(f"Accepted verdicts: {verdicts_str}", file=sys.stderr)
                if prompt:
                    print(file=sys.stderr)
                    for line in prompt.splitlines():
                        print(f"  {line}", file=sys.stderr)
                if gate_info.get("ceo_notes"):
                    print(f"  CEO observation:", file=sys.stderr)
                    for ceo_line in gate_info["ceo_notes"].splitlines():
                        print(f"    {ceo_line}", file=sys.stderr)
        except (OSError, ValueError, KeyError, TypeError):
            pass  # gate diagnostic; do not mask the run's exit code
        # A run that stopped short of its end is said once, by its ending below
        # ("Halted — <why>"), not here as well.
    # Inline supervision for headless runs: if the owner exited and the
    # run needs supervision, respawn it within the same process.
    # dm-94: runs outside ownership so a consumed resume can start a new owner.
    if headless and code != 0:
        try:
            from refactory_dsh.supervisor import supervise
            result = supervise(workdir, first_exit_code=code, owner_start_time=owner_start)
            if result is not None:
                code = result
        except Exception:
            pass  # supervision is best-effort; don't mask the run's exit code
    say_end(workdir, code)
    return code


def say_end(workdir: Path, code: int) -> None:
    """A run's last words, once its owner exited with ``code``.

    What was made, how to run it and where it is; or why the run stopped, where its
    work is kept and the one command that goes on (`ending`). A run waiting at a gate
    says nothing more here: the gate's message is its ending. Then the warnings its
    steps printed, and last what it made (`_say_result`).
    """
    from refactory_dsh import ending
    if not ending.say(workdir, stream=sys.stdout) and code != 0:
        unsaid = ending.unrecorded_stop(workdir, code)
        if unsaid:
            print(unsaid, file=sys.stderr, flush=True)
    # Whatever the exit code: a warning matters most on a run that went wrong. Said
    # before the summary, so the run's last line is what it made.
    warned = run_warnings(workdir)
    if warned:
        print(warned, file=sys.stderr, flush=True)
    _say_result(workdir, code)
    _ENDED.add(Path(workdir).resolve())


#: The run folders whose ending `say_end` printed, so `run_ending` does not say it again.
_ENDED: set[Path] = set()


def _say_result(workdir: Path, code: int) -> None:
    """What a finished run made, as its last lines: what its copy of the person's folder
    left out (`target_snapshot.skipped_ending`), then the one line of what it made
    (`run_summary`): a package installed, or a draft with where it is and how to take
    it. A run that delivered a draft says so last whatever its owner's exit code (a
    supervised owner's own exit is 4); a run that stopped says nothing more here."""
    from refactory_dsh.ending import delivered_draft
    from refactory_dsh.target_snapshot import skipped_ending

    if code != 0 and not delivered_draft(workdir):
        return
    left_out = skipped_ending(workdir)
    if left_out:
        print(left_out, flush=True)
    # Every fact the run recorded, beside the ending that reads a few of them.
    summary = run_summary(workdir)
    if summary:
        print(summary, flush=True)


#: The facts worth showing a person who just ran a mode, in the order they read them.
SUMMARY_KEYS = (
    "name", "package_path", "files", "artifact", "check", "validation", "pull_request", "delivery_result",
    "smoke_score", "smoke_reason",
    "revision_of", "before_score", "after_score", "regressed", "revision_note",
)


#: The run directory ``run`` used, for `main`'s ending (set by `run`).
_LAST_WORKDIR: list[Path] = []


def workdir_of(given: str) -> Path | None:
    """The run directory the last `run` used: the one given, else the one it made."""
    return Path(given) if given else (_LAST_WORKDIR[-1] if _LAST_WORKDIR else None)


def run_ending(code: int, workdir: Path | None, *, unverified_ok: bool = False) -> int:
    """The end of a run: what it made (`_say_result`), unless `say_end` already said it,
    and its exit code (`verified_exit`)."""
    if workdir is not None and Path(workdir).resolve() not in _ENDED:
        _say_result(workdir, code)
    return verified_exit(code, workdir, unverified_ok=unverified_ok)


def verified_exit(code: int, workdir: Path | None, *, unverified_ok: bool = False) -> int:
    """A finished run's exit code: 0; `package_delivery.EXIT_DELIVERED_DRAFT` when it
    delivered a draft rather than its product (`ending.delivered_draft`), as the walker's
    mains do; or `verification.UNVERIFIED_EXIT_CODE` with the run's ending saying "done,
    unverified" when it finished with ``verified: false`` (C60)."""
    from refactory_dsh.ending import delivered_draft
    from refactory_dsh.package_delivery import EXIT_DELIVERED_DRAFT
    from refactory_dsh.verification import UNVERIFIED_EXIT_CODE, unverified, unverified_message

    if code != 0 or workdir is None:
        return code
    if delivered_draft(workdir):
        return EXIT_DELIVERED_DRAFT
    found = unverified(workdir)
    if found is None:
        return code
    print(unverified_message(found), file=sys.stderr)
    return 0 if unverified_ok else UNVERIFIED_EXIT_CODE


def run_summary(workdir: Path) -> str:
    """One plain-language line of what a finished run produced.

    The full facts stay in ``facts.json`` in the run folder; this line names the
    package, how many files it has, and whether the checks passed. Only a run whose
    ``install_result`` is ``installed`` says "installed": a run that delivered a draft
    says so, where the draft is and the command that takes it (`ending.draft_summary`),
    and any other run says it finished.
    """
    import json

    from refactory_dsh.ending import draft_summary
    from refactory_dsh.package_delivery import INSTALLED

    draft = draft_summary(workdir)
    if draft:
        return draft

    facts = Path(workdir) / "facts.json"
    if not facts.exists():
        return ""
    try:
        recorded = json.loads(facts.read_text())
    except (OSError, json.JSONDecodeError):
        return ""
    name = recorded.get("name") or ""
    files = recorded.get("files") or []
    file_count = len(files) if isinstance(files, list) else 0
    smoke = recorded.get("smoke_score")
    pr = recorded.get("pull_request") or ""
    revision = recorded.get("revision_of") or ""
    installed = str(recorded.get("install_result") or "") == INSTALLED

    parts: list[str] = []
    if file_count:
        parts.append(f"{file_count} file{'s' if file_count != 1 else ''}")
    from refactory_dsh import platform_cases
    from refactory_dsh.ending import smoke_scored

    # A platform case the mode failed on this commit, upheld or set aside by the judge
    # (`platform_cases.findings`): said where "all checks passed" would be.
    found = platform_cases.open_findings(Path(workdir))
    not_run = "" if found else platform_cases.could_not_run_line(Path(workdir))
    if smoke is not None and not smoke_scored(workdir):
        parts.append("not scored")
        if not_run:
            parts.append(not_run)
    elif smoke is not None:
        if smoke == 1.0 and not found:
            parts.append(not_run or "all checks passed")
        elif smoke != 1.0:
            from refactory_dsh.ending import plain_score
            parts.append(f"checks scored {plain_score(smoke)}")
    detail = f" ({', '.join(parts)})" if parts else ""
    if found:
        detail = f" with {platform_cases.open_line(Path(workdir), found)}{detail}"

    if installed and revision and name:
        line = f"refactory: revised {revision} as {name}{detail}"
    elif installed and name:
        line = f"refactory: package {name} installed{detail}"
    elif name:
        line = f"refactory: {name} finished{detail}"
        if recorded.get("delivery_result"):
            line += f" — {recorded['delivery_result']}"
    else:
        shown = {key: recorded[key] for key in SUMMARY_KEYS
                 if recorded.get(key) not in (None, "", [])}
        if not shown:
            return ""
        line = "refactory: run finished"
        if shown.get("delivery_result"):
            line += f" — {shown['delivery_result']}"

    if pr and pr not in line:
        line += f" — PR: {pr}"
    return line


def run_warnings(workdir: Path) -> str:
    """The run warnings this run's steps printed, as the run's journal recorded them.

    The spine hands each one to the CEO, but nothing makes the CEO repeat it, and a
    headless run's turns are read by nobody. A warning such as uncommitted changes
    in the target that the run left out changes what its result means, so the run
    lists them itself once it ends. Empty when no step warned.
    """
    from refactory_dsh import live
    from refactory_dsh.narration import PHASES

    records, _ = live.events(Path(workdir))
    last_emit = -1
    for i, record in enumerate(records):
        if record.get("kind") == "node_started" and record.get("node_id") == "emit":
            last_emit = i
    _per_round = frozenset({"building", "reviews"})
    lines = list(dict.fromkeys(
        _warning_line(_clean_warning(record['summary']))
        for i, record in enumerate(records)
        if record.get("kind") == "run_warning" and record.get("summary")
        and (PHASES.get(record.get("node_id", "")) not in _per_round or i > last_emit)
    ))
    if not lines:
        return ""
    return "\n".join(lines)


def _warning_line(text: str) -> str:
    """One warning as the run's end lists it; a tip (advice a person may take, such as
    freezing a setting) says ``Tip:``, not ``Warning:``."""
    import re

    tip = re.match(r"(?:package check \(advice\):\s*)?tip:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if tip:
        return f"  Tip: {tip.group(1)}"
    return f"  Warning: {text}"


def _clean_warning(text: str) -> str:
    """Strip stacked prefixes from a run warning summary."""
    import re
    text = re.sub(r'^(?:[\w.-]+:\s*)?(?:refactory:\s*)?(?:run warning:\s*)?(?:advisory:\s*)?',
                  '', text, count=1, flags=re.IGNORECASE).strip()
    return text[0].upper() + text[1:] if text else text


def main(argv: list[str] | None = None) -> int:
    """``python -m refactory_dsh.interactive <package>/<mode> --intent <text>``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m refactory_dsh.interactive",
        description="Run one mode with a person in the loop, on DSH.",
    )
    parser.add_argument("mode", help="the mode to run, as <package>/<name>")
    from refactory_dsh import run_flags
    # A run's flags, as `refactory run` spells them: one definition, so they cannot drift.
    run_flags.add_run_arguments(parser)
    parser.add_argument("--resume", action="store_true", help="recover a stopped known boundary, preserving completed stages")
    args = parser.parse_args(argv)

    from refactory_dsh.model import ModelChoiceError
    from refactory_dsh.run_confine import NETWORK_ENV
    from refactory_dsh.secrets import ALLOW_SECRET_ENV

    # `--network` and `--allow-secret` reach the run through the environment, for this run
    # only: however it ends, both are put back as they were, so a later run in this
    # process gets no network access or secret that nobody allowed it.
    flagged = {NETWORK_ENV: "1" if getattr(args, "network", False) else "",
               ALLOW_SECRET_ENV: ":".join(getattr(args, "allow_secrets", []))}
    before = {name: os.environ.get(name) for name, value in flagged.items() if value}
    workdir = Path(args.workdir) if args.workdir else None
    os.environ.update({name: flagged[name] for name in before})
    try:
        code = run(
            args.mode,
            workdir=workdir,
            source=args.source,
            source_format=args.source_format,
            intent=args.intent,
            knobs=args.knob,
            approve=args.verdict,
            timeout_s=args.timeout or None,
            model_timeout_s=getattr(args, 'model_timeout_s', None),
            provider=args.provider,
            model=args.model,
            headless=args.headless, resume=args.resume, worker_backend=args.worker_backend,
            effort=args.effort, permission_mode=args.permission_mode,
            setting_sources=args.setting_sources, claude_executable=args.claude_executable,
            role_routes=args.role_routes, node_routes=args.node_routes,
            resource_limits=run_flags.resource_limits(args),
            omit_steering=getattr(args, 'omit_steering', False),
        )
        code = run_ending(code, workdir_of(args.workdir), unverified_ok=args.unverified_ok)
    except ModelChoiceError as exc:  # no model to run on: the message says how to choose one
        print(f"refactory: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # a failed run must be a message, not a traceback
        # An exception with no message still says what failed: its kind.
        print(f"refactory: {str(exc).strip() or type(exc).__name__ + ' (no message)'}", file=sys.stderr)
        return 2
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return code


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
