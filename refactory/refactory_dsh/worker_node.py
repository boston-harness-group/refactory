"""Graph-owned agent dispatch bridge used by CLI and native GUI single runs."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
from typing import Any


def _resolve_pin_python(workdir: Path) -> str | None:
    """Read the driver's ``pin_checkout`` from run-config.json, return pin Python or ``None``."""
    config_path = workdir / '.refactory' / 'run-config.json'
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text())
        pin_co = config.get('driver', {}).get('pin_checkout')
        if pin_co:
            return str(Path(pin_co) / '.venv' / 'bin' / 'python')
    except Exception:
        pass
    return None


def _check_driver_mid_run(workdir: Path) -> str | None:
    """Return an error message if the driver moved and no pin exists, else ``None``.

    Called at worker dispatch time (brief R5): a process started mid-run after
    the driver moved either uses the pin or refuses with a message naming the
    run, the recorded commit and the command that pins it.
    """
    config_path = workdir / '.refactory' / 'run-config.json'
    if not config_path.exists():
        return None
    try:
        config = json.loads(config_path.read_text())
        driver = config.get('driver')
        if not driver:
            return None
        if driver.get('pin_checkout'):
            return None  # already pinned; handled by _resolve_pin_python
        commit = driver.get('commit')
        checkout = driver.get('checkout')
        if not commit or not checkout:
            return None
        import subprocess as _sp
        result = _sp.run(
            ['git', '-C', checkout, 'rev-parse', 'HEAD'],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip() != commit:
            return (
                f'the driver moved since run {workdir} launched '
                f'(recorded {commit[:12]}, now {result.stdout.strip()[:12]}). '
                f'Pin with: refactory graph-control resume --run {workdir}'
            )
    except Exception:
        pass
    return None


def _declared(workdir: Path, node: str) -> dict[str, Any]:
    from refactory_dsh.run import declarations
    return declarations(workdir, node)


def execute(spec: dict[str, Any], workdir: Path) -> dict[str, Any]:
    # When pinned, override model_context so workers use the pin's paths
    # for nested dispatch and DSH CLI resolution.
    _config_path = workdir / '.refactory' / 'run-config.json'
    if _config_path.exists() and spec.get('model_context'):
        try:
            _cfg = json.loads(_config_path.read_text())
            _pin_co = _cfg.get('driver', {}).get('pin_checkout')
            if _pin_co:
                spec = {**spec, 'model_context': {
                    **spec['model_context'],
                    'runtime_root': _pin_co,
                    'python_bin': str(Path(_pin_co) / '.venv' / 'bin'),
                }}
        except Exception:
            pass
    from refactory_dsh.agent_delivery import _path
    from refactory_dsh.model import DshModelClient
    if spec.get('schema_version') != 1:
        raise ValueError('unsupported worker spec version')
    for name in spec['reads']:
        if name not in (spec.get('optional_reads') or ()) and not _path(workdir, name).exists():
            raise ValueError(f'required worker input is missing: {name}')
    from refactory_dsh.run import NODE_ENV, _knobs, _read_facts, declarations
    manifest = json.loads(os.environ.get(NODE_ENV, '{}'))
    prompt_file = manifest.get('prompt_file')
    feedback_file = manifest.get('feedback_file')
    prompt = spec['prompt']
    if prompt_file:
        prompt_path = Path(prompt_file)
        if prompt_path.exists():
            prompt = prompt_path.read_text(encoding='utf-8')
    feedback = ''
    if feedback_file:
        fb_path = Path(feedback_file)
        if fb_path.exists():
            feedback = fb_path.read_text(encoding='utf-8')

    node = spec['node_id']
    if feedback:
        # With the files the gate that sent it back read and this step cannot see, as
        # the walker adds them (`run.with_unseen_reads`).
        from refactory_dsh.run import with_unseen_reads
        feedback = with_unseen_reads(feedback, _declared(workdir, node).get('unseen_reads'), workdir)
    from refactory_dsh import tool_policy as tool_policies
    tool_policy = tool_policies.check(spec.get('tool_policy'))

    # ── route refusal for no-tools ──
    if tool_policies.no_effect(tool_policy):
        refusal = tool_policies.route_refusal(tool_policy, spec['model_context'])
        if refusal:
            raise ValueError(f"worker node {node!r} declares tool_policy={tool_policy!r}, but {refusal}")
        # Validate single-output cardinality before the model
        if len(spec['writes']) != 1:
            raise ValueError(
                f"worker node {node!r} declares tool_policy={tool_policy!r} but has "
                f"{len(spec['writes'])} write(s); a no-tools node must declare "
                "exactly one output for its captured reply"
            )

    from refactory_dsh.nn.executor import RunContext, render
    from refactory_dsh.agent_delivery import fill_feedback
    context = RunContext(workdir, knobs=_knobs(), facts=_read_facts(workdir))
    _decl = declarations(workdir, node)
    context.fact_renames = dict(_decl.get("fact_renames") or {})
    context.knob_renames = dict(_decl.get("knob_renames") or {})
    # Re-fill feedback keys before rendering — a failure to re-derive
    # a declared key refuses the dispatch (dm-120).
    values = {**context.knobs_view(), **context.facts_view()}
    values, refilled_keys = fill_feedback(
        workdir, node, values,
        feedback_keys=spec.get("feedback_keys"),
    )
    if refilled_keys:
        _saved_fr = context.fact_renames
        _saved_kr = context.knob_renames
        context = RunContext(workdir, knobs=context.knobs, facts={**context.facts, **{k: values[k] for k in refilled_keys}})
        context.fact_renames = _saved_fr
        context.knob_renames = _saved_kr
    # On a structure step's trial, a slot the proposal put into this prompt and left
    # unfilled is refused, as the walker refuses it (`items.STRICT_SLOTS`).
    from refactory_dsh.items import unfilled_slots, unfilled_slots_refusal
    _refused_slots = unfilled_slots_refusal(workdir, node,
                                            unfilled_slots(prompt, values, refilled_keys))
    if _refused_slots:
        raise ValueError(_refused_slots)
    # The node's own role, as the walker's session records it; a spec from before the
    # role was written keeps the generic one.
    client = DshModelClient(**spec['model_context']).for_node(node, role=spec.get('role', 'worker'))
    if tool_policies.no_effect(tool_policy):
        if not callable(getattr(client, 'with_tool_policy', None)):
            raise ValueError(
                f"worker node {node!r} declares tool_policy={tool_policy!r} but the model "
                "client does not support with_tool_policy"
            )
    if callable(getattr(client, 'with_tool_policy', None)):
        client = client.with_tool_policy(tool_policy)
    # A fix for the builder resumes its last session where the runtime can (`workers.resumable`).
    from refactory_dsh.workers import resumable
    client = resumable(client, workdir, node, context.facts)
    # A node that declares a workspace works there (`workspace.py`): prepared before the
    # delivery bracket opens, so the contract can name it, and collected into the node's
    # outputs before the bracket closes, so delivery checks what the workspace produced.
    from refactory_dsh import workspace as workspaces
    from refactory_dsh.agent_delivery import delivered_prompt, earlier_outputs, previous_output
    from refactory_dsh.node_retry import deliver
    runtime_root = (client.context() or {}).get('runtime_root') if spec.get('workspace') else None

    _sealed = workspaces.is_sealed({
        'kind': 'agent', 'tools': spec.get('tools') or (), 'tool_policy': spec.get('tool_policy'),
        'workspace': spec.get('workspace')})
    # The files of its previous visit a sealed step a gate sent back is given again, as
    # on the walker (`agent_delivery.earlier_outputs`): found once, for its workspace,
    # its prompt and its receipt.
    earlier = earlier_outputs(workdir, node, spec['writes'], spec.get('reads') or (),
                              feedback) if _sealed else []

    def dispatch_workspace(retrying: bool, keep: bool = False, session: int | None = None):
        from refactory_dsh.attempt_processes import keeps_workspace
        kept = keeps_workspace(workdir, node, retrying=retrying, keep=keep, session=session)
        return workspaces.dispatched(
            workdir, node, spec.get('workspace'), knobs=context.knobs, facts=context.facts,
            route=client.route(), fresh=retrying and not kept,
            runtime_root=Path(runtime_root) if runtime_root else None,
            tools=spec.get('tools') or (),
            reads=workspaces.present_reads(workdir, spec.get('reads') or (),
                                           spec.get('optional_reads'), node),
            earlier=earlier, hand_on=spec.get('hand_on'))

    system = render(spec.get('system_prompt', ''), context)
    # Pre-flight: refuse a non-empty system prompt on a route that cannot carry it.
    if system:
        from refactory_dsh.workers import capabilities as _caps
        backend = client.route().get('worker_backend', 'dsh')
        if not _caps(backend).get('system_prompt'):
            raise ValueError(
                f"worker node {node!r} has a system prompt, but the {backend!r} "
                "route does not support a system-prompt channel"
            )

    # A non-workspace agent with tools is confined to the run directory, so its
    # file tools cannot write outside it (`workers.permission_patch`).
    _confine_to_run = not tool_policies.no_effect(tool_policy) and not spec.get('workspace')
    if _confine_to_run:
        # Its temporary folder is the run's own (`run_confine.agent_tmp`), where a
        # confined agent may write: never inside ``.refactory``, read only to it.
        from refactory_dsh import run_confine

        _run_env: dict[str, str | None] | None = run_confine.agent_environment(workdir)
    else:
        _run_env = None

    def ask(attempt, sent, place):
        if place is None:
            if _confine_to_run:
                return attempt.complete(sent, workdir=workdir, cwd=workdir,
                                        confine=True, env=_run_env, system=system)
            return attempt.complete(sent, workdir=workdir, system=system)
        return workspaces.ask(place, attempt, sent, workdir=workdir, system=system)

    _capture_final = client.route()["worker_backend"] == "dsh"
    if tool_policies.no_effect(tool_policy) or _sealed:
        # A sealed step answers in its reply too, as on the walker (`nn.executor`).
        _capture_final = True
    # A step the person's pause stopped mid-work is told so, with what it had changed
    # (`interruption`), as the walker tells it.
    from refactory_dsh import interruption
    output, receipt = deliver(
        workdir, node, prompt=interruption.with_notice(delivered_prompt(workdir, node, render(prompt, context), feedback, previous_output(
            workdir, spec['writes'], node=node, sees_run_dir=not tool_policies.no_effect(tool_policy) and not spec.get('workspace'))
            if feedback else '', earlier, writes=spec['writes']), workdir, node, writes=spec['writes']),
        writes=spec['writes'], reads=spec['reads'], client=client, ask=ask,
        capture_final=_capture_final, rule=spec.get('retry'),
        timeout_s=spec['model_context'].get('node_wall_s'), budget=getattr(client, '_budget', None),
        workspace=dispatch_workspace, tool_policy=tool_policy,
        keeps_tool_markup=bool(spec.get('keeps_tool_markup')),
        # The verdict gate that reads this answer, as the lowering declared it
        # (`lowering.judge_verdict`), as the walker takes it from the graph.
        verdict=_declared(workdir, node).get('verdict'),
        write_renames=dict(spec['write_renames']) if spec.get('write_renames') else None,
        earlier=earlier)
    # The item's record says the system prompt its calls were sent with, as the walker's does.
    from refactory_dsh.items import note_system
    note_system(workdir, node, system)
    for check in spec.get('post_checks', []):
        artifact = _path(workdir, check['path'])
        if check.get('must_exist', True) and not artifact.exists():
            raise ValueError(f'worker artifact check failed: {check["path"]} missing')
        if artifact.is_file():
            if artifact.stat().st_size < check.get('min_size', 0):
                raise ValueError(f'worker artifact check failed: {check["path"]} too small')
            for text in check.get('must_contain', []):
                if text not in artifact.read_text():
                    raise ValueError(f'worker artifact check failed: {check["path"]} missing required text')
    from refactory_dsh.run import declarations, update_facts
    produces = spec.get('produces')
    if produces is None:
        produces = declarations(workdir, node)['produces']
    if produces:
        value = output
        if spec['writes']:
            try:
                value = _path(workdir, spec['writes'][0]).read_text()
            except (UnicodeDecodeError, IsADirectoryError):
                pass
        # Only this fact: a sibling branch may have written others since this one began.
        update_facts(workdir, {produces[0]: value})
    if output:
        update_facts(workdir, {f"{node}_reply": output})
    return receipt


def main() -> int:
    try:
        workdir = Path.cwd()
        # ── mid-run driver check (brief R5) ──
        # If the run is pinned, re-exec under the pin's Python so the
        # worker loads the pinned code.  If not pinned but the driver
        # moved, refuse with a diagnostic message.
        _pin_py = _resolve_pin_python(workdir)
        if _pin_py:
            # Compare sys.prefix (the venv root) with the pin's venv, not
            # os.path.realpath: uv venvs symlink to the shared interpreter,
            # so realpath resolves both to the same binary and the switch
            # never fires.  Re-exec with ``-m refactory_dsh.worker_node``
            # so the pin's package is loaded, not sys.argv[0] (which under
            # ``-m`` is the driver's worker_node.py file path).
            _pin_venv = str(Path(_pin_py).parent.parent)
            if sys.prefix != _pin_venv:
                # Guard against infinite re-exec: if we already re-exec'd
                # once and are still not on the pin, something is broken.
                if os.environ.get('_REFACTORY_WORKER_REEXEC'):
                    print(
                        f'worker: re-exec did not land on the pin '
                        f'(expected prefix {_pin_venv}, got {sys.prefix}); '
                        f'the pin venv may be broken',
                        file=sys.stderr,
                    )
                    return 1
                if os.path.isfile(_pin_py):
                    os.environ['_REFACTORY_WORKER_REEXEC'] = '1'
                    os.execv(_pin_py, [_pin_py, '-m', 'refactory_dsh.worker_node', *sys.argv[1:]])
                print(
                    f'worker: pinned Python {_pin_py} not found; '
                    f'run `refactory pin list` to inspect',
                    file=sys.stderr,
                )
                return 1
        else:
            _drift_msg = _check_driver_mid_run(workdir)
            if _drift_msg:
                print(f'worker: {_drift_msg}', file=sys.stderr)
                return 1
        path = Path(sys.argv[1])
        serialized = path.read_text()
        if path.parent.name == 'worker-specs':
            import hashlib
            if hashlib.sha256(serialized.encode()).hexdigest() != path.stem:
                raise ValueError('worker spec was modified after graph preparation; refusing execution')
        spec = json.loads(serialized)
        before_visit: dict[str, Any] = {}
        facts_before: dict[str, Any] = {}
        if spec.get('falls_back'):
            # Its declared files and facts before its visit, put back if it falls back.
            from refactory_dsh.node_retry import snapshot_outputs
            from refactory_dsh.run import _read_facts
            before_visit = snapshot_outputs(workdir, spec.get('writes'))
            facts_before = _read_facts(workdir)
        # A watched run records this worker's process group, its model session's included,
        # so a run that is stopped ends it even when the runtime that started it, which
        # would end it by its own disposal, had to be killed (`dsh_runtime._stop_run`).
        from refactory_dsh import activity
        # The project's own packages are found here as in every node command
        # (`run.install_workspace_packages`): a sealed step reads its pass's Task (its tool
        # environment) by reference, and that Task may be one of them. Nothing is imported.
        from refactory_dsh.run import install_workspace_packages
        install_workspace_packages()
        record = activity.record_process()
        try:
            receipt = execute(spec, Path.cwd())
            print(json.dumps({'node': receipt['node'], 'status': receipt['status']}))
            return 0
        except Exception as error:
            from refactory_dsh.node_retry import falls_back_on, leaves_no_answer
            # An optional fork branch is missing on any failure; an agent step in a data
            # pass only when its retries are spent or it ran out of output or turns
            # without answering (`missing_on_crash`); a step with a fallback on a genuine
            # failure, never a timeout (`falls_back`).
            fell = bool(spec.get('falls_back')) and falls_back_on(error)
            if spec.get('optional') or (spec.get('missing_on_crash')
                                        and leaves_no_answer(error)) or fell:
                node_id = spec.get('node_id', 'unknown')
                if fell:
                    # Its outputs as its visit found them: its fallback sees what it saw,
                    # and nothing it left half-made is graded (`Executor._missing_optional`).
                    from refactory_dsh.node_retry import restore_outputs
                    from refactory_dsh.run import declarations, update_facts
                    restore_outputs(workdir, before_visit)
                    produces = spec.get('produces')
                    if produces is None:
                        produces = declarations(workdir, node_id)['produces']
                    if produces:
                        update_facts(workdir, {f: facts_before[f] for f in produces
                                               if f in facts_before},
                                     tuple(f for f in produces if f not in facts_before))
                # Its missing record, why, and its delivery settled (dm-232), as the
                # walker and the bridge record it (`agent_delivery.record_missing`).
                from refactory_dsh.agent_delivery import record_missing
                unsettled = record_missing(workdir, node_id, error)
                if unsettled is not None:
                    # The branch stays missing either way; a marker left pending only
                    # makes the next resume ask for `graph-control acknowledge`.
                    print(f'refactory: run warning: could not settle the delivery marker of '
                          f'optional {node_id}: {unsettled}; '
                          f'a later resume asks for graph-control acknowledge', file=sys.stderr)
                print(json.dumps({'node': node_id, 'status': 'missing'}))
                # The spine records the node failed, not completed (`run.OPTIONAL_MISSING_MARKER`).
                print('--- refactory optional node missing ---', file=sys.stderr)
                return 0
            raise
        finally:
            activity.forget_process(record)
    except Exception as error:
        print(f'worker: {error}', file=sys.stderr)
        # The one line the spine names the failure by (`nodeErrorLine`): the error's type
        # and first line, after the marker, last in stderr -- never a line of the message
        # above, which may quote a model's reply (`items.first_line`).
        from refactory_dsh.items import WORKER_ERROR_MARKER, first_line
        print(WORKER_ERROR_MARKER, file=sys.stderr)
        print(f'{type(error).__name__}: {first_line(error)}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
