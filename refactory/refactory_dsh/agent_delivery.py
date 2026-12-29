"""Agent artifact delivery and context receipts shared by the walker and DSH.

Receipts establish which context was supplied and which bytes were delivered. They
are not model acknowledgements or evidence that the work satisfies that context.
Artifact bytes and the model's final response are retained separately, unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from refactory_dsh import target_guard
from refactory_dsh.invocations import EVIDENCE, REVIEWERS, WORKTREE_RECORD
from refactory_dsh.tool_policy import check as check_tool_policy, no_effect

ROOT = Path('.refactory/agent-delivery')

# ── feedback re-fill ──────────────────────────────────────────────────────────


def fill_feedback(workdir: Path, node: str, values: dict[str, Any], *,
                  feedback_keys: tuple[str, ...] | list[str] | None = None,
                  ) -> tuple[dict[str, Any], list[str]]:
    """Re-derive missing feedback keys from persisted files before rendering.

    Core function that resolves the ``refactory.feedback_refill`` entry-point
    group.  Called at the three render sites (worker_node, nn/executor,
    agent_delivery.main) before ``render()``.

    Parameters
    ----------
    workdir : Path
        The run directory.
    node : str
        The node id, used to read ``declarations.json[node]["feedback_keys"]``
        when *feedback_keys* is ``None``.
    values : dict
        The ``{**knobs, **facts}`` dict that ``render`` will use.
    feedback_keys : tuple or list or None
        When a tuple or list, used as the key list directly.  When ``None``,
        reads the node's keys from ``declarations.json`` (for the worker route
        and agent_delivery.main).
    """
    if feedback_keys is None:
        # Read from declarations.json
        decl_path = Path(workdir) / ".refactory" / "declarations.json"
        if decl_path.is_file():
            try:
                import json as _json_mod
                decls = _json_mod.loads(decl_path.read_text())
                node_decl = decls.get(node) or {}
                feedback_keys = tuple(node_decl.get("feedback_keys") or ())
            except (OSError, ValueError, KeyError):
                feedback_keys = ()
        else:
            feedback_keys = ()

    if not feedback_keys:
        return values, []

    # Check if all keys are filled
    missing = [k for k in feedback_keys if not values.get(k)]
    if not missing:
        return values, []

    # Resolve the entry point
    import importlib.metadata
    eps = importlib.metadata.entry_points(group='refactory.feedback_refill')
    if not eps:
        # No entry point installed — refuse with "re-run uv sync"
        raise RuntimeError(
            "feedback keys are unfilled but no refactory.feedback_refill entry point is "
            "installed; re-run `uv sync` or `./install.sh`"
        )

    ep = list(eps)[0]
    refill_fn = ep.load()
    return refill_fn(Path(workdir), feedback_keys, values)

#: The heading a reloop's feedback travels under, ahead of the node's prompt.
FEEDBACK_HEADING = '## Feedback for this visit'


#: The heading the step's own output from its previous visit travels under, after the
#: feedback, so a step sent back (by its own judge, or by a later one with back_to) sees it.
PREVIOUS_HEADING = '### Your output from the previous visit'
#: The most characters of that output said (head and tail, the cut said).
PREVIOUS_CHARS = 8000


def previous_output(workdir: Path, writes: Sequence[str], *, sees_run_dir: bool,
                    node: str | None = None) -> str:
    """What a step wrote on its previous visit (its first declared write, as it stands
    before this visit runs), for :func:`with_feedback`; empty when it wrote nothing or
    can read it itself (``sees_run_dir``: an agent whose tools work in the run
    directory). Over :data:`PREVIOUS_CHARS` its head and tail are kept and the cut is
    said. Both runtimes read it here, from the same file.

    With ``node`` (the step's id), empty too when the step has not run here before (no
    delivery of its own, :func:`_delivered_before`): a step a route's way hands its
    reason to runs for the first time, and a file under its write's name is another
    step's."""
    if sees_run_dir or not writes:
        return ''
    if node is not None and not _delivered_before(Path(workdir), node):
        return ''
    try:
        text = _path(Path(workdir), writes[0]).read_text(encoding='utf-8').strip()
    except (OSError, ValueError, UnicodeDecodeError):
        return ''
    if len(text) > PREVIOUS_CHARS:
        half = PREVIOUS_CHARS // 2
        text = (f'{text[:half]}\n[... {len(text) - 2 * half} characters omitted ...]\n'
                f'{text[-half:]}')
    return text


def _delivered_before(workdir: Path, node: str) -> bool:
    """Whether ``node`` was delivered in ``workdir`` before: a finished receipt of its
    own (not the one this visit opened), as :func:`_set_aside_stale_outputs` tells a
    step's own output from another step's."""
    return bool(finished_receipts(workdir, node))


#: Said once to a sealed step a gate sent back, naming the files of its previous visit
#: that are in its workspace again (:func:`earlier_outputs`): those, and no other.
EARLIER_FILES = ('Of what you made on your previous visit, only these files are in your '
                 'working directory again: {names}. Nothing else from that visit is there.')


def finished_receipts(workdir: Path, node: str | None = None
                      ) -> list[tuple[dict[str, Any], Path]]:
    """The finished receipts in ``workdir`` with their folders, oldest first: ``node``'s,
    or every node's."""
    found = []
    for path in (Path(workdir) / ROOT).glob('*/receipt.json'):
        try:
            receipt = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(receipt, dict) and receipt.get('node') and receipt.get('status') in (
                'delivered', 'failed', 'superseded') and node in (None, receipt['node']):
            found.append((receipt, path.parent))
    return sorted(found, key=lambda pair: str(pair[0].get('started', '')))


def earlier_file(workdir: Path, node: str, name: str) -> Path | None:
    """Where the file ``name`` that ``node`` wrote on an earlier visit is now: in the
    run directory until the next visit's bracket opens, then set aside under the
    receipt of the visit that wrote it (:func:`_set_aside_stale_outputs`), where a retry
    of that next visit finds it. None when there is none."""
    workdir = Path(workdir)
    try:
        here = _path(workdir, name)
    except ValueError:
        return None
    if here.is_file() and not here.is_symlink():
        return here
    for _receipt, folder in reversed(finished_receipts(workdir, node)):
        kept = [p for p in (folder / 'previous').glob(f'*/{name}')
                if p.is_file() and not p.is_symlink()
                and p.relative_to(folder / 'previous').parts[0].isdigit()]
        if kept:
            return max(kept, key=lambda p: int(p.relative_to(folder / 'previous').parts[0]))
    return None


def earlier_outputs(workdir: Path, node: str, writes: Sequence[str], reads: Sequence[str],
                    feedback: str) -> list[str]:
    """The files a step sent back by a gate (``feedback``) left on its previous visit and
    is given again: its declared writes after the first (its reply, which its prompt
    quotes, :func:`previous_output`), less those it reads anyway and its session log,
    that are still to be found (:func:`earlier_file`). A sealed step starts each visit in
    a fresh workspace holding only what it reads, so both runtimes copy these in beside
    them (`workspace.dispatched`), say so (:func:`with_feedback`), and note what they
    held (:func:`begin`), so a visit that leaves one as it was is recorded as that.
    Nothing for a first visit, a visit with no feedback, or a file the step never wrote."""
    from refactory_dsh.workspace import is_session_log

    if not (feedback or '').strip() or not _delivered_before(Path(workdir), node):
        return []
    return [name for name in list(writes)[1:]
            if name not in reads and not is_session_log(name)
            and earlier_file(workdir, node, name) is not None]


def _restored(workdir: Path, node: str, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    """What each file of ``names`` that ``node`` is given again holds now, and the visit
    it has held it since: the visit before this one, or the one the last receipt says it
    was already unchanged since."""
    delivered = [receipt for receipt, _folder in finished_receipts(workdir, node)
                 if receipt.get('status') == 'delivered']
    last = delivered[-1] if delivered else {}
    held: dict[str, dict[str, Any]] = {}
    for name in names:
        path = earlier_file(workdir, node, name)
        if path is None:
            continue
        since = (last.get('unchanged_since') or {}).get(name) or len(delivered)
        held[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'since': since}
    return held


def with_feedback(prompt: str, feedback: str, previous: str = '',
                  earlier: Sequence[str] = ()) -> str:
    """``prompt`` with the feedback a reloop left for this visit, said once, and the step's
    own output from its previous visit (``previous``, :func:`previous_output`) under
    :data:`PREVIOUS_HEADING`, so a step sent back sees what it wrote last.

    A gate that sends a node back says why, and the node's next prompt must carry it.
    Most prompts already do -- their template renders the gate's reason from a fact
    (design mode's `emit`: "What went wrong last time") -- and repeating it under a
    second heading only doubles a long check log. So the feedback is added, under
    :data:`FEEDBACK_HEADING` ahead of the prompt, unless the rendered prompt already
    says it (:func:`_rendered`). Both runtimes deliver through here: the spine's worker
    with the feedback file the spine wrote, the walker with the reason its gate gave.

    ``earlier`` names the files of its previous visit that are in its workspace again
    (:func:`earlier_outputs`): said in one line (:data:`EARLIER_FILES`) after the
    feedback, or alone ahead of the prompt when the prompt already says the feedback.
    """
    feedback = (feedback or '').strip()
    # The files of its previous visit that it was given again (:func:`earlier_outputs`).
    files = EARLIER_FILES.format(names=', '.join(f'`{name}`' for name in earlier)) if earlier else ''
    if not feedback:
        return prompt
    if _rendered(feedback, prompt):
        return f'{files}\n\n{prompt}' if files else prompt
    previous = (previous or '').strip()
    if previous:
        fence = '`' * max(3, 1 + max((len(run) for run in re.findall(r'`+', previous)),
                                     default=0))
        feedback = f'{feedback}\n\n{PREVIOUS_HEADING}\n{fence}\n{previous}\n{fence}'
    if files:
        feedback = f'{feedback}\n\n{files}'
    return f'{FEEDBACK_HEADING}\n\n{feedback}\n\n{prompt}'


#: Where what a gate handed each step on its latest visit is kept, a file a step.
RECEIVED = ROOT / 'received'


def received(workdir: Path, node: str) -> str:
    """What a gate handed ``node`` on its latest visit (:func:`delivered_prompt`); empty
    when that visit was handed nothing, or it has not run."""
    try:
        return (Path(workdir) / RECEIVED / f'{node}.md').read_text(encoding='utf-8').strip()
    except (OSError, ValueError):
        return ''


def with_received(prompt: str, workdir: Path) -> str:
    """``prompt`` with each quote of what another step received (`core_ops.build.
    _anchor_instructions`) opened by what a gate handed that step on its latest visit,
    under the heading that step saw it under: the step's prompts alone are what it got
    on a first visit, and a step sent back got the send-back too. For a quoted step
    that is gone it is what the step that writes its output now was handed. A judge of a step's
    second answer reads what that answer was asked for."""
    from refactory_dsh.nn.core_ops.build import quote_opening

    def opened(match: re.Match[str]) -> str:
        said = received(workdir, match.group('now') or match.group('step'))
        return match.group(0) + (f'{FEEDBACK_HEADING}\n\n{said}\n\n' if said else '')

    return quote_opening().sub(opened, prompt)


def delivered_prompt(workdir: Path, node: str, prompt: str, feedback: str, previous: str = '',
                     earlier: Sequence[str] = (), writes: Sequence[str] = ()) -> str:
    """The rendered ``prompt`` as ``node`` is sent it on this visit, on both runtimes:
    saying the files it writes where it has a line for them (`executor.context.with_writes`),
    naming the files another step left for it undeclared (`workspace.with_handed`),
    with its feedback (:func:`with_feedback`), and with each quote of another step
    saying what that step was handed too (:func:`with_received`). What ``node`` is handed
    is kept for the steps that quote it (:func:`received`), in place of its last visit's."""
    kept = Path(workdir) / RECEIVED / f'{node}.md'
    try:
        if (feedback or '').strip():
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(feedback.strip() + '\n', encoding='utf-8')
        else:
            kept.unlink(missing_ok=True)
    except OSError:  # a quote then says less; the step itself is told all the same
        pass
    from refactory_dsh.nn.executor.context import with_writes

    from refactory_dsh.workspace import with_handed

    # What a step an operator added left for this one without declaring it, said last.
    prompt = with_handed(with_writes(prompt, writes), workdir, node)
    sent = with_feedback(prompt, feedback, previous, earlier)
    return sent[:len(sent) - len(prompt)] + with_received(prompt, workdir)


#: How a gate's reason over the runner's limit is clipped: head, this marker, tail
#: (`run._clipped`, and `reasonOf` in workflow-spine's `execute.ts`).
_CLIPPED = re.compile(r'\n… \(clipped from \d+ characters\) …\n')


def _rendered(feedback: str, prompt: str) -> bool:
    """Whether ``prompt`` already says ``feedback``: its lines appear, whole and in a row,
    among the prompt's. Text that merely occurs inside a longer line is not the same
    words -- a note "add tests" is not said by "add tests for every change". A reason
    clipped to the runner's limit is said when its head and its tail both are, the head
    ending and the tail starting where the clip cut a line."""
    lines = [line.rstrip() for line in prompt.split('\n')]
    clipped = _CLIPPED.split(feedback)
    if len(clipped) == 2:
        head, tail = clipped
        return _lines_in(head, lines, cut_last=True) and _lines_in(tail, lines, cut_first=True)
    return _lines_in(feedback, lines)


def _lines_in(text: str, lines: list[str], *, cut_first: bool = False, cut_last: bool = False) -> bool:
    """Whether ``text``'s lines are a run of ``lines``; a cut first line need only end one,
    a cut last line only begin one."""
    wanted = [line.rstrip() for line in text.split('\n')]
    last = len(wanted) - 1
    for start in range(len(lines) - last):
        for offset, want in enumerate(wanted):
            have = lines[start + offset]
            cut_start, cut_end = cut_first and offset == 0, cut_last and offset == last
            same = (want in have if cut_start and cut_end else have.endswith(want) if cut_start
                    else have.startswith(want) if cut_end else have == want)
            if not same:
                break
        else:
            return True
    return False


CONTRACT_START = '<!-- refactory worker execution -->'
CONTRACT_END = '<!-- end refactory worker execution -->'

_UNSET: object = object()
_worktree_state: Any | None | object = _UNSET
_delivery_identity: Any | None | object = _UNSET
_skip_receipt: Any | None | object = _UNSET


def get_worktree_state() -> Any | None:
    """Return the registered worktree-state namespace, discovering it via entry points on first call."""
    global _worktree_state
    if _worktree_state is _UNSET:
        eps = importlib.metadata.entry_points(group='refactory.worktree_state')
        if len(eps) > 1:
            raise RuntimeError(
                f"expected at most one 'refactory.worktree_state' entry point, "
                f"got {len(eps)}: {[ep.name for ep in eps]}"
            )
        if eps:
            ep = next(iter(eps))
            _worktree_state = ep.load()
        else:
            _worktree_state = None
    return _worktree_state


def get_delivery_identity() -> Any | None:
    """Return the registered delivery-identity callable, discovering it via entry points on first call."""
    global _delivery_identity
    if _delivery_identity is _UNSET:
        eps = importlib.metadata.entry_points(group='refactory.delivery_identity')
        if len(eps) > 1:
            raise RuntimeError(
                f"expected at most one 'refactory.delivery_identity' entry point, "
                f"got {len(eps)}: {[ep.name for ep in eps]}"
            )
        if eps:
            ep = next(iter(eps))
            _delivery_identity = ep.load()
        else:
            _delivery_identity = None
    return _delivery_identity


def get_skip_receipt() -> Any | None:
    """Return the registered skip-receipt recorder, discovering it via entry points on first call."""
    global _skip_receipt
    if _skip_receipt is _UNSET:
        eps = importlib.metadata.entry_points(group='refactory.skip_receipt')
        if len(eps) > 1:
            raise RuntimeError(
                f"expected at most one 'refactory.skip_receipt' entry point, "
                f"got {len(eps)}: {[ep.name for ep in eps]}"
            )
        if eps:
            ep = next(iter(eps))
            _skip_receipt = ep.load()
        else:
            _skip_receipt = None
    return _skip_receipt


#: What a step an operator added is told of its session's tools (`with_tools`).
TOOLS_LINE = 'The tools of this session: {tools}. It has no others.'


def with_tools(prompt: str, tools: Sequence[str]) -> str:
    """``prompt`` ending with the tools its session has (`TOOLS_LINE`), unless a step's
    prompt it quotes (`validate.QUOTED`) names each of them already, as `` `Bash` ``."""
    from refactory_dsh.nn.validate import QUOTED

    names = [f'`{tool}`' for tool in tools]
    if not names or any(all(name in quote for name in names) for quote in QUOTED.findall(prompt)):
        return prompt
    return f"{prompt.rstrip()}\n\n{TOOLS_LINE.format(tools=', '.join(names))}"


def _execution_contract(workdir: Path, node: str, prompt: str, reads: list[str],
                        writes: list[str], model_context: dict[str, Any] | None,
                        *, set_aside: dict[str, str] | None = None,
                        workspace: dict[str, Any] | None = None,
                        tool_policy: str = "") -> tuple[str, dict[str, Any]]:
    """Orient one node without making its worker discover the delivery protocol.

    A node that works in a workspace (``workspace``, `workspace.Workspace.describe`) is
    told where it is and how its work leaves it: its diff becomes the answer file, or its
    outputs are copied out of it. Its outputs are listed in the workspace, since that is
    where it writes them; the run directory is outside what its tools may change.

    When ``tool_policy`` is ``"none"`` or ``"refused"``, the execution contract is
    suppressed entirely: the node's model has no tools, or has every tool that could
    write refused, so the contract's file-writing instructions would be noise. The raw
    reply is delivered by the runtime.

    A sealed Claude Code step (`workspace.sealed_backend`) gets no contract either: its
    prompt alone says what to do and which files to leave (a harness's own workspace
    contract, sent as that harness sends it), its reply is captured as its first output,
    and the files it leaves are collected under its other outputs' names
    (`workspace.collect`); a second contract would change the prompt it was given. One an
    operator added has no harness that wrote its prompt: it is told its tools (`with_tools`).
    """
    if no_effect(tool_policy) or ((workspace or {}).get('sealed')
                                  and (workspace or {}).get('backend') == 'claude_code'):
        if (workspace or {}).get('added'):
            prompt = with_tools(prompt, workspace.get('tools') or ())
        return (prompt, {})
    context = model_context or {}
    # Absolute path to refactory's own Python, for nested dispatch (worker_node,
    # sandboxed validation). This is NOT the target's interpreter.
    python = str(Path(context['python_bin']) / 'python') if context.get('python_bin') else sys.executable
    # Capture the real import root before any rebase (dm-159 correction 4.2).
    real_refactory_source = str(Path(__file__).resolve().parent)
    execution = {
        'node': node, 'workdir': str(workdir),
        # In name order on both runtimes: the lowered graph keeps a node's reads as a set,
        # and the gate's review scope is fingerprinted over them sorted (`Ledger.review`).
        'inputs': [str((workdir / name).resolve()) for name in sorted(reads)],
        'outputs': [str(_path(workdir, name)) for name in writes],
        'python': python, 'refactory_source': real_refactory_source,
    }
    if workspace is not None:
        place = Path(workspace['path'])
        execution['workspace'] = dict(workspace)
        if workspace.get('collect') == 'diff':
            # The answer is derived from the diff; the rest are the final response.
            execution['outputs'] = []
            execution['derived'] = {writes[0]: 'the workspace\'s diff', **{
                name: 'your final response' for name in writes[1:]}} if writes else {}
        else:
            execution['outputs'] = [str(place / name) for name in writes]
        if workspace.get('sealed'):
            # Its reads were copied in, and nothing outside the workspace is readable.
            execution['inputs'] = [str(place / name) for name in sorted(reads)]
            for key in ('workdir', 'python', 'refactory_source'):
                execution.pop(key, None)
    if context.get('runtime_root') and not (workspace or {}).get('sealed'):
        execution['runtime_root'] = str(context['runtime_root'])

    # Rebase paths when the target IS the driver checkout (dm-159).
    ws = get_worktree_state()
    wt_found = ws.recorded(workdir) if ws else None
    if wt_found is not None:
        target_root = Path(wt_found.target)
        worktree_path = Path(wt_found.path)
        src = Path(execution['refactory_source'])
        if src.is_relative_to(target_root):
            execution['refactory_source'] = str(worktree_path / src.relative_to(target_root))
        if 'runtime_root' in execution:
            rt = Path(execution['runtime_root'])
            if rt.is_relative_to(target_root):
                execution['runtime_root'] = str(worktree_path / rt.relative_to(target_root))
    di = get_delivery_identity()
    if di is None and node in REVIEWERS and (workdir / EVIDENCE).exists():
        raise RuntimeError(
            "the delivery-identity entry point is not installed but this node "
            "needs authoring evidence; re-run `uv sync` or `./install.sh`"
        )
    if node in REVIEWERS:
        authoring = di(workdir) if di else None
        if authoring is not None:
            execution['authoring'] = authoring
    if set_aside:
        execution['set_aside'] = set_aside
    # A repeated view may already contain our block. Replace only that block;
    # the task and the current steering ledger remain intact.
    start = prompt.find(CONTRACT_START)
    end = prompt.find(CONTRACT_END, start)
    if start >= 0 and end >= start:
        suffix = prompt[end + len(CONTRACT_END):]
        if start == 0 and suffix.startswith('\n\n'):
            suffix = suffix[2:]
        prompt = prompt[:start] + suffix
    instructions = (
        'Execute this workflow node only. The paths below are exact; relative task paths use workdir. '
        'Use the supplied task, API and reference source first; inspect additional code when needed for this task. '
        'The runtime owns delivery receipts and advancing the graph. Its graphs, worker specs, delivery history '
        'and adjacent run reports are not completion instructions; inspect them only if this task explicitly needs them. '
        'Perform the checks required by the current task. After delivering the required outputs, return immediately '
        'with a brief completion response; do not execute later workflow stages or wait for a receipt. '
        'Do not duplicate a file artifact in the final response.'
    )
    if not (workspace is not None and workspace.get('collect') == 'diff'):
        # A node whose answer is its workspace's diff declares no output for it to write.
        instructions += ' If no output file is declared, return the requested result.'
    if set_aside:
        instructions += (
            ' This step\'s previous outputs were moved to the paths listed in set_aside.'
            ' Read them there when the task revises earlier work, and write each output afresh at its declared path.'
        )
    if workspace is not None:
        instructions += _workspace_instructions(workspace, writes)
    # Worktree-aware contract instructions (dm-159).
    if (workspace or {}).get('sealed'):
        pass  # It sees its workspace only; the run's worktree is outside what it can read.
    elif wt_found is not None and workspace is not None:
        # A workspace node reads, changes and runs the repository in its workspace,
        # never in the run's worktree or the target.
        instructions += (
            f' The run\'s worktree at {wt_found.path} holds the attempts as committed;'
            f' do not change it, and never change the target at {wt_found.target}.'
            ' The python above is for nested dispatch only.'
            f' It imports refactory from {real_refactory_source}, not from your workspace.'
        )
    elif wt_found is not None:
        tg_baseline = target_guard._read(workdir)
        is_output_only = tg_baseline is not None and node in tg_baseline.get('output_only', ())
        instructions += (
            f' Read the repository in the worktree at {wt_found.path},'
            f' and give paths relative to it.'
            f' Write only the paths in `outputs` below, in the run directory.'
            f' Never change the target at {wt_found.target}.'
        )
        if is_output_only:
            instructions += ' Do not change the worktree.'
        # In-worktree wrapper (invocations.WRAPPER).
        from refactory_dsh.invocations import WRAPPER
        wrapper_path = Path(workdir) / WRAPPER
        if wrapper_path.exists():
            instructions += (
                f' Run repository commands only through {wrapper_path}.'
            )
        # Python interpreter warning — name the real import root (dm-159 correction 4.2).
        instructions += (
            ' The python above is for nested dispatch only.'
            f' It imports refactory from {real_refactory_source},'
            ' so a refactory tool run with it writes there from any directory,'
            ' and such a write is refused.'
        )
        if is_output_only:
            instructions += (
                " Do not run generators; the run's generate and check steps do."
            )
    block = f'{CONTRACT_START}\n{instructions}\n{json.dumps(execution, indent=2)}\n{CONTRACT_END}'
    return f'{block}\n\n{prompt}', execution


def _workspace_instructions(workspace: dict[str, Any], writes: list[str]) -> str:
    """What a workspace node is told about where it works and how its work is taken."""
    place = workspace['path']
    kind = workspace.get('kind')
    if kind == 'clone':
        where = (f' Your workspace is {place}: a clone of the run\'s worktree at its '
                 f'{"base" if workspace.get("of") == "base" else "last attempt"}, with its'
                 ' dependencies installed and its setup and generate commands run.'
                 ' Read, change and run the repository there (its own virtual environment and'
                 ' package binaries come first on PATH), and give paths relative to it.')
    elif workspace.get('sealed'):
        where = (f' Your workspace is {place}, a new folder holding copies of your inputs: work and'
                 ' run commands there, and give paths relative to it. Nothing outside it can be'
                 ' read or changed, and there is no network.')
    else:
        where = (f' Your workspace is {place}, a new empty folder: work and run commands there,'
                 ' and give paths relative to it.')
    sandbox = str(workspace.get('sandbox') or '')
    if sandbox.startswith('workspace-write'):
        where += ' Your tools may change files only there and in the temporary directory.'
    if workspace.get('problems'):
        where += (' Preparing it reported a problem (listed under workspace.problems below); the check'
                  ' runs the same steps, so fix it there if your change caused it.')
    if workspace.get('normalised'):
        where += (' Your last answer changed the line endings or the blank lines at the ends of'
                  f' {", ".join(workspace["normalised"])}: an emission carries each file with LF line'
                  ' endings and one final newline, and the attempt holds them that way.')
    if workspace.get('prepared_edits'):
        where += (' You changed files the run\'s generate command builds:'
                  f' {", ".join(workspace["prepared_edits"])}. They were left out of the emission,'
                  ' because that command rebuilds them: change the sources they are built from.'
                  ' You may run the generate command to test with fresh output; what it writes is'
                  ' not carried.')
    if workspace.get('collect') == 'diff' and writes:
        taken = (f' When you are done, stop: the workspace\'s diff is your answer. The runtime writes'
                 f' {writes[0]} from it, so do not write {writes[0]} yourself, and leave in the'
                 ' workspace only the change you mean: every file you add, change or delete there is'
                 ' part of it, except its .refactory folder, environments (.venv, node_modules) and tool'
                 ' caches (__pycache__ and the like). Text files only:'
                 ' a binary file, a symlink or a file-mode change is refused.')
        if len(writes) > 1:
            taken += f' Your final response is saved as {", ".join(writes[1:])}.'
    else:
        taken = (' Write each output at its path relative to your workspace (listed in `outputs`);'
                 ' the runtime copies it to the run directory when you stop.')
    return where + taken


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_RUN_DIR_SKIP = frozenset({'.refactory', '.venv', 'node_modules', '__pycache__'})


def _run_dir_files(workdir: Path) -> set[str]:
    """Top-level *files* in the run directory, excluding infrastructure."""
    try:
        return {entry.name for entry in Path(workdir).iterdir()
                if entry.is_file() and entry.name not in _RUN_DIR_SKIP}
    except OSError:
        return set()


def _declared_top_names(writes: list[str]) -> set[str]:
    """The top-level name each declared write falls under."""
    return {Path(name).parts[0] for name in writes if name}


def _all_graph_declared_tops(workdir: Path, *, exclude_node: str) -> set[str]:
    """Top-level names declared as writes by any node other than *exclude_node*.

    Prevents files a concurrent node writes (e.g. check receipts) from being
    blamed on the agent whose delivery is being processed.
    """
    from refactory_dsh.lowering import read_declarations

    tops: set[str] = set()
    for node_id, decl in read_declarations(workdir).items():
        if node_id == exclude_node:
            continue
        for name in decl.get('writes') or ():
            if name:
                tops.add(Path(name).parts[0])
    return tops


def _path(workdir: Path, name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'agent output {name!r} must be relative to its run directory')
    path = workdir / relative
    if not path.resolve().is_relative_to(workdir.resolve()):
        raise ValueError(f'agent output {name!r} resolves outside its run directory')
    return path


def _fingerprint(workdir: Path, name: str) -> dict[str, Any] | None:
    path = _path(workdir, name)
    if not path.exists():
        return None
    if path.is_dir():
        # Delivery's own audit writes cannot make a declared directory look new.
        files = [p for p in sorted(path.rglob('*')) if p.is_file()
                 and not p.is_relative_to(workdir / ROOT)]
        return {'kind': 'directory', 'inode': path.stat().st_ino, 'files': {
            str(p.relative_to(path)): _fingerprint(workdir, str(p.relative_to(workdir)))
            for p in files
        }}
    stat = path.stat()
    return {'kind': 'file', 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns,
            'inode': stat.st_ino}


def _make_writable(path: Path) -> None:
    """Best effort: give the owner write permission on ``path`` and everything in it.

    A mode that made its output read-only (or copied a read-only tree) must not crash the
    runner when the output is moved aside. Symlinks are never followed."""
    import stat

    def writable(target: Path) -> None:
        try:
            if target.is_symlink():
                return
            mode = os.lstat(target).st_mode
            os.chmod(target, stat.S_IMODE(mode) | stat.S_IWUSR)
        except OSError:
            pass

    try:
        if path.is_dir() and not path.is_symlink():
            for dirpath, dirnames, filenames in os.walk(path):
                writable(Path(dirpath))
                for name in [*dirnames, *filenames]:
                    writable(Path(dirpath) / name)
        else:
            writable(path)
    except OSError:
        pass


def _set_aside(workdir: Path, record: dict[str, Any], names: list[str],
               subfolder: str = 'refused') -> str | None:
    """Move an attempt's outputs out of the run, kept beside its receipt.

    Left in place, a refused output is what the redo's worker finds, and it answers that
    the file is already right rather than writing it afresh. On the CEO's route the redo
    is judged against the snapshot from before the refused attempt, where that same file
    would count as newly delivered.

    *subfolder* selects the archive directory under the receipt: ``refused`` for
    target-guard refusals, ``previous`` for outputs set aside before a re-dispatch.
    """
    if not names:
        return None
    parent = workdir / ROOT / record['id'] / subfolder
    archive = parent / str(sum(1 for _ in parent.glob('*')))
    moved: list[Path] = []
    for name in sorted(names, key=lambda value: len(Path(value).parts)):
        relative = Path(name)
        if any(parent in relative.parents for parent in moved):
            continue
        destination = archive / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        source = _path(workdir, name)
        _make_writable(source)
        source.rename(destination)
        moved.append(relative)
    return str(archive.relative_to(workdir))


def _set_aside_stale_outputs(workdir: Path, node: str, reads: list[str],
                              writes: list[str]) -> dict[str, str] | None:
    """Move a previous attempt's surviving write-only outputs before a new dispatch.

    On re-dispatch — after a materialise refusal, a failed check, a CEO redo or
    a rerun — each declared output that is write-only (not also read) and still
    exists on disk is moved under the latest receipt's .refactory/agent-delivery/
    folder, so the worker writes each one fresh.  An output the node also reads
    stays in place (it must be read before writing anyway).  An output with no
    receipt from this node is left alone (some other step wrote it).
    """
    write_only = [w for w in writes if w not in reads]
    if not write_only:
        return None
    # Find the latest receipt for this node (the one whose outputs we are moving).
    latest: dict[str, Any] | None = None
    for receipt_path in sorted((workdir / ROOT).glob('*/receipt.json')):
        try:
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('node') != node:
                continue
            if receipt.get('status') not in ('delivered', 'failed', 'superseded'):
                continue
            if latest is None or receipt.get('started', '') >= latest.get('started', ''):
                latest = receipt
        except (OSError, ValueError, KeyError):
            continue
    if latest is None:
        return None
    to_move = [name for name in write_only if _path(workdir, name).exists()]
    if not to_move:
        return None
    archive = _set_aside(workdir, latest, to_move, subfolder='previous')
    if archive is None:
        return None
    # Absolute, like the contract's inputs and outputs.
    return {name: str(workdir / archive / name) for name in to_move}


def _keep_earlier_visit(workdir: Path, node: str, writes: Sequence[str],
                        set_aside: Mapping[str, str] | None) -> str | None:
    """Keep what a step's previous visit said where an item's record is read: its reply
    (its first write) and its session log, which this visit replaces, copied to
    ``<node>/visit-<n>/`` in the item's pass folder (``n`` counts the step's visits from
    1; the latest visit's are where they always were). The reply and a declared session
    log are taken from where they were just set aside (``set_aside``,
    :func:`_set_aside_stale_outputs`); a session log the platform kept for a step that
    declares none (`workspace.own_session_log`) is moved. Returns the folder, or None
    when there was nothing to keep. Only inside a data pass."""
    from refactory_dsh.items import PASS_MARKER
    from refactory_dsh.workspace import SEALED_SESSION, is_session_log, own_session_log

    if not writes or not (workdir / PASS_MARKER).exists() \
            or not re.fullmatch(r'[A-Za-z0-9_.-]+', node) or node.strip('.') == '':
        return None
    keep: list[tuple[Path, str, bool]] = []
    for index, name in enumerate(writes):
        if (index == 0 or is_session_log(name)) and name in (set_aside or {}):
            keep.append((Path(set_aside[name]), SEALED_SESSION if is_session_log(name)
                         else Path(name).name, False))
    own = own_session_log(node, writes)
    if own is not None and (workdir / own).is_file() and not (workdir / own).is_symlink():
        keep.append((workdir / own, SEALED_SESSION, True))
    keep = [(source, name, move) for source, name, move in keep if source.is_file()]
    if not keep:
        return None
    number = 1 + sum(1 for _ in (workdir / node).glob('visit-*'))
    folder = workdir / node / f'visit-{number}'
    folder.mkdir(parents=True, exist_ok=True)
    for source, name, move in keep:
        if move:
            source.rename(folder / name)
        else:
            shutil.copyfile(source, folder / name)
    return str(folder.relative_to(workdir))


def _attempt_failed(workdir: Path, record: dict[str, Any]) -> bool:
    """Whether a finish for this pending delivery already ran and refused it."""
    try:
        return json.loads((workdir / record['receipt']).read_text()).get('status') == 'failed'
    except (OSError, ValueError, KeyError):
        return False


def _pending(workdir: Path, node: str) -> Path:
    return workdir / ROOT / 'pending' / (hashlib.sha256(node.encode()).hexdigest() + '.json')


def _watch_checkouts(workdir: Path, node: str, owner_pid: int | None = None) -> dict[str, Any]:
    """Snapshot refactory's own checkouts that are not the run's target (dm-164).

    Found from the directory this module, and so the contract's Python, imports
    refactory from -- the contract's ``refactory_source`` -- and from the run's record.
    """
    return target_guard.watch_checkouts(workdir, target_guard.checkouts(workdir, Path(__file__).resolve().parent),
                                        node=node, owner_pid=owner_pid)


def _save_checkout_baselines(directory: Path, checkouts: dict[str, Any] | None) -> None:
    """Keep each watched checkout's uncommitted bytes for a lossless restore; a redo's replace the last."""
    if (directory / 'checkouts').exists():
        (directory / 'checkouts').rename(directory / f'checkouts-{uuid.uuid4().hex[:8]}')
    for path, snapshot in (checkouts or {}).items():
        if snapshot.get('changes'):
            unsaved = target_guard.save_baseline(Path(path), snapshot['changes'],
                                                 target_guard.checkout_baseline(directory, path))
            if unsaved:
                # A refusal leaves these where they are (`restore_target`), so say so now.
                target_guard.warn(f"refactory's own checkout {path} has uncommitted files whose bytes could "
                                  f"not be kept, so they cannot be put back if this node changes them: "
                                  f"{target_guard._named(unsaved)}")


def begin(workdir: Path, node: str, prompt: str, writes: list[str], *, reuse: bool = False,
          reads: list[str] | None = None, model_context: dict[str, Any] | None = None,
          workspace: dict[str, Any] | None = None,
          tool_policy: str = "", owner_pid: int | None = None,
          earlier: Sequence[str] = ()) -> dict[str, Any]:
    """Snapshot outputs and supply the current ledger before dispatching one agent.

    ``earlier`` names the files of its previous visit the node is given again
    (:func:`earlier_outputs`): what each holds is noted beside the snapshot, so the
    receipt says which of them this visit left as it was (``unchanged_since``).

    ``owner_pid`` names the process that runs the node, which owns its watches of
    refactory's checkouts (`target_guard._owner`): this process when None.

    DSH can report the same due node repeatedly; reuse keeps its original output
    snapshot until completion rather than mistaking an in-flight write for old data.
    A changed prompt or live ledger is supplied afresh and archived in the context
    history. A DSH view records context supplied to the CEO, not proof of forwarding.
    """
    from refactory_dsh.steering import Ledger, parse_entries, prompt_with_ledger, reads_run_dir

    tool_policy = check_tool_policy(tool_policy)
    if no_effect(tool_policy) and len(writes) != 1:
        raise ValueError("a no-tools node must declare exactly one reply output")
    workdir = Path(workdir).resolve()
    if no_effect(tool_policy) and reads:
        inputs = []
        for name in reads:
            path = _path(workdir, name)
            if not path.is_file():
                raise ValueError(f"no-tools input is not a readable file: {name}")
            try:
                text = path.read_text()
            except UnicodeDecodeError:
                # A step without tools sees its reads only as the text inlined here, and
                # a binary file has none (a figure); it is told the file is there.
                text = (f"(a binary file of {path.stat().st_size} bytes; a step without "
                        "tools is shown text files only)")
            inputs.append(f"### {name}\n{text}")
        prompt += "\n\n## Declared inputs\n\n" + "\n\n".join(inputs)
    ws = get_worktree_state()
    if ws is None and (workdir / WORKTREE_RECORD).exists():
        raise RuntimeError(
            "the worktree record exists but no worktree-state entry point is installed; "
            "re-run `uv sync` or `./install.sh`"
        )
    pending = _pending(workdir, node)
    previous = None
    if reuse and pending.exists():
        previous = json.loads(pending.read_text())
        if previous['writes'] != writes:
            raise ValueError(f'agent {node!r} output declarations changed during delivery')
        # The process that opened this record's watches may be gone; this one carries the
        # node on, so the watches are its now (a gone owner's watch reads as closed).
        target_guard.claim_watches(previous.get('checkouts'), owner_pid=owner_pid)
        if ((previous.get('target') is not None or previous.get('checkouts'))
                and _attempt_failed(workdir, previous)):
            # A refused attempt keeps its record for the retry. Judging the retry against
            # the snapshot from before the first attempt would refuse it for changes the
            # person already saw, and chose to keep, every time.
            previous['target'] = target_guard.watch(workdir, node)
            rewatched = previous['target']
            if rewatched is not None and rewatched.get('changes') and (rewatched.get('also') or 'also' not in rewatched):
                baseline_dir = workdir / ROOT / previous['id'] / 'target-baseline'
                if baseline_dir.exists():
                    baseline_dir.rename(baseline_dir.with_name(f"target-baseline-{uuid.uuid4().hex[:8]}"))
                target_guard.save_baseline(Path(rewatched['root']), rewatched['changes'], baseline_dir)
            previous['checkouts'] = _watch_checkouts(workdir, node, owner_pid)
            _save_checkout_baselines(workdir / ROOT / previous['id'], previous['checkouts'])
            pending.write_text(json.dumps(previous, indent=2) + '\n')
    ledger = Ledger(workdir)
    ledger_text = ledger.path.read_text() if ledger.exists() else ""
    entries = parse_entries(ledger_text)
    from refactory_dsh.run_preparation import saved_run_config
    if saved_run_config(workdir).get("omit_steering"):
        annotated = prompt
    else:
        annotated = prompt_with_ledger(prompt, ledger, entries=entries,
                                       tools=reads_run_dir(tool_policy, bool((workspace or {}).get('sealed'))))
    # Before anything is set aside: what the files it is given again hold.
    restored = (previous.get('restored') if previous is not None
                else _restored(workdir, node, earlier)) or {}
    set_aside = _set_aside_stale_outputs(workdir, node, reads or [], writes) if previous is None else None
    if previous is None and (no_effect(tool_policy) or (workspace or {}).get('sealed')):
        # A step whose first write is its reply: what its previous visit said stays
        # readable beside the item's files.
        try:
            kept_at = _keep_earlier_visit(workdir, node, writes, set_aside)
            if kept_at:
                # Said on the receipt of the visit they are of, for `items.agent_visits`.
                last, folder = finished_receipts(workdir, node)[-1]
                (folder / 'receipt.json').write_text(
                    json.dumps({**last, 'kept_at': kept_at}, indent=2) + '\n')
        except (OSError, IndexError):  # the item's evidence, never its outcome
            pass
    annotated, execution = _execution_contract(workdir, node, annotated, reads or [], writes, model_context,
                                               set_aside=set_aside, workspace=workspace,
                                               tool_policy=tool_policy)
    if previous is not None and previous['prompt'] == annotated:
        return previous
    before = previous['before'] if previous is not None else {name: _fingerprint(workdir, name) for name in writes}
    # Taken here because every route dispatches through this bracket (walker, worker
    # bridge, CEO subagent), so a change any agent node of a worktree run makes to
    # the target is attributed to that node alone, not to whatever ran since
    # prepare (#319, dm-159).
    target = previous.get('target') if previous is not None else target_guard.watch(workdir, node)
    # Refactory's own checkout, when it is not the target: every agent node, any route (dm-164).
    checkouts = previous.get('checkouts') if previous is not None else _watch_checkouts(workdir, node, owner_pid)
    identifier = previous['id'] if previous is not None else uuid.uuid4().hex
    directory = workdir / ROOT / identifier
    directory.mkdir(parents=True, exist_ok=True)
    # Save pre-node target bytes for lossless restore (dm-159).
    # Only a snapshot taken just now is saved: a reused in-flight dispatch keeps its
    # pre-node copies, which the agent may already have changed in the target.
    if (previous is None and target is not None and target.get('changes')
            and (target.get('also') or 'also' not in target)):
        baseline_dir = directory / 'target-baseline'
        target_guard.save_baseline(Path(target['root']), target['changes'], baseline_dir)
    if previous is None:
        _save_checkout_baselines(directory, checkouts)
    contexts = list(previous.get('contexts', [])) if previous is not None else []
    context = {'at': _now(), 'entries': entries, 'execution': execution,
               'prompt': str(ROOT / identifier / f'context-{len(contexts)}.prompt.txt'),
               'ledger': str(ROOT / identifier / f'context-{len(contexts)}.ledger.md')}
    (workdir / context['prompt']).write_text(annotated)
    (workdir / context['ledger']).write_text(ledger_text)
    contexts.append(context)
    (directory / 'prompt.txt').write_text(annotated)
    if ledger_text:
        (directory / 'ledger.md').write_text(ledger_text)
    prompt_hash = hashlib.sha256(annotated.encode()).hexdigest()
    from refactory_dsh.workspace import optional_writes
    optional = list(optional_writes(workspace, writes))
    run_dir_before = previous.get('run_dir_files') if previous is not None else sorted(_run_dir_files(workdir))
    record = {'id': identifier, 'node': node,
              'started': previous['started'] if previous is not None else context['at'], 'writes': writes,
              **({'optional': optional} if optional else {}),
              'before': before, 'run_dir_files': run_dir_before,
              **({'restored': restored} if restored else {}),
              'prompt': annotated, 'entries': entries, 'contexts': contexts,
              'execution': execution, 'target': target, 'checkouts': checkouts, 'prompt_hash': prompt_hash,
              'receipt': str(ROOT / identifier / 'receipt.json')}
    (directory / 'receipt.json').write_text(json.dumps({
        **{key: value for key, value in record.items() if key not in ('prompt', 'target', 'checkouts')},
        'status': 'pending', 'artifacts': before,
    }, indent=2) + '\n')
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(json.dumps(record, indent=2) + '\n')
    return record


def finish(workdir: Path, node: str, *, final_response: str | None = None,
           capture_final: bool = False,
           sent_prompt_hash: str | None = None,
           sent_prompt: str | None = None,
           unresolved_keys: list[str] | None = None) -> dict[str, Any]:
    """Preserve fresh tool-written files; capture final text only as the fallback.

    Every required output must be newly delivered, including unchanged bytes that
    were actually rewritten (stat metadata changes). Pre-existing untouched files
    cannot establish success. No model text is stripped or reformatted.
    """
    workdir = Path(workdir).resolve()
    ws = get_worktree_state()
    if ws is None and (workdir / WORKTREE_RECORD).exists():
        raise RuntimeError(
            "the worktree record exists but no worktree-state entry point is installed; "
            "re-run `uv sync` or `./install.sh`"
        )
    pending = _pending(workdir, node)
    if not pending.exists():
        raise ValueError(f'agent {node!r} was not dispatched; no delivery snapshot exists')
    record = json.loads(pending.read_text())
    directory = workdir / ROOT / record['id']
    if final_response is not None:
        (directory / 'final-response.txt').write_text(final_response)
    writes = record['writes']
    after = {name: _fingerprint(workdir, name) for name in writes}
    fresh = {name for name in writes if after[name] is not None and after[name] != record['before'][name]}
    # A file of its previous visit it was given again and left as it was: delivered (the
    # gate that sent it back may have been wrong), and said to be unchanged since then.
    unchanged = {name: held['since'] for name, held in (record.get('restored') or {}).items()
                 if (after.get(name) or {}).get('sha256') == held['sha256']}
    captured = None
    if capture_final and writes and writes[0] not in fresh and final_response is not None:
        first = _path(workdir, writes[0])
        if first.is_dir():
            raise ValueError(f'agent {node!r} returned text for directory output {writes[0]!r}')
        first.parent.mkdir(parents=True, exist_ok=True)
        first.write_text(final_response)
        captured = writes[0]
        after[captured] = _fingerprint(workdir, captured)
        fresh.add(captured)
    # A file a sealed Claude Code step may leave in its workspace and did not is absent,
    # not missing (`workspace.optional_writes`); its first write, the reply, never is.
    optional = set(record.get('optional') or ())
    missing = [name for name in writes if name not in fresh
               and not (name in optional and after[name] is None)]
    fail_changes, warn_changes = target_guard.strayed(
        workdir, record.get('target'))
    # Refactory's own checkout, where it is not the target, is refused for every agent
    # node, a run with or without a worktree alike; `target_guard.CHECKOUT_POLICY` says
    # what happens to its files (dm-164).
    checkout_changes = target_guard.strayed_checkouts(workdir, record.get('checkouts'))
    # A launcher checkout that is also refactory's is refused below, not only warned about.
    warn_changes = [change for change in warn_changes
                    if not any(change.startswith(f"in {path}, ") for path in checkout_changes)]
    set_aside = (_set_aside(workdir, record,
                            [name for name in writes if name in fresh])
                 if fail_changes or checkout_changes else None)
    # Restore the target losslessly on refusal (dm-159).
    restored_info = None
    wt_path = None
    target_before = record.get('target')
    if fail_changes and target_before is not None and (target_before.get('also') or 'also' not in target_before):
        # A worktree run only (a target-only snapshot, or an output-only one with `also`):
        # a run without a worktree is refused exactly as before dm-159.
        if target_before.get('also'):
            wt_path = next(iter(target_before['also']), None)
        else:
            ws_ref = get_worktree_state()
            wt_found_ref = ws_ref.recorded(workdir) if ws_ref else None
            if wt_found_ref is not None:
                wt_path = wt_found_ref.path
        delivery_dir = workdir / ROOT / record['id']
        baseline_dir = delivery_dir / 'target-baseline'
        restored_info = target_guard.restore_target(
            Path(target_before['root']), target_before,
            baseline_dir, workdir)
    checkouts_settled = {path: target_guard.settle_checkout(path, record['checkouts'][path], directory, workdir,
                                                             node=record['node'])
                         for path in checkout_changes}
    all_changes = fail_changes + warn_changes
    receipt = {key: value for key, value in record.items() if key not in ('prompt', 'target', 'checkouts')}
    receipt['prompt_hash'] = record.get('prompt_hash')
    receipt['prompt_path'] = str(ROOT / record['id'] / 'prompt.txt')
    if sent_prompt_hash is not None:
        receipt['sent_prompt_hash'] = sent_prompt_hash
    if sent_prompt is not None:
        sent_path = directory / 'sent-prompt.txt'
        sent_path.write_text(sent_prompt)
        receipt['sent_prompt_path'] = str(ROOT / record['id'] / 'sent-prompt.txt')
    if unresolved_keys:
        receipt['unresolved_keys'] = unresolved_keys
    receipt.update(finished=_now(), status='failed' if missing or fail_changes or checkout_changes else 'delivered',
                   delivery='context supplied; semantic compliance not verified',
                   artifacts=after, captured_final=captured,
                   final_response=str(ROOT / record['id'] / 'final-response.txt') if final_response is not None else None,
                   missing_or_unchanged=missing, **({'unchanged_since': unchanged} if unchanged else {}),
                   **({'target_changes': all_changes} if all_changes else {}),
                   **({'checkout_changes': checkout_changes} if checkout_changes else {}),
                   **({'set_aside': set_aside} if set_aside else {}))
    (directory / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    pending.unlink()
    if warn_changes:
        target_guard.warn(
            f"while agent {record['node']!r} ran, files outside its "
            f"worktree changed: {'; '.join(warn_changes)}. The run works "
            "in its own worktree, so these changes are not its result; "
            "check whether another session or person made them.")
    # Refused even when the declared output arrived: the output may be a summary of
    # edits that never pass through the step that writes the artifact.
    if fail_changes or checkout_changes:
        tg_bl = target_guard._read(workdir)
        reasons = []
        if fail_changes:
            is_oo = (restored_info is not None and tg_bl is not None
                     and record['node'] in tg_bl.get('output_only', ()))
            reasons.append(target_guard.refusal(
                record['node'], record['target']['root'],
                fail_changes, writes, set_aside=set_aside,
                worktree_path=wt_path, restored=restored_info,
                is_output_only=is_oo))
        if checkout_changes:
            reasons.append(target_guard.checkout_refusal(
                record['node'], (tg_bl or {}).get('root'), checkout_changes, checkouts_settled,
                set_aside=None if fail_changes else set_aside))
        raise ValueError(' '.join(reasons))
    if missing:
        raise ValueError(
            f'agent {record["node"]!r} did not deliver required outputs: '
            f'{", ".join(missing)} (missing or unchanged from before dispatch)')
    # Gap 16: detect undeclared writes in the run directory.
    run_dir_before = set(record.get('run_dir_files') or ())
    run_dir_after = _run_dir_files(workdir)
    declared_tops = _declared_top_names(writes)
    # Exclude files that are declared writes of any other node in the graph
    # (e.g. check receipts written concurrently by the check node).
    all_node_tops = _all_graph_declared_tops(workdir, exclude_node=record['node'])
    undeclared = sorted(run_dir_after - run_dir_before - declared_tops - all_node_tops)
    if undeclared:
        target_guard.warn(
            f"agent {record['node']!r} wrote undeclared files in the run "
            f"directory: {', '.join(undeclared)}. An agent's output belongs "
            "in its declared writes; files outside them are not part of the "
            "artifact and may be lost or collide with another node's.")
    # Check whether the git configuration or hooks the run's worktree shares
    # with its target changed during this step (#347).  Beside the existing
    # target-guard bracket.
    wt_found = ws.recorded(workdir) if ws else None
    shared = ws.shared_change(wt_found) if wt_found is not None else None
    if shared is not None:
        wt_msg = (f"the git configuration or hooks the run's worktree shares "
                  f"with {wt_found.target} changed during {node}"
                  f"{f' ({shared})' if shared else ''}; check them "
                  f"before your next commit there")
        if 'also' in (record.get('target') or {}):
            # Output-only node (full snapshot with also/warn_also tracking):
            # a shared-state change fails the step.
            raise ValueError(f"agent {node!r} changed shared git state: {wt_msg}")
        else:
            target_guard.warn(wt_msg)
    # Record the exchange for spine-path per-item records (F6).
    # The walker captures exchanges in-memory (executor._item_exchanges);
    # for the spine, agent_delivery is the only place that sees both the
    # prompt and the response, so it writes the sidecar that command_end
    # reads.  Only inside a data-node pass (CURRENT_ITEM exists).
    from refactory_dsh.nn.executor import CURRENT_ITEM
    if (workdir / CURRENT_ITEM).exists():
        prompt_text = record.get('prompt', '')
        response_text = final_response
        if response_text is None:
            # Read the first delivered artifact as the response.
            for name in writes:
                if name in fresh:
                    artifact = _path(workdir, name)
                    if artifact.is_file():
                        try:
                            response_text = artifact.read_text()
                        except (OSError, UnicodeDecodeError):
                            pass
                    break
        from refactory_dsh.items import record_exchange
        record_exchange(workdir, node, prompt_text, response_text or '')
    return receipt


def record_missing(workdir: Path, node: str, error: BaseException) -> str | None:
    """Record an optional branch's node as missing, where both runtimes look for it:
    ``reviews/<node>-missing.txt`` with the error, why it has no answer
    (`node_retry.record_spent`), and its pending delivery settled (dm-232). The walker's
    executor (`nn.fork._record_missing`), the worker (`worker_node.main`) and the bridge's
    refused ``begin`` (`main`) write the same. Returns why the delivery could not be
    settled, if it could not: the branch stays missing either way."""
    from refactory_dsh.node_retry import record_spent

    reviews = Path(workdir) / "reviews"
    reviews.mkdir(parents=True, exist_ok=True)
    (reviews / f"{node}-missing.txt").write_text(f"{type(error).__name__}: {error}\n")
    record_spent(Path(workdir), node, error)
    try:
        invalidate(Path(workdir), [node], f"optional branch missing: {error}")
    except Exception as settle_error:  # noqa: BLE001
        return f"{type(settle_error).__name__}: {settle_error}"
    return None


def invalidate(workdir: Path, nodes: list[str], reason: str) -> None:
    """Retire in-flight snapshots when an explicit skip or redo invalidates work."""
    for node in nodes:
        pending = _pending(workdir, node)
        if not pending.exists():
            continue
        record = json.loads(pending.read_text())
        receipt = workdir / ROOT / record['id'] / 'receipt.json'
        previous = json.loads(receipt.read_text())
        previous.update(status='superseded', finished=_now(), reason=reason)
        receipt.write_text(json.dumps(previous, indent=2) + '\n')
        # The node is over without a finish: its watches of refactory's checkouts end here.
        target_guard.close_watches(record.get('checkouts'), previous['finished'])
        pending.unlink()


def receipts_in(workdir: Path) -> dict[str, dict[str, Any]]:
    """Latest receipts, with a separate comparison to the current artifact state.

    A later deterministic node may legitimately enrich an agent's output. That is
    reported as a modification, not as proof that the earlier delivery failed.
    """
    workdir = Path(workdir)
    found: dict[str, dict[str, Any]] = {}
    for path in sorted((workdir / ROOT).glob('*/receipt.json')):
        try:
            receipt = json.loads(path.read_text())
            node = receipt['node']
            previous = found.get(node)
            if previous is not None and previous['started'] >= receipt['started']:
                continue
            current = {name: _fingerprint(workdir, name) for name in receipt['artifacts']}
            receipt['current_artifacts'] = current
            receipt['missing_now'] = [name for name, value in current.items() if value is None]
            receipt['current'] = current == receipt['artifacts']
            found[node] = receipt
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found


def _bridge_owner() -> int:
    """The process that runs a bridged node: the one the spine names, never this short-lived
    command (it exits when ``begin`` returns, while the node runs on). Unnamed, the owner
    is unknown and the watch falls to the backstop (`target_guard.WATCH_OPEN_S`)."""
    named = os.environ.get(target_guard.OWNER_ENV, "").strip()
    return int(named) if named.isdigit() and int(named) > 0 else target_guard.UNKNOWN_OWNER


def main() -> int:
    """JSON stdin protocol for the configured DSH dispatch/completion bridge."""
    try:
        request = json.load(sys.stdin)
        workdir = Path.cwd()
        if request['action'] == 'begin':
            import re as _re
            from refactory_dsh.run import _knobs, _read_facts
            from refactory_dsh.nn.executor import RunContext, render
            prompt = request['prompt']
            context = RunContext(workdir, knobs=_knobs(), facts=_read_facts(workdir))
            from refactory_dsh.run import declarations
            _decl = declarations(workdir, request['node'])
            context.fact_renames = dict(_decl.get("fact_renames") or {})
            context.knob_renames = dict(_decl.get("knob_renames") or {})
            # Re-fill feedback keys before rendering — a failure to re-derive
            # a declared key refuses the dispatch (dm-120).
            values = {**context.knobs_view(), **context.facts_view()}
            values, refilled_keys = fill_feedback(workdir, request['node'], values)
            if refilled_keys:
                _saved_fr = context.fact_renames
                _saved_kr = context.knob_renames
                context = RunContext(workdir, knobs=context.knobs, facts={**context.facts, **{k: values[k] for k in refilled_keys}})
                context.fact_renames = _saved_fr
                context.knob_renames = _saved_kr
            rendered = render(prompt, context)
            # Detect unresolved template keys from the template itself (not
            # substituted values).  Record as a warning, not a refusal: the
            # steering ledger folds the brief verbatim into every template,
            # so a brief containing {{word}} must not block begin (#347, C2).
            # Strip the STEERING_START…STEERING_END block before scanning so
            # keys inside the brief (folded in via the ledger) are not warned.
            from refactory_dsh.items import unfilled_slots, unfilled_slots_refusal
            unresolved = unfilled_slots(prompt, values, refilled_keys or ())
            # On a structure step's trial, a slot the proposal put into this prompt is
            # refused, as the walker refuses it (`items.STRICT_SLOTS`).
            refused_slots = unfilled_slots_refusal(workdir, request['node'], unresolved)
            if refused_slots:
                raise ValueError(refused_slots)
            try:
                result = begin(workdir, request['node'], rendered, request['writes'],
                               reuse=True, reads=request.get('reads'),
                               tool_policy=request.get('tool_policy', ''),
                               owner_pid=_bridge_owner())
            except Exception as refused:
                if not request.get('optional'):
                    raise
                # An optional fork branch refused before any model call (a map's run
                # with no element: its element file was never written) is missing, as
                # the walker and the worker record it; the spine completes it failed.
                unsettled = record_missing(workdir, request['node'], refused)
                if unsettled is not None:
                    print(f"refactory: run warning: could not settle the delivery marker "
                          f"of optional {request['node']}: {unsettled}", file=sys.stderr)
                print(json.dumps({'missing': True,
                                  'error': f'{type(refused).__name__}: {refused}'}))
                return 0
            # The bridge reads the prompt; the target snapshot is this module's own state.
            result = {key: value for key, value in result.items() if key != 'target'}
            if unresolved:
                result['unresolved_keys'] = unresolved
        elif request['action'] == 'finish':
            sent_prompt_hash = request.get('sent_prompt_hash')
            sent_prompt = request.get('sent_prompt')
            unresolved_keys = request.get('unresolved_keys')
            result = finish(workdir, request['node'],
                            sent_prompt_hash=sent_prompt_hash,
                            sent_prompt=sent_prompt,
                            unresolved_keys=unresolved_keys)
        elif request['action'] == 'invalidate':
            nodes = request['nodes']
            reason = request['reason']
            if (not isinstance(nodes, list)
                    or not all(isinstance(node, str) for node in nodes)
                    or not isinstance(reason, str) or not reason.strip()):
                raise ValueError('invalidate needs node ids and a non-empty reason')
            invalidate(workdir, nodes, reason)
            result = {'requested': nodes}
        elif request['action'] == 'reviewers':
            result = {'reviewers': list(REVIEWERS)}
        elif request['action'] == 'record-skip':
            recorder = get_skip_receipt()
            if recorder is None:
                raise RuntimeError(
                    "no 'refactory.skip_receipt' entry point is installed, so a person's "
                    "skip cannot be recorded; re-run `uv sync` in this checkout"
                )
            result = recorder(workdir, str(request.get('node', '')), request.get('provenance', {}))
        elif request['action'] == 'pending-prompt':
            node = request['node']
            pending = _pending(workdir, node)
            if pending.exists():
                record = json.loads(pending.read_text())
                result = {'prompt': record.get('prompt', '')}
            else:
                result = {'prompt': ''}
        else:
            raise ValueError('unknown agent delivery action')
        print(json.dumps(result))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'agent delivery: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
