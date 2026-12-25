"""Post-trial audit of structural proposals: pre-check rules, snapshot collection,
code re-run verification, and model audit prompt building for added steps.

One job: after a structural proposal passes its trial run on train items, check
what each added step actually did. Four pre-checks refuse bad steps
(``E-trial-audit``), and a model judge decides whether the step performed its
stated purpose (``E-trial-verdict``). The module is imported lazily by
``_trial_audit`` in `loop.evaluate`.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence


# ── pre-check rules ──────────────────────────────────────────────────────

TRIAL_AUDIT_CODE = "E-trial-audit"
TRIAL_VERDICT_CODE = "E-trial-verdict"


def check_step_errored(
    step_id: str, item_records: list[dict[str, Any]], *,
    smoke_errors: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Check if the added step errored on any trial item.

    Distinct from E-smoke: ``_smoke_refusal`` checks whether any item failed
    overall; this checks whether a *specific added step* errored (the item may
    pass while the step errors if the error is non-fatal).

    Checks three sources:
    1. ``smoke_errors`` — the ``pipeline_item_errors`` from ``_smoke_outcome``,
       which carry ``{"kind", "node", "count", "item", "first"}``.
    2. The item record's ``error_text`` mentioning the step (the ``<node>:
       <Error>: <message>`` format ``_error_origin`` uses).
    3. The item record's ``missing_steps`` dict listing steps that crashed and
       left no output.

    Returns a list of ``E-trial-audit`` reason strings, or an empty list.
    """
    reasons: list[str] = []
    # 1. Smoke errors that name this node
    for err in smoke_errors or ():
        if str(err.get("node", "")) == step_id:
            first = str(err.get("first", ""))[:300]
            item = str(err.get("item", "?"))
            reasons.append(
                f"{TRIAL_AUDIT_CODE}: added step {step_id!r} errored on "
                f"trial item {item!r}: {first}"
            )
    # 2. Item-level error_text mentioning the step node
    for rec in item_records:
        item_id = str(rec.get("id", "?"))
        error_text = str(rec.get("error_text") or "")
        if error_text and step_id in error_text:
            if not any(item_id in r for r in reasons):
                reasons.append(
                    f"{TRIAL_AUDIT_CODE}: added step {step_id!r} errored on "
                    f"trial item {item_id!r}: {error_text[:300]}"
                )
        # 3. missing_steps: a step that crashed left no output
        missing = rec.get("missing_steps") or {}
        if step_id in missing:
            info = missing[step_id]
            cause = str(info) if isinstance(info, str) else str(info.get("cause", "crashed"))
            if not any(item_id in r for r in reasons):
                reasons.append(
                    f"{TRIAL_AUDIT_CODE}: added step {step_id!r} errored on "
                    f"trial item {item_id!r}: {cause[:300]}"
                )
    return reasons


def check_output_missing_or_empty(
    step_id: str, writes: tuple[str, ...], pass_dirs: list[Path],
) -> list[str]:
    """Check that each declared write exists and is non-empty in every pass dir.

    Distinct from V20: V20 checks setting values statically at edit time; this
    checks runtime output files after the trial ran.

    Returns a list of ``E-trial-audit`` reason strings, or an empty list.
    """
    reasons: list[str] = []
    for pdir in pass_dirs:
        for name in writes:
            path = pdir / name
            if not path.exists():
                reasons.append(
                    f"{TRIAL_AUDIT_CODE}: added step {step_id!r}: declared "
                    f"output {name!r} missing in {pdir.name}"
                )
            elif path.stat().st_size == 0:
                reasons.append(
                    f"{TRIAL_AUDIT_CODE}: added step {step_id!r}: declared "
                    f"output {name!r} is empty in {pdir.name}"
                )
    return reasons


_TEMPLATE_SLOT = re.compile(r"\{\{[^}]+\}\}")


def check_template_slots(
    step_id: str, exchanges: list[dict[str, Any]],
) -> list[str]:
    """Check the rendered prompts in the step's exchanges for unfilled ``{{name}}``.

    Distinct from V20: V20 checks the knob's template text; this checks what the
    template engine actually emitted during the trial (a rendered prompt that
    still contains ``{{name}}`` means the template variable was not filled).

    Returns a list of ``E-trial-audit`` reason strings, or an empty list.
    """
    reasons: list[str] = []
    for entry in exchanges:
        if entry.get("node") != step_id:
            continue
        prompt = str(entry.get("prompt", ""))
        slots = _TEMPLATE_SLOT.findall(prompt)
        if slots:
            reasons.append(
                f"{TRIAL_AUDIT_CODE}: added step {step_id!r}: rendered prompt "
                f"contains unfilled template slots: {', '.join(slots)}"
            )
    return reasons


def check_not_exercised(
    step_id: str, item_records: list[dict[str, Any]], *,
    trigger_cannot_occur: bool = False,
) -> tuple[list[str], list[str]]:
    """Check if any trial item visited the added step.

    Returns ``(reasons, notes)``. If no item visited the step:
    - ``trigger_cannot_occur`` True → refuse with ``E-trial-audit``
    - ``trigger_cannot_occur`` False → pass with a note

    The ``trigger_cannot_occur`` flag is set by the caller based on static
    analysis of the step's incoming edges (a gate whose condition is statically
    unsatisfiable).
    """
    visited = any(
        visit.get("node") == step_id
        for rec in item_records
        for visit in rec.get("steps", [])
    )
    if visited:
        return [], []
    if trigger_cannot_occur:
        return (
            [f"{TRIAL_AUDIT_CODE}: added step {step_id!r} was not exercised by "
             f"any trial item and its trigger cannot occur"],
            [],
        )
    return (
        [],
        [f"not_exercised: step {step_id!r} was not visited by any trial item; "
         f"its trigger could occur on other items"],
    )


def trigger_unreachable(step_id: str, graph: Any) -> bool:
    """Conservative static check: whether a step's trigger can never fire.

    Currently checks whether the step has no incoming edges at all. A step with
    incoming edges whose conditions are unsatisfiable would need deeper analysis
    (not implemented; the heuristic is conservative).
    """
    in_edges = graph.in_edges(step_id) if hasattr(graph, "in_edges") else []
    return len(in_edges) == 0


# ── snapshot collection ──────────────────────────────────────────────────


def collect_snapshots(
    step_id: str,
    reads: tuple[str, ...],
    writes: tuple[str, ...],
    pass_dirs: list[Path],
    exchanges: list[dict[str, Any]],
    *,
    receiving_step_id: str | None = None,
) -> list[dict[str, Any]]:
    """Collect per-item snapshot data for the model audit.

    Returns a list of per-item dicts with file contents, exchanges, and
    the receiving step's full worker transcript session.

    ``receiving_step_id`` is the step after the added step in the pipeline;
    the brief says "give the audit … the receiving step's full session from
    the worker transcript (tool calls and errors)".
    """
    snapshots: list[dict[str, Any]] = []
    for pdir in pass_dirs:
        item_id = pdir.name
        input_files: dict[str, str] = {}
        for name in reads:
            path = pdir / name
            if path.is_file():
                try:
                    input_files[name] = path.read_text()[:8000]
                except (UnicodeDecodeError, OSError):
                    input_files[name] = "<binary or unreadable>"
        output_files: dict[str, str] = {}
        for name in writes:
            path = pdir / name
            if path.is_file():
                try:
                    output_files[name] = path.read_text()[:8000]
                except (UnicodeDecodeError, OSError):
                    output_files[name] = "<binary or unreadable>"

        step_exchanges = [
            {"prompt": e.get("prompt", ""), "response": e.get("response", "")}
            for e in exchanges if e.get("node") == step_id
        ]

        # Read the receiving step's worker transcript (the step AFTER the added
        # step), as the brief requires.
        transcript_excerpt = ""
        if receiving_step_id:
            transcript_excerpt = _read_transcript(pdir, receiving_step_id)

        snapshots.append({
            "item_id": item_id,
            "input_files": input_files,
            "output_files": output_files,
            "exchanges": step_exchanges,
            "transcript_excerpt": transcript_excerpt,
        })
    return snapshots


def _read_transcript(pass_dir: Path, node_id: str) -> str:
    """Read worker transcript excerpts for the given node from a pass directory."""
    transcript_dir = pass_dir / ".refactory" / "workers"
    if not transcript_dir.is_dir():
        return ""
    excerpts: list[str] = []
    for path in sorted(transcript_dir.glob("worker-*.transcript.jsonl")):
        try:
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(entry.get("node", "")) == node_id:
                    excerpts.append(line)
        except (OSError, UnicodeDecodeError):
            continue
    return "\n".join(excerpts[:50])  # cap to avoid huge prompts


# ── code re-run verification ─────────────────────────────────────────────


def rerun_code_step(
    step_id: str,
    node: Any,
    pass_dirs: list[Path],
    state: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Re-run an added code step on its snapshot inputs and compare.

    Returns ``(reasons, notes)``. A crash → ``E-trial-audit`` refusal. A
    mismatch → note (not refusal; brief says "verification only, no revise loop").
    """
    from refactory_dsh.optim.checks import _inputs
    from refactory_dsh import snippet

    reasons: list[str] = []
    notes: list[str] = []

    if not snippet.is_code_node(node):
        return reasons, notes

    ok, why = snippet.available()
    if not ok:
        notes.append(f"code re-run skipped for step {step_id!r}: {why}")
        return reasons, notes

    from refactory_dsh.nn.graph import Graph
    graph = Graph.from_state(state)
    labels = {eid: e.label for eid, e in graph.edges.items()} if hasattr(graph, "edges") else {}
    knobs = state.get("knobs") or {}
    code_spec = snippet.spec(node, labels, knobs)
    code = code_spec.get("code", "")
    if not code:
        notes.append(f"code re-run skipped for step {step_id!r}: no code found")
        return reasons, notes

    for pdir in pass_dirs:
        item_id = pdir.name
        inp, skip_reason = _inputs(node, pdir)
        if inp is None:
            notes.append(
                f"code re-run skipped for step {step_id!r} on item "
                f"{item_id!r}: {skip_reason}"
            )
            continue
        try:
            result = snippet.execute(code, inp)
        except Exception as exc:
            reasons.append(
                f"{TRIAL_AUDIT_CODE}: code re-run of step {step_id!r} "
                f"crashed on item {item_id!r}: {type(exc).__name__}: {exc}"
            )
            continue
        # Compare result files with actual output files
        for name in node.writes:
            actual_path = pdir / name
            if not actual_path.is_file():
                continue
            try:
                actual = actual_path.read_text()
            except (UnicodeDecodeError, OSError):
                continue
            rerun_content = ""
            if isinstance(result, dict):
                rerun_content = str(result.get(name, ""))
            if rerun_content and actual and rerun_content != actual:
                notes.append(
                    f"code re-run of step {step_id!r} produced different "
                    f"output on item {item_id!r} for file {name!r}"
                )
    return reasons, notes


# ── model audit prompt ───────────────────────────────────────────────────

#: The general audit prompt template. It describes what to check for any task
#: (did the step do what its definition says, given its inputs and outputs, and
#: did the receiving step use it), with no task-, benchmark- or file-format-
#: specific guidance. The only part that varies between audits is the inserted
#: evidence (snapshot contents, transcript excerpts).
AUDIT_PROMPT_TEMPLATE = """\
You are auditing a step that was added to a pipeline. Your job is to judge \
whether the added step performed its stated purpose on the trial items.

## The added step's definition

{step_definition}

## Evidence from the trial run

{evidence}

## Instructions

Based on the step's definition and the evidence above, answer:
1. Did the step produce the output its definition says it should?
2. Is the output meaningful and consistent with the step's stated purpose, \
given the inputs it received?
3. Did the receiving step (the step after it in the pipeline) have access to \
and could use this step's output?

Respond with exactly one of these verdicts on the first line:

VERDICT: passed
VERDICT: refused

If you answer "refused", you MUST cite specific evidence from the snapshots \
or transcript above that supports your refusal. Quote the exact file content, \
transcript line, or rendered prompt that shows the problem. A refusal without \
a specific quote from the evidence above is not valid.

After the verdict line, explain your reasoning briefly.
"""


def _format_step_definition(step_def: dict[str, Any]) -> str:
    """Format the step definition for the audit prompt."""
    step_lines = [
        f"- Step ID: {step_def.get('id', '?')}",
        f"- Kind: {step_def.get('kind', '?')}",
        f"- Reads: {step_def.get('reads', [])}",
        f"- Writes: {step_def.get('writes', [])}",
    ]
    if step_def.get("prompt_template"):
        step_lines.append(f"- Prompt template: {step_def['prompt_template'][:2000]}")
    if step_def.get("code"):
        step_lines.append(f"- Code:\n```\n{step_def['code'][:4000]}\n```")
    return "\n".join(step_lines)


def _format_evidence(snapshots: list[dict[str, Any]]) -> str:
    """Format the evidence section from snapshots."""
    evidence_parts: list[str] = []
    for snap in snapshots:
        item_lines = [f"### Trial item: {snap['item_id']}"]
        if snap.get("input_files"):
            item_lines.append("**Input files:**")
            for name, content in snap["input_files"].items():
                item_lines.append(f"  `{name}`:\n```\n{content[:4000]}\n```")
        if snap.get("output_files"):
            item_lines.append("**Output files:**")
            for name, content in snap["output_files"].items():
                item_lines.append(f"  `{name}`:\n```\n{content[:4000]}\n```")
        if snap.get("exchanges"):
            item_lines.append("**Exchanges (prompt → response):**")
            for ex in snap["exchanges"]:
                item_lines.append(
                    f"  Prompt: {str(ex.get('prompt', ''))[:2000]}\n"
                    f"  Response: {str(ex.get('response', ''))[:2000]}"
                )
        if snap.get("transcript_excerpt"):
            item_lines.append(
                f"**Worker transcript:**\n```\n{snap['transcript_excerpt'][:4000]}\n```"
            )
        evidence_parts.append("\n".join(item_lines))
    return "\n\n".join(evidence_parts) if evidence_parts else "(no evidence)"


def evidence_section(step_def: dict[str, Any], snapshots: list[dict[str, Any]]) -> str:
    """The evidence text for citation validation: the step definition and the
    formatted evidence (file snapshots, exchanges, transcripts), but NOT the
    template instructions. A model citing boilerplate instructions cannot
    satisfy ``_has_valid_citation``.
    """
    return _format_step_definition(step_def) + "\n\n" + _format_evidence(snapshots)


def audit_prompt(step_def: dict[str, Any], snapshots: list[dict[str, Any]]) -> str:
    """Build the model audit prompt from the step definition and snapshots."""
    return AUDIT_PROMPT_TEMPLATE.format(
        step_definition=_format_step_definition(step_def),
        evidence=_format_evidence(snapshots),
    )


# ── verdict parsing ──────────────────────────────────────────────────────

_VERDICT_RE = re.compile(r"^VERDICT:\s*(passed|refused)", re.MULTILINE | re.IGNORECASE)


def audit_verdict(
    response: str, evidence_text: str,
) -> tuple[str, str | None]:
    """Parse the model's response into a verdict.

    Returns ``(verdict, reason_or_none)`` where verdict is one of
    ``"passed"``, ``"refused"``, ``"inconclusive"``.

    A "refused" verdict must cite evidence from the audit's inputs: a refused
    verdict with no citation, or one that cites something not in what the audit
    was given, is recorded as inconclusive (passes with a note).
    """
    match = _VERDICT_RE.search(response)
    if not match:
        return "inconclusive", None

    verdict = match.group(1).lower()
    if verdict == "passed":
        return "passed", None

    # verdict == "refused": validate citation
    # The text after the verdict line is the reasoning
    after_verdict = response[match.end():]
    if not _has_valid_citation(after_verdict, evidence_text):
        return "inconclusive", None

    # Extract the reason (first meaningful line after VERDICT)
    reason_lines = [
        line.strip() for line in after_verdict.strip().splitlines()
        if line.strip()
    ]
    reason = " ".join(reason_lines[:3])[:500] if reason_lines else "refused without details"
    return "refused", reason


def _has_valid_citation(reasoning: str, evidence_text: str) -> bool:
    """Check if the reasoning cites content that actually appears in the evidence.

    A citation is valid when any quoted substring of 10+ characters from the
    reasoning also appears in the evidence the audit provided.
    """
    if not reasoning.strip():
        return False

    # Look for quoted text (backtick, single-quote, double-quote, or ``` blocks)
    quoted_patterns = [
        re.compile(r'```\n?(.*?)\n?```', re.DOTALL),
        re.compile(r'`([^`]+)`'),
        re.compile(r'"([^"]{10,})"'),
        re.compile(r"'([^']{10,})'"),
    ]
    for pattern in quoted_patterns:
        for m in pattern.finditer(reasoning):
            quoted = m.group(1).strip()
            if len(quoted) >= 10 and quoted in evidence_text:
                return True

    return False


# ── added-step identification ────────────────────────────────────────────


def added_step_ids(edits: list[dict[str, Any]]) -> list[str]:
    """Extract step IDs of nodes added by edits from the candidate's own edits.

    Recognises both the primitive ``add_node`` and every macro that creates a node:
    ``insert_after``, ``insert_before``, ``wrap`` (single ``node`` field),
    ``split`` (``into`` list), ``loop`` (``gate`` field), ``parallel`` (``branches``
    list), and ``duplicate`` (``new_id`` field).
    """
    from refactory_dsh.nn.edits import is_macro

    ids: list[str] = []
    for edit in edits:
        op = edit.get("op", "")
        # Primitive add_node
        if op == "add_node":
            node_state = edit.get("node")
            if isinstance(node_state, dict):
                nid = node_state.get("id", "")
                if nid:
                    ids.append(nid)
            continue
        # Macros that add one node via the "node" field
        if op in ("insert_after", "insert_before", "wrap"):
            node_state = edit.get("node")
            if isinstance(node_state, dict):
                nid = node_state.get("id", "")
                if nid:
                    ids.append(nid)
            continue
        # split: adds two nodes via "into"
        if op == "split":
            for node_state in edit.get("into") or ():
                if isinstance(node_state, dict):
                    nid = node_state.get("id", "")
                    if nid:
                        ids.append(nid)
            continue
        # loop: adds a gate node via "gate"
        if op == "loop":
            gate = edit.get("gate")
            if isinstance(gate, dict):
                nid = gate.get("id", "")
                if nid:
                    ids.append(nid)
            continue
        # parallel: adds nodes via "branches"
        if op == "parallel":
            for node_state in edit.get("branches") or ():
                if isinstance(node_state, dict):
                    nid = node_state.get("id", "")
                    if nid:
                        ids.append(nid)
            continue
        # duplicate: the new node id is target + suffix or new_id
        if op == "duplicate":
            new_id = edit.get("new_id", "")
            if new_id:
                ids.append(str(new_id))
            continue
    return ids


# ── step-time snapshot collector ────────────────────────────────────────

class StepSnapshotCollector:
    """Captures each added step's read and written files right after it finishes.

    Set as a module-level global before the trial run (``set_snapshot_collector``);
    the walker checks for it after each step completes. A later step can overwrite
    a file (a take-over rewrites the same output), so the snapshot preserves the
    added step's own output before any overwrite.
    """

    def __init__(self, watched_steps: set[str]) -> None:
        self.watched_steps = watched_steps
        # {step_id: {item_pass_dir_name: {filename: content}}}
        self.snapshots: dict[str, dict[str, dict[str, str]]] = {}

    def capture(self, step_id: str, workdir: Path, reads: tuple[str, ...],
                writes: tuple[str, ...]) -> None:
        """Capture the files the step reads and writes right after it finishes."""
        if step_id not in self.watched_steps:
            return
        item_key = workdir.name
        files: dict[str, str] = {}
        for name in (*reads, *writes):
            path = workdir / name
            if path.is_file():
                try:
                    files[name] = path.read_text()
                except (UnicodeDecodeError, OSError):
                    files[name] = "<binary or unreadable>"
        self.snapshots.setdefault(step_id, {})[item_key] = files

    def snapshot_pass_dirs(
        self, step_id: str, original_pass_dirs: list[Path],
        tmpdir: Path,
    ) -> list[Path]:
        """Create snapshot-based pass directories for the audit.

        When snapshots were captured, writes them into temp pass dirs so the
        audit reads the step's own output, not a later step's overwrite. Falls
        back to the original pass dirs when no snapshot exists.
        """
        step_snaps = self.snapshots.get(step_id, {})
        if not step_snaps:
            return original_pass_dirs
        result: list[Path] = []
        for pdir in original_pass_dirs:
            item_key = pdir.name
            snap = step_snaps.get(item_key)
            if snap is None:
                result.append(pdir)
                continue
            snap_dir = tmpdir / f"snap_{step_id}" / item_key
            snap_dir.mkdir(parents=True, exist_ok=True)
            # Copy structure from original
            for name, content in snap.items():
                dest = snap_dir / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content)
            # Copy non-snapshot files from original (like facts.json, exchanges, etc.)
            for src_file in pdir.rglob("*"):
                if src_file.is_file():
                    rel = src_file.relative_to(pdir)
                    dest = snap_dir / rel
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            shutil.copy2(str(src_file), str(dest))
                        except OSError:
                            pass
            result.append(snap_dir)
        return result


#: Context variable for the step-time snapshot collector. Set by ``_trial_audit``
#: before the trial run, read by the walker after each step completes.
_snapshot_collector: StepSnapshotCollector | None = None


def get_snapshot_collector() -> StepSnapshotCollector | None:
    """Get the active snapshot collector, if any."""
    return _snapshot_collector


def set_snapshot_collector(collector: StepSnapshotCollector | None) -> None:
    """Set the active snapshot collector."""
    global _snapshot_collector
    _snapshot_collector = collector
