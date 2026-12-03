"""Build a package skeleton from structural operators.

The skeleton step sits between the design approval gate and the build loop.
When ``structure_via_operators`` is ON it reads the approved design, builds a
minimal seed graph (data node + one agent step, or just one step for
single_shot), then applies a sequence of validated operator calls to produce
the full graph structure.  The builder then fills only the step contents
(prompts, op functions, scorer, README) without touching the wiring.

The operator plan is a JSON list of edits, each passed through
``graph_op.attempt_op`` which calls ``Optimizer.attempt`` with full validation.
"""

from __future__ import annotations

import ast as _ast
import copy
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from refactory_dsh.graph_op import attempt_op
from refactory_dsh.invocations import WORKTREE_RECORD
from refactory_dsh.nn import Graph, Node
from refactory_dsh.nn.mode import STATE_VERSION
from refactory_dsh.render_mode import (
    render_build, render_declare, replace_build, replace_declare,
    _find_class, _find_method, _insert_method,
    _ensure_imports, _GRAPH_IMPORT, _KNOB_IMPORT,
)

log = logging.getLogger(__name__)

OPERATOR_PLAN_FILE = "operator-plan.json"
SKELETON_STATE_FILE = "skeleton-state.json"

SKELETON_PROMPT = (
    "Read the approved design from `design.md` in the run directory.\n\n"
    "Your job: translate the design's graph structure into a sequence of "
    "validated structural operators. The runtime starts from a minimal seed "
    "(one agent step, or a data node + one agent step for task-bound modes) "
    "and applies your operators one at a time.\n\n"
    "Available operators and their fields:\n"
    "- `insert`: add a step. Fields: `after`, `kind` (agent/op), `text`, "
    "optionally `takes_over` (the step whose output the new step replaces).\n"
    "- `loop`: wrap a step with a judge gate. Fields: `step`, `judge` (agent), "
    "`text`.\n"
    "- `route`: add a routing judge. Fields: `after`, `judge` (agent), `text`, "
    "`to` (dict mapping branch names to targets or inline step specs).\n"
    "- `fallback`: add a fallback step. Fields: `step`, `kind` (agent/op), "
    "`text`.\n"
    "- `parallelize`: run steps in parallel. Fields: `steps` (list of step "
    "ids), `copies`.\n"
    "- `map`: apply a step to each item in a list. Fields: `after` (the step "
    "whose output contains the list), `over` (the fact or file naming the list), "
    "optionally `text` (what to do with one element) and `combine`.\n\n"
    "Rules:\n"
    "1. Each operator is validated by the outer loop. If one is refused, the "
    "builder hand-writes that part.\n"
    "2. Use `takes_over` on inserted steps so their output is read by the "
    "next step (avoids E-unread refusals).\n"
    "3. The seed's agent step is called `work`. Refer to it and to steps you "
    "insert by their ids.\n"
    "4. Order matters: later operators see the graph as modified by earlier "
    "ones.\n\n"
    "Write `{\"ops\": [{\"op\": \"insert\", \"after\": \"work\", \"kind\": \"agent\", "
    "\"text\": \"...\"}, ...]}`. Only structural operators — the builder "
    "fills in prompts, op functions, and scoring.\n\n"
    "{% if data_node or task_ref %}The seed has a data node bound to task "
    "`{{task_ref}}` and one agent step `work`.{% else %}The seed has one "
    "agent step `work` (single-shot mode, no data node).{% endif %}\n"
)


def build_seed_state(
    *,
    task_ref: str = "",
    data_node: bool = False,
) -> dict[str, Any]:
    """Build the minimal seed state dict for the skeleton step.

    With a task_ref or data_node: ``data`` → ``work`` (agent).
    Without: just ``work`` (agent).
    """
    graph = Graph()

    if data_node or task_ref:
        graph.add(Node(
            "data", "data",
            subgraph_entry="work", subgraph_exit="work",
            task_ref=task_ref,
            writes=("current_item.json",),
            produces=("item_scores",),
        ))
        graph.add(Node(
            "work", "agent",
            prompt_template="Do the work on the current item.",
            reads=("current_item.json",),
            writes=("output.json",),
            produces=("result",),
        ))
        graph.add(Node("done", "op", call="loop_ops:write_best",
                        writes=("done.json",), produces=("done",)))
        graph.connect("data", "done")
    else:
        graph.add(Node(
            "work", "agent",
            prompt_template="Do the work.",
            writes=("output.json",),
            produces=("result",),
        ))

    knobs: dict[str, dict[str, Any]] = {}
    return {
        "version": STATE_VERSION,
        "graph": graph.to_state(),
        "knobs": knobs,
        "ports": [],
        "memory": [],
    }


def apply_operator_plan(
    seed_state: dict[str, Any],
    ops: list[dict[str, Any]],
    *,
    invariants: tuple = (),
    protected: tuple[str, ...] = (),
    graders: tuple[str, ...] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply a sequence of operators to a seed state.

    Returns ``(final_state, applied, refused)`` where *applied* is the list of
    edits that succeeded and *refused* is a list of ``{"edit": ..., "reasons": ...}``
    dicts for each operator that was refused.
    """
    state = copy.deepcopy(seed_state)
    applied: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []

    for edit in ops:
        outcome = attempt_op(state, edit, invariants=invariants,
                             protected=protected, graders=graders)
        if isinstance(outcome, list):
            refused.append({"edit": edit, "reasons": outcome})
            log.info("skeleton: operator refused: %s — %s", edit.get("op"), outcome)
        else:
            state = outcome.state
            applied.append(edit)

    return state, applied, refused


def _render_stub_mode(name: str, mode_name: str, state: dict[str, Any]) -> str:
    """Render a minimal ``mode.py`` for a new package with the skeleton wiring."""
    cls_name = "".join(w.capitalize() for w in re.sub(r"[^a-zA-Z0-9]+", " ", mode_name).split())
    if not cls_name:
        cls_name = "NewMode"
    build_body = render_build(state)
    declare_body = render_declare(state)
    source = (
        "from __future__ import annotations\n\n"
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "from refactory_dsh.nn.knob import Knob\n"
        "from refactory_dsh.nn.mode import Mode\n\n\n"
        f"class {cls_name}(Mode):\n"
        f"    name = {mode_name!r}\n\n"
        f"{build_body}\n\n"
        f"{declare_body}\n\n"
        "    def score(self, run) -> float:\n"
        "        raise NotImplementedError\n"
    )
    return source


def _render_stub_init(name: str, cls_name: str, mode_name: str) -> str:
    """Render a minimal ``__init__.py`` for a new package."""
    return (
        f"from refactory_dsh.nn import Package\n"
        f"from .mode import {cls_name}\n\n"
        f"PACKAGE = Package(name={name!r}, modes=[{cls_name}])\n"
    )


_GIT_ENV = {
    "GIT_AUTHOR_NAME": "Refactory",
    "GIT_AUTHOR_EMAIL": "refactory@localhost",
    "GIT_COMMITTER_NAME": "Refactory",
    "GIT_COMMITTER_EMAIL": "refactory@localhost",
}


def _format_ops_summary(applied: list[dict[str, Any]]) -> str:
    """One-line-per-op summary of the structure the skeleton added."""
    if not applied:
        return ""
    parts: list[str] = []
    for edit in applied:
        op = edit.get("op", "?")
        if op == "loop":
            step = edit.get("step", "?")
            judge = edit.get("judge", "agent")
            parts.append(f"loop({step}, judge={judge})")
        elif op == "route":
            after = edit.get("after", "?")
            branches = ", ".join(sorted(edit.get("to", {}).keys()))
            parts.append(f"route({after}, to=[{branches}])")
        elif op == "insert":
            after = edit.get("after", "?")
            kind = edit.get("kind", "?")
            parts.append(f"insert({after}, kind={kind})")
        elif op == "fallback":
            step = edit.get("step", "?")
            parts.append(f"fallback({step})")
        elif op == "parallelize":
            steps = edit.get("steps", [])
            parts.append(f"parallelize([{', '.join(steps)}])")
        elif op == "map":
            after = edit.get("after", "?")
            parts.append(f"map({after})")
        else:
            parts.append(op)
    return "Structure added by operators: " + ", ".join(parts)


def _commit_skeleton_in_worktree(workdir: Path, wt_path: Path) -> None:
    """Stage and commit the skeleton install on the run's branch.

    After committing, ``worktree.advance_base`` moves the pinned base
    (and head) in BOTH records — the run's own and the per-slot one —
    so a redo of prepare keeps the skeleton commit as the base.
    """
    env = {**os.environ, **_GIT_ENV}
    subprocess.run(["git", "-C", str(wt_path), "add", "-A"],
                   capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(wt_path),
         "-c", "gc.auto=0", "-c", "maintenance.auto=false",
         "-c", "commit.gpgsign=false",
         "commit", "-q", "--no-verify", "--allow-empty",
         "-m", "skeleton: install graph wiring"],
        capture_output=True, check=True, env=env,
    )
    new_head = subprocess.run(
        ["git", "-C", str(wt_path), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    subprocess.run(
        [sys.executable, "-c",
         "from refactory_dsh.worktree import advance_base; "
         f"advance_base({str(workdir)!r}, {new_head!r})"],
        capture_output=True, check=True,
    )


def _commit_skeleton_in_repo(repo: Path) -> None:
    """Commit the skeleton into a bare scratch repo (no run worktree)."""
    env = {**os.environ, **_GIT_ENV}
    subprocess.run(["git", "-C", str(repo), "add", "-A"],
                   capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(repo),
         "-c", "gc.auto=0", "-c", "maintenance.auto=false",
         "-c", "commit.gpgsign=false",
         "commit", "-q", "--no-verify", "--allow-empty",
         "-m", "skeleton: install graph wiring"],
        capture_output=True, check=True, env=env,
    )


def build_skeleton(ctx: Any) -> dict[str, Any]:
    """Op node: build the package skeleton from an operator plan.

    Reads ``operator-plan.json`` (written by the skeleton agent or by the plan
    step).  Creates a seed, applies each operator, writes the resulting state
    to ``skeleton-state.json`` and reports success/partial/failure.

    The skeleton is installed into the run's scratch repo (``package-repo``)
    and committed, so the first builder attempt starts from it.
    """
    workdir = ctx.workdir
    task_ref = str(ctx.facts.get("task_ref") or "")
    data_node_active = bool(ctx.knob("data_node", False) or task_ref)

    plan_path = workdir / OPERATOR_PLAN_FILE
    if not plan_path.exists():
        return {
            "skeleton_built": False,
            "skeleton_status": "no operator plan found",
        }

    raw = plan_path.read_text()
    raw = re.sub(r"^```(?:json)?\s*\n", "", raw.strip(), flags=re.MULTILINE)
    raw = re.sub(r"\n```\s*$", "", raw.strip(), flags=re.MULTILINE)
    try:
        plan = json.loads(raw)
    except (json.JSONDecodeError, OSError) as exc:
        return {
            "skeleton_built": False,
            "skeleton_status": f"operator plan is not valid JSON: {exc}",
        }

    if isinstance(plan, dict):
        ops = plan.get("ops", [])
    elif isinstance(plan, list):
        ops = plan
    else:
        return {
            "skeleton_built": False,
            "skeleton_status": f"operator plan must be a JSON object or array, got {type(plan).__name__}",
        }

    if not isinstance(ops, list) or not all(isinstance(e, dict) for e in ops):
        return {
            "skeleton_built": False,
            "skeleton_status": "operator plan 'ops' must be an array of objects",
        }

    if not ops:
        return {
            "skeleton_built": False,
            "skeleton_status": "operator plan is empty",
        }

    seed = build_seed_state(task_ref=task_ref, data_node=data_node_active)
    state, applied, refused = apply_operator_plan(seed, ops)

    result_path = workdir / SKELETON_STATE_FILE
    result_path.write_text(json.dumps(state, indent=2, default=str))

    # Determine target mode from revision_of (edit) or package name (new).
    revision_of = str(ctx.facts.get("revision_of") or "")
    target_mode = revision_of.split("/", 1)[1] if "/" in revision_of else ""
    pkg_name = str(ctx.facts.get("name") or "")

    # Install the skeleton and commit it on the run's branch, so the
    # builder's clone of the first attempt starts with the wiring.  The
    # run's pinned base moves onto the skeleton commit, so every diff
    # (delivery, reviews, scope advisory) measures only the builder's work.
    record_path = workdir / WORKTREE_RECORD
    wt_record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    wt_path = Path(wt_record["path"]) if wt_record.get("path") else None
    install_dir = wt_path if wt_path and wt_path.is_dir() else (workdir / "package-repo")
    if install_dir.is_dir() and (
        (install_dir / ".git").exists() or (install_dir / ".git").is_file()
    ):
        mode_py = install_dir / "mode.py"
        if mode_py.is_file():
            install_skeleton(workdir, install_dir, target_mode=target_mode)
        elif applied:
            mode_name = target_mode or pkg_name.replace("-", "_")
            stub = _render_stub_mode(pkg_name, mode_name, state)
            mode_py.write_text(stub)
            cls_name = "".join(
                w.capitalize()
                for w in re.sub(r"[^a-zA-Z0-9]+", " ", mode_name).split()
            ) or "NewMode"
            init_py = install_dir / "__init__.py"
            if not init_py.is_file():
                init_py.write_text(_render_stub_init(pkg_name, cls_name, mode_name))
        if wt_path and wt_path.is_dir():
            _commit_skeleton_in_worktree(workdir, wt_path)
        else:
            _commit_skeleton_in_repo(install_dir)

    n_applied = len(applied)
    n_refused = len(refused)
    if n_applied == 0:
        status = "all operators refused"
        built = False
    elif n_refused == 0:
        status = f"all {n_applied} operators applied"
        built = True
    else:
        status = f"{n_applied} applied, {n_refused} refused"
        built = True

    refused_summary = ""
    if refused:
        parts = []
        for r in refused:
            op = r["edit"].get("op", "?")
            reasons = "; ".join(r["reasons"][:2])
            parts.append(f"  {op}: {reasons}")
        refused_summary = "\n".join(parts)

    return {
        "skeleton_built": built,
        "skeleton_status": status,
        "skeleton_applied": n_applied,
        "skeleton_refused": n_refused,
        "skeleton_refused_detail": refused_summary,
        "skeleton_ops_summary": _format_ops_summary(applied),
    }


def route_skeleton(ctx: Any) -> str:
    """Gate evaluator: route to skeleton step or straight to the build loop."""
    if ctx.knob("structure_via_operators", False):
        return "skeleton"
    return "proceed"


def _discover_mode_info(package_dir: Path) -> list[tuple[str, str]]:
    """Discover ``(class_name, mode_name)`` pairs from mode.py without importing."""
    mode_py = Path(package_dir) / "mode.py"
    if not mode_py.is_file():
        return []
    try:
        tree = _ast.parse(mode_py.read_text())
    except SyntaxError:
        return []
    info: list[tuple[str, str]] = []
    for node in _ast.walk(tree):
        if not isinstance(node, _ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, _ast.Assign):
                continue
            for target in item.targets:
                if (isinstance(target, _ast.Name) and target.id == "name"
                        and isinstance(item.value, _ast.Constant)
                        and isinstance(item.value.value, str)):
                    info.append((node.name, item.value.value))
    return info


def install_skeleton(
    workdir: Path,
    package_dir: Path,
    *,
    target_mode: str = "",
) -> list[str]:
    """Render the skeleton state into ``mode.py`` as ``build()`` and ``declare()``.

    When *target_mode* is given, only the mode class whose ``name`` attribute
    matches is touched; every other class stays byte-identical.  When empty,
    all discovered modes receive the skeleton (backward compat for tests).

    Returns the mode names that received the skeleton, or an empty list
    when there is no skeleton state to install.
    """
    skeleton_path = Path(workdir) / SKELETON_STATE_FILE
    if not skeleton_path.is_file():
        return []
    state = json.loads(skeleton_path.read_text())
    info = _discover_mode_info(package_dir)
    if not info:
        return []

    mode_py = Path(package_dir) / "mode.py"
    source = mode_py.read_text()
    new_build = render_build(state)
    new_declare = render_declare(state)
    installed: list[str] = []
    for class_name, mode_name in info:
        if target_mode and mode_name != target_mode:
            continue
        source = replace_build(source, class_name, new_build)
        tree = _ast.parse(source)
        cls_node = _find_class(tree, class_name)
        if cls_node is not None and _find_method(cls_node, "declare") is not None:
            source = replace_declare(source, class_name, new_declare)
        elif cls_node is not None:
            source = _ensure_imports(source, {"Knob": _KNOB_IMPORT})
            source = _insert_method(source, cls_node, new_declare)
        installed.append(mode_name)
    mode_py.write_text(source)
    return installed


def _resolve_build_from_package(package_dir: Path, class_name: str) -> dict[str, Any]:
    """Import *package_dir*'s mode module and call *class_name*.build().to_state()."""
    import importlib
    import sys

    mode_py = package_dir / "mode.py"
    if not mode_py.is_file():
        raise ValueError(f"mode.py not found in {package_dir}")
    module_name = f"_skeleton_check_{id(package_dir)}"
    spec = importlib.util.spec_from_file_location(module_name, mode_py)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {mode_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
        cls = getattr(mod, class_name, None)
        if cls is None:
            raise ValueError(f"{class_name} not found in {mode_py}")
        return cls().build().to_state()
    finally:
        sys.modules.pop(module_name, None)


def check_skeleton_wiring(
    workdir: Path,
    package_dir: Path,
    *,
    target_mode: str = "",
) -> list[str]:
    """Verify that ``mode.py`` still contains every skeleton node and edge.

    When *target_mode* is given, only that mode's class is checked; every
    other class is ignored.  Returns blocking problems — one per missing
    node or edge — or an empty list when the wiring is intact.
    """
    skeleton_path = Path(workdir) / SKELETON_STATE_FILE
    if not skeleton_path.is_file():
        return []
    skeleton_graph = json.loads(skeleton_path.read_text()).get("graph", {})
    expected_nodes = set(skeleton_graph.get("nodes", {}).keys())
    expected_edges = {
        (e["source"], e["target"], e.get("condition"))
        for e in skeleton_graph.get("edges", [])
    }
    if not expected_nodes:
        return []

    mode_py = Path(package_dir) / "mode.py"
    if not mode_py.is_file():
        return ["mode.py not found; the skeleton's graph cannot be verified"]
    info = _discover_mode_info(package_dir)
    if not info:
        return ["no mode class found in mode.py; the skeleton cannot be verified"]

    problems: list[str] = []
    for class_name, mode_name in info:
        if target_mode and mode_name != target_mode:
            continue
        try:
            resolved_graph = _resolve_build_from_package(package_dir, class_name)
        except Exception as exc:
            problems.append(
                f"could not resolve graph from {class_name}.build(): {exc}"
            )
            continue
        resolved_nodes = set(resolved_graph.get("nodes", {}).keys())
        resolved_edges = {
            (e["source"], e["target"], e.get("condition"))
            for e in resolved_graph.get("edges", [])
        }
        for nid in sorted(expected_nodes - resolved_nodes):
            problems.append(
                f"skeleton node {nid!r} is missing from the resolved graph of "
                f"mode {mode_name!r}; the builder dropped it"
            )
        for src, tgt, cond in sorted(expected_edges - resolved_edges):
            problems.append(
                f"skeleton edge {src} → {tgt} (condition={cond}) is missing from "
                f"mode {mode_name!r}"
            )
    return problems


SKELETON_BUILDER_ADDENDUM = (
    "{% if skeleton_built %}"
    "## Skeleton\n"
    "The package's graph structure was built from validated operators and is "
    "in `skeleton-state.json`. The wiring, node connections, and knob "
    "declarations are set. Fill ONLY the step contents:\n"
    "- Agent prompts (prompt_template for each agent step)\n"
    "- Op call functions (the Python functions each op step calls)\n"
    "- The scorer (Mode.score)\n"
    "- The README\n"
    "Do NOT change the graph wiring, edge placement, or structural layout.\n"
    "{% if skeleton_ops_summary %}"
    "{{skeleton_ops_summary}}\n"
    "{% endif %}"
    "{% if skeleton_refused_detail %}"
    "Some operators were refused and need hand-writing:\n"
    "{{skeleton_refused_detail}}\n"
    "{% endif %}"
    "\n{% endif %}"
)
