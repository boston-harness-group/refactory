"""The operations create-mode's own graph calls.

Creating a package is a mode like any other: it has a graph, it runs through the
same executor, and its gate refuses a package that will not run. The difference
is only what it produces — a directory of Python that becomes a new package.
"""

from __future__ import annotations

import importlib
import hashlib
import json
import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

from refactory_dsh import registry
from refactory_dsh.run import BuildLoopStop
from refactory_dsh.paths import project_root, project_for_nodes, project_for_writes
from refactory_dsh.nn import Package, PackageError, Verdict, validate_state
from refactory_dsh.repo_change import refuse_truncated, EMISSION_PATH, unprintable_refusal

#: Where a create/edit run stages its package inside the run directory, so two
#: parallel runs of the same package name never collide.  A git worktree is not
#: used because ``.factory/`` is gitignored: a worktree of the project would
#: contain no ``.factory/packages/`` and nothing written there becomes a commit.
#: A staging copy inside the run directory isolates the run and records its own
#: content hash so ``register()`` can detect whether the shared package changed
#: since ``prepare``.
STAGING_DIR = Path(".factory-staging")

STAGING = "staging"

#: The markers the emit agent uses to separate files. JSON would need every newline
#: escaped, which is where a generated source file usually dies. A block is a whole
#: file (``FILE``) or the removal of one (``DELETE``, with no body): an edit starts
#: from the package it revises, so a file the answer leaves out is kept, and a
#: deletion is how the answer says a file must go.
BLOCK_MARKER = re.compile(
    rf"^===(FILE|DELETE):\s*({EMISSION_PATH})\s*===\s*$", re.MULTILINE
)

#: Where ``prepare_create`` keeps an untouched copy of the package an edit starts
#: from, under the run's staging directory. Every ``materialise`` builds the staged
#: package from it, so an attempt starts from the source and not from the attempt
#: before it. A create has an empty one.
SOURCE_BASELINE = "source-baseline"

#: The only name a package README may have. ``rst``, ``txt`` and bare forms
#: are intentionally excluded: Markdown is the lingua franca.
README_NAMES = ("README.md",)

REQUIRED_FILES = ("__init__.py",)

#: Sections a package README must cover for admission (C13).  Each entry is a
#: human label and a tuple of heading patterns; at least one must appear as a
#: Markdown heading (``#`` … ``####``) in the file.
README_REQUIRED_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("what it does", ("what", "overview", "description", "about", "purpose", "introduction", "summary")),
    ("how to run it", ("run", "running", "running the mode", "usage", "getting started", "quick start", "quickstart", "how to", "example")),
    ("its outputs", ("output", "result", "produce", "deliverable", "write", "written")),
    ("its limits", (
        "limit", "caveat", "known issue", "constraint", "assumption", "limitation",
        "scope", "non-goal", "restriction",
    )),
)

#: The node field that would bake a data node's items into the graph. The loader reads
#: it before the Task or the source, so setting it closes the harness's input port.
BAKED_ITEMS_KEY = "inline_items"

#: Why a creation with no Task and no `single_shot` is refused rather than defaulted.
#:
#: A harness is for a class of work, not for one instance of it. A Task is how a class
#: of work is named, and naming one is what binds the produced graph's `data` node to
#: the items the run iterates, so `create` requires the caller to say which it is
#: instead of quietly producing a single-shot harness or inventing a Task.
CREATION_DIRECTIVE = (
    "create-mode needs to know what it is building. Name the class of work with a Task "
    "— `--task <module:Class>` on the command line, or the `task_ref` knob — and the "
    "produced harness binds a `data` node to that Task and runs its subgraph once per "
    "item the Task lists. Or say `--single` (the `single_shot` knob) for a harness that "
    "runs once, for one input, with no Task binding. The class of work is the default "
    "because a harness built for one hardcoded example is the special case, not the "
    "product, and only naming a Task makes the per-item binding real."
)

#: Where `prepare` writes the authoring API, the reference package's source and (`survey`)
#: the full survey, in the run directory: prompts point at them rather than inline them.
API_FILE = "api.md"
REFERENCE_FILE = "reference.md"
SURVEY_FILE = "survey.md"

API = """\
You are writing a package for the refactory mode library. The API is:

    from refactory_dsh import nn

    class MyMode(nn.Mode):
        name = "shortname"                 # the mode's name inside the package
        description = "one line"

        @classmethod
        def declare(cls):                  # the parameters the outer loop may move
            return {"rounds": nn.Knob(3, "int", lo=1, hi=8, description="..."),
                    "order": nn.Knob("desc", "enum", enum=("desc", "asc")),
                    "seed": nn.Knob(7, "int", frozen=True, description="...")}

        def build(self):                   # pure: no I/O, no randomness, no clock
            graph = nn.Graph()
            graph.add(nn.Node("first", "op", call="refactory_packages.my_pkg.ops:first",
                              reads=(), writes=("a.json",), produces=("a",),
                              knobs=("rounds",), notes="what it does"))
            graph.add(nn.Node("check", "gate", evaluator="refactory_packages.my_pkg.ops:check",
                              reads=("a.json",), produces=("ok",), max_iterations=8))
            graph.add(nn.Node("done", "op", call="refactory_packages.my_pkg.ops:done",
                              reads=("a.json",), writes=("best.json",), produces=("best",)))
            graph.connect("first", "check")
            graph.connect("check", "first", condition="retry")
            graph.connect("check", "done", condition="proceed")
            return graph

        def score(self, run):              # read run.facts here, never a knob
            return float(run.facts["best"])

        def invariants(self):              # what the validator must keep true
            return (nn.fact_produced("best"),)

        def insertable(self):              # blocks a structural edit may add
            return (nn.Node("observe", "op", call="refactory_packages.my_pkg.ops:observe",
                            reads=("a.json",), writes=("observations.json",),
                            produces=("spread",)),)

    PACKAGE = nn.Package(name="my_pkg", description="...", modes=(MyMode,),
                         ops=("refactory_packages.my_pkg.ops",))

For required deliverables that score() does not measure, protect their actual
producer in invariants(), e.g. nn.artifact_produced("solution.md", by="explain").
This refuses removing that producer even when another node can write a fallback
file with the same name. It is a structural constraint, not proof of semantic
quality: run checks must still reject absent or placeholder content, and reviews
must inspect the actual delivered output. A numeric answer or execution log is
not a mathematical derivation. Invariants are code outside the optimizer's state;
notes and optimization intent alone are not enforceable constraints.

An operation is a plain function of the run context:

    def first(ctx):
        value = int(ctx.knob("rounds", 3))      # read a declared knob
        ctx.write_json("a.json", {"value": value})   # write a file you declared
        return {"a": value}                     # return the facts you declared

The context offers `ctx.knob(name, default)`, `ctx.read_json(name, default)`,
`ctx.write_json(name, payload)`, `ctx.write_text`, `ctx.append_text`,
`ctx.read_text`, `ctx.exists`, `ctx.set_fact(name, value)`, `ctx.facts`,
`ctx.task` (what the run was started with), `ctx.workdir`, `ctx.iteration` and
`ctx.model`.

Missing input is an error, never a reason to invent one. When the input a run is
given is missing or empty -- an input folder with no files, an empty file, a Task item
with no data -- the operation raises an error naming what is missing, so the mode stops
with a non-zero exit and writes no results file -- not even a report that there was no
input. It never fabricates, simulates or samples stand-in input data and never reports
on a substitute: a run on invented data that exits 0 reads as a result and is not one.
Canonical validation runs the mode once more with its input empty and refuses a mode
that then exits 0, whatever it wrote or reported.

An agent's reply is text, and a model wraps more than JSON around its answer: prose, a
fence, even a tool-call transcript it invented. An operation that reads an agent's JSON
answer parses it with `refactory_dsh.agent_json.parse_agent_json(text, expect=(...))`,
naming the keys the answer has, never with `json.loads` or a fence-stripper of its own:

    from refactory_dsh.agent_json import parse_agent_json

    def finish(ctx):
        replies = parse_agent_json(ctx.read_text("replies.json"), expect=("replies",))

A gate is an operation that returns its verdict: one of its out-edges' conditions.
When it sends the run back, return the verdict as `nn.Verdict(label, reason)`, so
whoever is driving the run, and the person watching, learn why. A node that needs
the reason on its next pass reads it from a fact or file the gate writes:

    def check(ctx):
        value = ctx.read_json("a.json", {})["value"]
        if value >= 3:
            return "proceed"
        return nn.Verdict("retry", f"value {value} is below 3")

A mode whose agent changes code in a repository takes `refactory_dsh.repo_change`'s
steps rather than writing into the repository itself: declare `**repo_change.knobs()`;
list `*repo_change.knob_names()` and `*repo_change.produces()` on the prepare node and
return `repo_change.locate(ctx, name, ctx.task)`'s facts from its operation; name the
agent node that writes `emit.txt` `emit` and put `{{emit_scope}}` in its prompt; add `repo_change.materialise_node()`; in the check gate, send
`repo_change.refused(ctx)` back to `emit` and run the check with
`repo_change.run_check(ctx, command, timeout)`, declaring `*repo_change.CHECK_WRITES` and
`*repo_change.CHECK_PRODUCES` on that gate; call `repo_change.report(ctx, name, payload)`,
which writes the report file `name`, from the report operation; add
`"refactory_dsh.repo_change"` to `PACKAGE.ops`; and call
`verification.wire_verification(graph, check_node=..., proceed_target=...)` after
the check and report edges are connected, to add the design-blind verifier between
the check gate and the proceed target.  Full-mode and fast-mode graphs add the
verifier directly to the review fork; only this custom form is used by packages.
`refactory_packages.fix_pack` is a complete example. `target` may be a git repository or a
plain folder: `repo_change.locate` snapshots a plain folder into the run, never writes to
it, and `repo_change.report` returns the change as `result/changes.patch` and the changed
files under `result/files/`. A built mode never runs `git init`, `chmod` or `git commit`
in a target or input folder itself, nor makes one writable.

Generated packages live under `.factory/packages/<name>/` and are imported as
`refactory_packages.<name>`. Use that qualified namespace for `call`, `evaluator`
and `PACKAGE.ops`; the package name itself remains the bare name, e.g. `my_pkg`.

**Running model-written code (C12).** Code that a model writes as part of a mode
(verification checks, computed evaluators, generated test harnesses) runs only
through confined execution, never through `sandbox.run_sandboxed` (which has
resource limits but no filesystem confinement):

- **Standard-library only:** `snippet.check_claim(code, inp)` runs the code in the
  Seatbelt/namespace sandbox with the V18 static check. Returns `"verified"` (the
  code returned exactly `True`), `"false"` (exactly `False`), or `"error"` (crash,
  timeout, non-boolean, or static refusal). Use for pure-computation claims.
- **With libraries:** `snippet.check_claim_sealed(code, inp, workdir=ctx.workdir)`
  runs through the sealed route (`sealed_execute`), so the code may import whatever
  the Task's tool environment provides. Same three verdicts.
  `check_claim_sealed` needs a bound Task with a `tool_environment`; without one,
  use `check_claim` (standard library only). The `workdir` is an item node's
  `ctx.workdir` — a node inside the per-item subgraph.
- **General execution:** `snippet.execute(code, inp)` for standard-library code,
  `snippet.sealed_execute(code, inp, workdir=..., node_id=...)` for code that needs
  libraries. Both are fully confined.
- **Never** call `sandbox.run_sandboxed` for model-written code.

Rules the validator enforces on every candidate, so a violation is a refusal:
- every node is reachable from the start node, and the graph has a terminal
- a non-gate node has at most one out-edge, and it carries no verdict
- a gate has at least two out-edges, each with a ``condition``, and every cycle
  passes through a gate
- every file a node reads is written by some node (declare `reads`/`writes`)
- every fact a node returns is declared in its `produces`
- every knob a node lists in `knobs` is declared by the mode, and every declared
  knob is consumed by at least one node
- every `call`/`evaluator` is a real importable ``module:function``
- score() is a method and is never in the state, so nothing can move it
- every agent node must cap its output tokens: declare a ``max_completion_tokens``
  knob (``nn.Knob(64000, "int", frozen=True, description="per-call output cap")``
  — frozen, because the outer loop refuses route-field bindings on unfrozen knobs)
  and bind it to the node with
  ``field_bindings=(("route.max_completion_tokens", "max_completion_tokens"),)``.
  When a single cap applies to all agent nodes, one knob suffices.
"""

#: What the prompts show of the API (the ``api`` fact): where it is, and what it covers,
#: so a node knows what to look up. The text itself is `API_FILE`.
API_FACT = (
    f"The authoring API is in `{API_FILE}` in the run directory; read it in full before "
    "you plan, design or write code against it. It covers: a package's "
    "`PACKAGE = nn.Package(...)` and a mode's `declare()`, `build()`, `score()`, "
    "`invariants()` (which protect required deliverables score() does not measure) and "
    "`insertable()`; operations as plain functions of the run context, and what the "
    "context offers; missing input as an error, never a reason to invent one; parsing an "
    "agent's JSON answer with `parse_agent_json`; gates and `nn.Verdict`; "
    "`repo_change`'s steps for a mode that changes a repository; the generated-package "
    "namespace; confined execution of model-written code; and the rules the validator "
    "enforces."
)


def _slug(text: str, *, words: int = 3) -> str:
    """A package name from what the run is for.

    A name is how the result is found later, so a run given only an idea still needs
    one. Three words, lowercased, `_`-joined -- which is the shape a package name
    already has to be, so the same text that asks for something also names it.
    """
    kept = [part for part in re.findall(r"[a-z0-9]+", text.lower()) if part]
    slug = "_".join(kept[:words]) or "created_pack"
    if slug[0].isdigit():
        slug = f"pkg_{slug}"
    return slug[:40]


def _mode_contracts(name: str) -> dict[str, list[dict[str, Any]]]:
    """Read actual data bindings where loading generated code is already contained."""
    from refactory_dsh import sandbox

    result = sandbox.describe_package(name, project=project_for_nodes(), include_contracts=True)
    if not result.ok:
        raise ValueError(f"cannot read the mode's Task bindings: {result.problem()}")
    return result.payload["mode_contracts"]


def _required_bindings(ctx: Any, revision: str) -> tuple[list[str], bool]:
    """Explicit directives win; otherwise a revision preserves the source contract."""
    explicit = str(ctx.knob("task_ref", "") or "").strip()
    requires_data = bool(ctx.knob("data_node", 0)) or bool(explicit)
    if explicit or bool(ctx.knob("single_shot", 0)) or not revision:
        return ([explicit] if explicit else []), requires_data
    package, _mode = registry.split(revision)
    contracts = _mode_contracts(package)
    if revision not in contracts:
        raise ValueError(f"the source package has no mode {revision!r}")
    nodes = contracts[revision]
    refs = sorted({node["task_ref"] for node in nodes if node.get("task_ref")})
    return refs, requires_data or bool(nodes)


def _binding_metadata(task_refs: list[str], data_node: bool) -> dict[str, Any]:
    """Describe the actual or requested bindings without calling data input single-shot."""
    refs = sorted(set(task_refs))
    if refs:
        class_of_work = (
            "a harness for the class of work named by the Task " + refs[0]
            if len(refs) == 1 else "a harness for the classes of work named by the Tasks " + ", ".join(refs)
        ) + (
            ": a `data` node bound to each Task runs its subgraph once per item, "
            "folding each `verify` verdict into the run's facts; runtime sources may "
            "supply other items of that class"
        )
    elif data_node:
        class_of_work = "a harness with data nodes fed from runtime sources, with no Task binding"
    else:
        class_of_work = "a harness for one run of one thing, with no Task binding"
    return {"task_ref": refs[0] if len(refs) == 1 else "", "task_refs": refs,
            "class_of_work": class_of_work, "data_node": "yes" if data_node else "no"}


def prepare(ctx: Any) -> dict[str, Any]:
    """Read the brief the run was given and publish it to the prompts."""
    task = dict(getattr(ctx, "task", {}) or {})
    # The walker passes name/brief in the run's task; a run on DSH carries them as
    # knobs, because DSH's task is the CEO's prompt. Both are the same fact.
    name = str(task.get("name") or ctx.knob("name", "") or "").strip()
    brief = str(task.get("brief") or ctx.knob("brief", "") or "").strip()
    from refactory_dsh.brief_guard import require_brief
    require_brief(brief, source="brief")
    if not name and brief:
        # "an idea" is enough to start: the name is how the result is found later, and
        # a slug of the brief is a better answer than refusing to begin.
        name = _slug(brief)
    if not name:
        raise ValueError(
            "create-mode needs what to build: pass {'name': ..., 'brief': ...} in the "
            "task (the walker) or the `name`/`brief` knobs (a run on DSH)"
        )
    extends = str(task.get("extends") or "").strip()
    revision = str(task.get("mode") or ctx.knob("revision_of", "") or "").strip()
    intent = str(task.get("intent") or "Make a new package of modes.").strip()
    # The creation directives: a Task class the produced mode must satisfy, whether
    # the caller asked for the single-shot special case, and whether the produced
    # graph is a DataNode that runs a subgraph once per item. A Task names a class of
    # work, so naming one implies the data node rather than asking for it twice.
    task_ref = str(ctx.knob("task_ref", "") or "").strip()
    single_shot = bool(ctx.knob("single_shot", 0))
    # A revision is not a creation: `edit` walks this same graph with a mode to
    # revise, and the creation directive is about what a *new* harness is for.
    if not revision and not task_ref and not single_shot:
        raise ValueError(CREATION_DIRECTIVE)
    # The inputs the brief says the mode must take. Published as a fact so the design
    # and emit prompts state them, and read by `validate` so a mode that hardcodes a
    # fixture instead is refused rather than shipped.
    inputs = declared_inputs(ctx.knob("requires_input", ""))
    from refactory_dsh.sandbox import DEFAULT_MODEL_SMOKE_TIMEOUT_S
    smoke_timeout_s = int(ctx.knob("smoke_timeout_s", DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    if not 1 <= smoke_timeout_s <= 86400:
        raise ValueError("smoke_timeout_s must be between 1 and 86400 seconds")
    # Fail before research, using the exact downstream HOME rewrite and scrub.
    # Other ModelClient implementations own their own readiness contract.
    from refactory_dsh.model import DshModelClient
    from refactory_dsh.sandbox import model_readiness

    client = getattr(ctx, "model", None)
    if client is None or isinstance(client, DshModelClient):
        readiness = model_readiness(
            ctx.workdir / ".model-readiness",
            model_context=client.context() if isinstance(client, DshModelClient) else None,
        )
        if readiness.get("warning"):
            import sys

            print(f"refactory: warning: {readiness['warning']}", file=sys.stderr)
    task_refs, data_node = _required_bindings(ctx, revision)
    metadata = _binding_metadata(task_refs, data_node)
    task_ref = metadata["task_ref"]
    ctx.write_text(API_FILE, API)
    reference = write_reference(ctx, revision, extends)
    # Feedback files are declared worker inputs even on the first pass. Initialize
    # them truthfully; only their later gates can record actual validation.
    for feedback in ("research-review.txt", "strategy-review.txt", "validation.txt"):
        ctx.write_text(feedback, "not run: initial authoring pass; no prior feedback\n")
    brief_payload = {
        "name": name, "brief": brief, "extends": extends, "mode": revision,
        "task_ref": task_ref, "task_refs": task_refs,
        "single_shot": single_shot, "data_node": data_node,
        "requires_input": list(inputs), "smoke_timeout_s": smoke_timeout_s,
    }
    if inputs:
        brief_payload["requires_input_source"] = "--input"
    ctx.write_json("brief.json", brief_payload)
    return {
        "name": name,
        "brief": brief,
        "extends": extends,
        "revision_of": revision,
        "intent": intent,
        "validation": "(no validation has run yet)",
        "design_review": "(no design has been reviewed yet)",
        "research_review": "(no research review has run yet)",
        **UNREFUSED,
        "api": API_FACT,
        "reference": reference,
        "task_ref": task_ref,
        "class_of_work": metadata["class_of_work"],
        "data_node": metadata["data_node"],
        "requires_input": _requires_input_fact(inputs, source="--input" if inputs else ""),
    }


def _extract_json_array(text: str) -> list[Any]:
    """Extract the first JSON array from *text*, tolerating fences and prose.

    Returns the array's items as written (objects keep every key; a caller decides
    what a non-object item means) or an empty list when the text contains no
    parseable array.  Both ``_plan`` and ``classify_scale`` use this
    so there is exactly one tolerant-array extractor.
    """
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return list(payload)


def _plan(text: str) -> list[dict[str, Any]]:
    """The plan's entries, or an empty list when the answer is not a plan.

    Tolerant about the fences and prose around the array — a model that writes
    "here is the plan:" before it has still written a plan — and intolerant about
    everything else, because the alternative is a downstream stage that runs on a
    stage which did nothing.
    """
    entries: list[dict[str, Any]] = []
    for item in _extract_json_array(text):
        if not isinstance(item, dict):
            continue
        entries.append({
            key: str(item.get(key) or "").strip() for key in ("focus", "slug", "finding")
        } | {"ids": item.get("ids") or []})
    return entries


def _excerpt(text: str, limit: int = 200) -> str:
    """The start of an answer, on one line, for a retry prompt to read."""
    flat = " ".join(str(text).split())
    return f"{flat[:limit]}{'…' if len(flat) > limit else ''}" if flat else "(empty)"


def record_findings(ctx: Any) -> dict[str, Any]:
    """Put every direction's answer on disk, so the evidence exists before it is used.

    The research director's subagents write `research/<slug>.md` themselves; this fills
    in a direction that has no note from the finding the plan carries. It is what makes
    the plan's `finding` field load-bearing rather than decorative, and it is why a
    walker run — where the agent's answer *is* the plan, and no subagent exists — leaves
    the same artifacts a DSH run does.
    """
    recorded: list[str] = []
    for entry in _plan(ctx.read_text("research-plan.json")):
        slug = entry["slug"]
        if not slug or not RESEARCH_SLUG.fullmatch(slug):
            continue
        path = f"research/{slug}.md"
        if ctx.exists(path) and ctx.read_text(path).strip():
            continue
        fnd_id = f"FND-{slug}-1"
        ctx.write_text(path, f"### {fnd_id} \u2014 {entry['finding']}\n\n# {entry['focus']}\n\n{entry['finding']}\n")
        recorded.append(path)
    return {"findings_recorded": recorded}


def research_problems(ctx: Any, raw: str, research_scope: str, *,
                      count: str = "required") -> list[str]:
    """What is wrong with a research plan, one line each; [] when nothing is.

    Design's research gate (`design_ops.gate_design_research`), which create and edit
    use too, lists them as advice (``count="suggested"``) and proceeds; it uses the first
    one as the reason to re-ask when the plan does not parse.
    """
    problems: list[str] = []
    entries = _plan(raw)
    if not entries:
        problems.append(
            "research-plan.json is not a JSON array of {focus, slug, finding} objects; "
            f"it holds: {_excerpt(raw)}"
        )
    else:
        if research_scope == "scoped":
            # Design mode (count="suggested") leaves a scoped plan's size to the model.
            if count == "required" and not 1 <= len(entries) <= 3:
                problems.append(
                    f"the plan has {len(entries)} direction(s); one to three are {count} for a scoped change"
                )
        else:
            if not 3 <= len(entries) <= 5:
                problems.append(
                    f"the plan has {len(entries)} direction(s); three to five are {count}"
                )
        seen: set[str] = set()
        for index, entry in enumerate(entries):
            label = entry["slug"] or f"entry {index + 1}"
            for field in ("focus", "slug", "finding"):
                if not entry[field]:
                    problems.append(f"{label}: `{field}` is empty")
            slug = entry["slug"]
            if slug and not RESEARCH_SLUG.fullmatch(slug):
                problems.append(
                    f"{label}: `slug` must be lower-case letters, digits and dashes"
                )
            if slug and slug in seen:
                problems.append(f"{label}: `slug` is used twice")
            seen.add(slug)
            path = f"research/{slug}.md"
            if slug and RESEARCH_SLUG.fullmatch(slug) and not (
                ctx.exists(path) and ctx.read_text(path).strip()
            ):
                problems.append(f"{label}: {path} is missing or empty")
            elif slug and RESEARCH_SLUG.fullmatch(slug) and ctx.exists(path):
                content = ctx.read_text(path)
                from refactory_dsh.findings_coverage import definitions, slug_mismatch
                defs = definitions(content)
                if content.strip() and not defs:
                    problems.append(
                        f"{label}: {path} has no FND-<slug>-<n> finding ids"
                    )
                else:
                    mismatch = slug_mismatch(path, slug, defs)
                    if mismatch:
                        problems.append(f"{label}: {mismatch}")
                    seen_fids: set[str] = set()
                    for fid, _fslug, _fn, _line_text in defs:
                        if fid in seen_fids:
                            problems.append(
                                f"{label}: {path} has duplicate id {fid}"
                            )
                        seen_fids.add(fid)
    return problems


def write_reference(ctx: Any, revision: str, extends: str) -> str:
    """Write the reference package's source to `REFERENCE_FILE` and return what the
    prompts show of it (the ``reference`` fact): what it is, and where its source is.

    The source of a mid-size package is tens of thousands of characters, and four prompts
    showed it whole, the builder's too, whose workspace already holds an edit's package.
    The file is always written, so the nodes that declare it as a read find it.
    """
    full = _revision_source(revision) if revision else _reference(extends)
    ctx.write_text(REFERENCE_FILE, full + "\n")
    files = full.count("# --- ")
    if revision:
        return (f"This is a revision of `{revision}`. Keep everything the brief does not "
                "ask to change, and say in the design what you changed and why. Its source "
                f"({files} files) is in `{REFERENCE_FILE}` in the run directory; the "
                "builder's workspace holds it as the package's own files.")
    if files:
        return (f"The reference package `{extends.split('/', 1)[0]}`: its source ({files} "
                f"files) is in `{REFERENCE_FILE}` in the run directory; read what the "
                "package needs from it.")
    return full


def _revision_source(identifier: str) -> str:
    """The source of the mode being revised, so a revision starts from it."""
    try:
        package, mode_class = registry.resolve(project_for_nodes(), identifier)
    except PackageError as exc:
        raise ValueError(f"cannot revise {identifier!r}: {exc}") from exc
    root = registry.where(package.name, project_for_nodes())
    if root is None:
        raise ValueError(f"cannot find the source of {identifier!r}")
    blocks = [
        f"# --- {path.name} ---\n{path.read_text()}"
        for path in sorted(root.glob("*.py"))
    ]
    ours = root / "modes" / f"{mode_class.name}.py"
    if ours.exists():
        blocks.append(f"# --- modes/{ours.name} (the mode being revised) ---\n{ours.read_text()}")
    return (
        f"This is a revision of `{identifier}`. Keep everything the brief does not ask "
        "to change, and say in the design what you changed and why.\n\n"
        + "\n\n".join(blocks)
    )


def _reference(extends: str) -> str:
    """The source of an existing package, when the new one extends it."""
    if not extends:
        return "(no reference package was requested; design from the brief)"
    package_name = extends.split("/", 1)[0]
    root = registry.where(package_name, project_for_nodes()) or registry.packages_root() / package_name
    if not root.is_dir():
        return f"(the requested reference package {package_name!r} does not exist)"
    blocks = [
        f"# --- {path.relative_to(root)} ---\n{path.read_text()}"
        for path in sorted(root.rglob("*.py"))
    ]
    return "\n\n".join(blocks)


STRATEGY_SCHEMA = """\
Write one JSON object and nothing else:

{"considered": [{"approach": "...", "why_not": "..."}],
 "chosen": "<the approach>",
 "why": "<why it wins>",
 "will_not": ["<something deliberately out of scope>"],
 "closest_existing": "<package>/<mode>, or 'none'",
 "knobs": [{"name": "...", "kind": "int|float|bool|str|enum", "default": ...,
            "lo": null, "hi": null, "enum": [], "description": "..."}],
 "nodes": [{"id": "...", "kind": "op|agent|gate|fork|join|data",
            "reads": [], "writes": [], "produces": [], "knobs": [],
            "notes": "..."}],
 "edges": [{"source": "...", "target": "...", "condition": null}],
 "start": "<node id>",
 "score": "<which produced fact score() reads, and why that is the right number>",
 "inputs": ["<knob names the mode must accept as input data, empty when the mode generates without input>"],
 "samples": {"<input knob>": "<the sample the brief gives for it, copied exactly: a path or a short text>"},
 "findings": {"FND-<slug>-<n>": "<node or knob that handles it, or [set-aside: reason]>"}}

Rules:
- At least two approaches in `considered`. One approach is not a choice.
- `nodes` and `edges` describe the graph you intend to write, so it can be checked
  before any code exists. The node fields above are common fields, not a closed
  list. Add the fields required by each node's kind below, at the node's top level;
  putting them only in `notes` does not declare them. List each declared knob in
  `knobs` on the nodes that consume it.
- An `op` requires `call: "<module>:<function>"`.
- An `agent` requires a nonempty `prompt_template` containing its actual worker
  instructions. A `call` or a module path to a prompt constant is not a substitute
  for `prompt_template`. It may also declare `role` and `tools`.
- A function `gate` requires `evaluator: "<module>:<function>"`. A person-answered
  or agent-answered gate instead declares `gate_kind: "user"` or `"agent"` and no
  evaluator. Gates need at least two outgoing edges with distinct, nonempty
  `condition` verdicts, no unconditional edge, and a bounded `max_iterations`.
- A `data` node requires `subgraph_entry` and `subgraph_exit`, naming the first
  and last nodes of the per-item subgraph. Bind the requested `task_ref`, or use a
  runtime `source_path` and `source_format`; do not bake instances into the graph.
  It writes `current_item.json` before each pass; declare that write when consumed.
  Declare `item_scores` in `produces` when score() aggregates Task verdicts.
  The subgraph is entered through these fields, NOT through an ordinary edge.
  The data node has at most one outgoing edge, to the continuation AFTER all items;
  the per-item exit does not need an edge back to the data node or to that
  continuation. For example, `items` with subgraph_entry=`solve` and
  subgraph_exit=`publish` has per-item edges solve -> execute -> explain -> publish
  and one outer edge items -> finish. Do not add items -> solve or publish -> finish.
  When the requested harness is Task-bound, its start node is the data node.
- A `fork` declares `targets` naming its branch entries. A `join` declares `sources`
  naming the branch exits it waits for. These fields connect the parallel branches;
  do not replace them with extra ordinary edges from the fork or to the join.
- Omit kind-specific fields that do not apply to that node. All node ids named by
  edges, subgraph boundaries, targets and sources must exist in `nodes`.
- Every read must be written by some node, and every declared knob consumed.
- `closest_existing` must name a mode from the survey, or be 'none' if none is close.
- `inputs` names every knob that receives *data to process* (a file, a folder, text),
  as opposed to a *setting* (a threshold, a model name, a timeout). Each must be a
  declared knob with `required: true`. A mode that generates output without input data
  has an empty `inputs` list. A folder or repository the mode reads or changes is an
  input too, not only the item it processes (a repo *and* a bug report: two inputs).
- `samples` gives, for each input the brief names a sample for, that sample copied
  exactly from the brief. The smoke runs the mode on them, on protected copies. Leave
  out an input the brief gives no sample for; never invent one. Sample paths are not
  knob defaults: the mode must not default an input to the person's sample.
"""


RESEARCH_SCHEMA = """\
Write one JSON array and nothing else, one object per direction:

[{"focus": "<the question this direction answers>",
  "slug": "<a file-name-safe name for it>",
  "finding": "<what the answer is, in one paragraph>",
  "ids": ["FND-<slug>-1", "FND-<slug>-2"]}]

Rules:
- Between three and five directions for a full design, or one to three for a scoped change. The research scope is a fact set by the prepare step.
- `slug` is lower-case letters, digits and dashes only, and `research/<slug>.md` is
  where that direction's long form belongs.
- `finding` states what the answer *is*. A direction nobody could answer says so in
  the finding ("not answered: <why>") rather than being dropped or invented.
- Each finding in `research/<slug>.md` is a heading `### FND-<slug>-<n> \u2014 <the finding>`,
  numbered from 1 within the file, and `ids` lists them.
- A plan that says subagents are still working is not a plan: by the time you answer,
  the work is either done or it is not.
"""

#: Create's and edit's copy of the plan's shape: create never sizes a change, so it has
#: no scoped rule, and design's research gate makes the count advice (C36-2).
_SCOPED_COUNT_RULE = ("Between three and five directions for a full design, or one to three "
                      "for a scoped change. The research scope is a fact set by the prepare step.")
assert _SCOPED_COUNT_RULE in RESEARCH_SCHEMA
CREATE_RESEARCH_SCHEMA = RESEARCH_SCHEMA.replace(
    _SCOPED_COUNT_RULE, "Usually three to five directions; you decide how many.")

#: What the emit and review prompts show for the review gates' verdicts before any
#: gate has refused anything. A fact no gate has produced yet would otherwise reach
#: the worker as a raw ``{{qa_gate}}``, which reads as text to act on, not as "none".
#: Fast modes say instead that they run no such gate (``fast_ops.FAST_UNREFUSED``).
UNREFUSED = {
    "qa_gate": "(no review has refused anything yet)",
    "overwatch_review": "(no audit has refused anything yet)",
}

#: A slug a research file can be named by.
RESEARCH_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def survey(ctx: Any) -> dict[str, Any]:
    """What already exists, before anything is invented.

    Cheap and deterministic, and it makes "does this already exist?" a question the
    system can answer instead of a question nobody asked. Without it, `--extends` is
    the only reuse channel and it is manual.
    """
    installed: list[dict[str, Any]] = []
    for name in registry.discover_names(project_for_nodes()):
        try:
            package = registry.load(name, project_for_nodes())
        except PackageError as exc:
            installed.append({"package": name, "problem": str(exc)})
            continue
        entry: dict[str, Any] = {
            "package": name,
            "description": package.description,
            "requires": list(package.requires),
            "modes": [],
        }
        for mode_class in package.modes:
            try:
                mode = mode_class()
            except Exception as exc:
                entry["modes"].append({"name": mode_class.name, "problem": str(exc)})
                continue
            entry["modes"].append({
                "id": f"{name}/{mode_class.name}",
                "description": getattr(mode_class, "description", ""),
                "knobs": sorted(mode.parameters()),
                "nodes": sorted(mode.graph().nodes),
            })
        installed.append(entry)

    ctx.write_json("survey.json", {"packages": installed})
    summary = [f"Existing packages (each mode's knobs and nodes are in `{SURVEY_FILE}` in "
               "the run directory):"]
    for entry in installed:
        modes = ", ".join(mode.get("id") or f"{mode['name']} (unusable)"
                          for mode in entry.get("modes", ()))
        about = entry.get("description") or (f"(unusable: {entry['problem']})"
                                             if "problem" in entry else "")
        summary.append(f"- {entry['package']}: {about}"
                       + (f" Modes: {modes}." if modes else ""))
    lines = ["Existing packages and what they offer:", ""]
    for entry in installed:
        lines.append(f"- {entry['package']}: {entry.get('description', '')}")
        for mode in entry.get("modes", ()):
            if "problem" in mode:
                lines.append(f"    {mode['name']} (unusable: {mode['problem']})")
                continue
            lines.append(
                f"    {mode['id']}: knobs {_authored_knobs(mode)}; nodes {mode['nodes']}"
            )
    ctx.write_text(SURVEY_FILE, "\n".join(lines) + "\n")
    return {"survey": "\n".join(summary), "existing": [e["package"] for e in installed]}


#: The knob every agent node is given for its system prompt (`nn.Mode`'s
#: ``_auto_system_prompt_knobs``): ``<node id>__system_prompt``.
_AUTO_SYSTEM_PROMPT = "__system_prompt"


def _authored_knobs(mode: dict[str, Any]) -> list[str]:
    """A surveyed mode's knobs as the survey text lists them: without the system-prompt
    knob each agent node is given, which says nothing about what the mode offers and
    was most of the list for the large modes (survey.json keeps every knob)."""
    nodes = set(mode["nodes"])
    return [knob for knob in mode["knobs"]
            if not (knob.endswith(_AUTO_SYSTEM_PROMPT)
                    and knob[:-len(_AUTO_SYSTEM_PROMPT)] in nodes)]


#: The most times create's strategy review may send a plan back (``design_attempts``,
#: default 1 as design's ``design_review_attempts``): the person reads the strategy at
#: the gate, so a plan still wrong after that goes to them with its problems shown.
STRATEGY_SENDBACKS_CAP = 2


def review_design(ctx: Any) -> str:
    """Gate: check the intended graph before any code is written.

    Catching a bad design here is far cheaper than catching bad code at `emit`, and
    it needs no new machinery: it is the same validator the loop uses, applied to
    the design's declared nodes and knobs rather than to a built graph. Calls are not
    resolved, because the package that will define them does not exist yet.

    Only those structural problems (`_review`) send the strategy back, at most
    ``design_attempts`` times (default 1, at most `STRATEGY_SENDBACKS_CAP`); sends-back
    are counted, not visits, so a plan the person sends back at ``gate_strategy`` gets
    only the ones it has not had. Out of them, the plan goes on to the design as it is,
    and the person's gate after it shows ``Strategy review: FAIL, N unresolved`` and the
    problems on the card (``strategy_review_status``, under design's headline): the
    review never stops the run, as design's `design_ops.gate_design_review` never does.
    Research coverage is advisory, as at design's gate: a finding the strategy's
    ``findings`` field does not map to a declared node or knob, or set aside with
    ``[set-aside: reason]``, is listed on the card (``strategy_review_advisory``) and
    never costs a strategy pass (C34).
    """
    from refactory_dsh import findings_coverage
    from refactory_dsh.design_ops import _advisory_block

    raw = ctx.read_text("strategy.json")
    allowed = int(ctx.knob("design_attempts", 1))
    problems = _review(raw)
    try:
        coverage = findings_coverage.gate_problems(ctx, document='strategy.json')
    except Exception as exc:  # a strategy whose nodes or knobs are not lists (`_review`)
        coverage = [f"the findings could not be checked against the strategy: "
                    f"{type(exc).__name__}: {exc}"]
    advisories = [f"- {_finding_source(problem)}: {_finding_advisory(problem)}"
                  for problem in coverage]
    sent = int(ctx.facts.get("design_attempts_used", 0) or 0)
    report = "\n".join(f"- {problem}" for problem in problems)
    # A rewrite also shows what is advisory, to fix while it is there, as design's does.
    advisory_block = _advisory_block([line[2:] for line in advisories])
    ctx.write_text("strategy-review.txt", (report or "ok") + advisory_block + "\n")
    if problems and sent < min(allowed, STRATEGY_SENDBACKS_CAP):
        ctx.set_fact("design_attempts_used", sent + 1)
        ctx.set_fact("design_review", report + advisory_block)
        ctx.set_fact("strategy_review_status", "")
        ctx.set_fact("strategy_review_advisory", "")
        return Verdict("reloop", report)
    # Passed, or out of sends-back: the person decides at the gate after the design, its
    # card (`design_ops.design_review_status`) showing what is unresolved and advisory.
    ctx.set_fact("design_review", report or "(the intended design is coherent)")
    ctx.set_fact("strategy_review_status", strategy_review_status(problems))
    ctx.set_fact("strategy_review_advisory", "\n".join(advisories))
    _adopt_strategy_inputs(ctx, raw)
    return "proceed"


def scope_strategy_reloop(ctx: Any) -> Any:
    """Route a send-back at create's ``gate_strategy`` as design's `scope_reloop` does
    (`design_ops.route_gate_reloop`, C36-8): ``document`` revises design.md only, told so
    as design's writer is (`design_ops.DOCUMENT_REVISION`); ``approach`` (the default)
    plans again at synthesize_strategy from the research and perspectives already there;
    ``research`` redoes the research, then the perspectives (C36-3)."""
    from refactory_dsh.design_ops import DOCUMENT_REVISION, route_gate_reloop

    verdict = route_gate_reloop(ctx, ("document", "approach", "research"),
                                instructions={"document": DOCUMENT_REVISION})
    if verdict == "research":
        _supersede_research(ctx)
    return verdict


#: Where a research the person sent back for goes, so the new round writes afresh.
RESEARCH_SUPERSEDED = "research-superseded"


def _supersede_research(ctx: Any) -> None:
    """Move the research and perspectives a ``research`` send-back replaces aside, into
    ``research-superseded/<n>/``, as design's `widen_research` moves a lean round's: the
    new round writes its plans and notes afresh (`record_findings` keeps a note it finds),
    and a finding of the old round cannot read as unmapped in the new strategy."""
    root = ctx.path(RESEARCH_SUPERSEDED)
    root.mkdir(parents=True, exist_ok=True)
    target = root / str(1 + sum(1 for entry in root.iterdir() if entry.is_dir()))
    target.mkdir()
    for folder in ("research", "strategy"):
        source = ctx.path(folder)
        if source.is_dir():
            (target / folder).mkdir()
            for note in sorted(source.glob("*.md")):
                note.rename(target / folder / note.name)
    for plan in ("research-plan.json", "strategy-plan.json"):
        if ctx.exists(plan):
            ctx.path(plan).rename(target / plan)


def gate_package_design_review(ctx: Any) -> str:
    """Design's design review (`design_ops.gate_design_review`) for create and edit, with
    the owner's rule in code: a design is rewritten at most `STRATEGY_SENDBACKS_CAP`
    times, whatever ``design_review_attempts`` says (its knob bound says so too)."""
    from refactory_dsh.design_ops import gate_design_review

    return gate_design_review(ctx, max_rewrites=STRATEGY_SENDBACKS_CAP)


def check_package_claims(ctx: Any) -> dict[str, Any]:
    """Design's claims check (`design_claims.check_design_claims`) for an edit, whose
    design cites the package it revises (the run's worktree starts from it). A new
    package has no existing code to cite, so the check is skipped with that reason
    recorded, as design's modes skip a check that does not apply (C36-3)."""
    if str(ctx.facts.get("revision_of") or "").strip():
        from refactory_dsh.design_claims import check_design_claims

        return check_design_claims(ctx)
    return {"claims_check": {"skipped": CLAIMS_SKIPPED},
            "claims_check_feedback": f"(claims check skipped: {CLAIMS_SKIPPED})"}


#: The design step's and approval card's facts before they run (`prepare_create`).
DESIGN_FRONT_FACTS = {
    "design_review_feedback": "(no design review has run yet)",
    "design_review_status": "",
    "claims_check_feedback": "",
    "gate_strategy_feedback": "",
    "gate_revision_instruction": "",
}

#: Why a new package's design is not claims-checked.
CLAIMS_SKIPPED = "a new package has no existing code for its design to cite"


#: How `findings_coverage` words an unmapped finding; the card says what is missing.
_UNMAPPED_FINDING = "research/perspective finding not addressed: "


def _finding_source(problem: str) -> str:
    """Where a finding-coverage problem's finding came from, as the card labels it: a
    perspective's file (``strategy/*.md``) or the research (``research/*.md``)."""
    return "perspective" if "(from strategy/" in problem else "research"


def _finding_advisory(problem: str) -> str:
    """A finding-coverage problem as the approval card words it."""
    if problem.startswith(_UNMAPPED_FINDING):
        return ("finding not mapped to a node or knob, nor [set-aside: reason]: "
                + problem.removeprefix(_UNMAPPED_FINDING))
    return problem


def strategy_review_status(problems: list[str]) -> str:
    """What create's strategy review left unresolved, as design's
    `design_ops.design_review_status` words a review: ``Strategy review: PASS``, or
    ``Strategy review: FAIL, N unresolved`` and a ``- `` line for each structural problem
    still there when the sends-back ran out. Design's card shows it under its own
    headline, at the gate after the design (C36-3)."""
    head = (f"Strategy review: FAIL, {len(problems)} unresolved" if problems
            else "Strategy review: PASS")
    return "\n".join([head, *(f"- {problem}" for problem in problems)])


def _adopt_strategy_inputs(ctx: Any, raw_strategy: str) -> None:
    """Record the strategy's declared inputs in ``brief.json`` and the fact.

    Called whenever the strategy review lets the strategy go on: when it passes, and when
    its sends-back ran out with problems left (FAIL). Adopting on FAIL is deliberate: the
    design and the person's gate read the inputs, and the person approves or corrects
    them there, with the review's problems on the card.  ``--input``
    wins: when ``brief.json`` already carries a non-empty ``requires_input`` list
    (set by ``prepare_create`` from ``--input``), the strategy's list is ignored.
    """
    brief = ctx.read_json("brief.json", {}) or {}
    try:
        payload = json.loads(raw_strategy[raw_strategy.index("{"): raw_strategy.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    if brief.get("requires_input_source") == "--input":
        _adopt_strategy_samples(ctx, brief, payload, brief.get("requires_input") or [])
        return
    raw_inputs = payload.get("inputs")
    if raw_inputs is not None and not isinstance(raw_inputs, list):
        warnings.warn(
            f"strategy 'inputs' must be a list, got {type(raw_inputs).__name__}; ignoring",
            stacklevel=2,
        )
        return
    strategy_inputs = [str(name).strip() for name in (raw_inputs or [])
                       if isinstance(name, str) and str(name).strip()]
    if not strategy_inputs:
        if brief.get("requires_input_source") == "plan":
            # A reloop's new plan declares no inputs: drop the earlier plan's.
            brief.pop("requires_input", None)
            brief.pop("requires_input_source", None)
            brief.pop("samples", None)
            ctx.write_json("brief.json", brief)
            ctx.set_fact("requires_input", _requires_input_fact(()))
        return
    brief["requires_input"] = strategy_inputs
    brief["requires_input_source"] = "plan"
    _adopt_strategy_samples(ctx, brief, payload, strategy_inputs, source="the plan")


def _adopt_strategy_samples(ctx: Any, brief: dict[str, Any], payload: dict[str, Any],
                            inputs: list[str], *, source: str = "--input") -> None:
    """Record the plan's ``samples`` for declared inputs in ``brief.json``, and the fact.

    A sample is kept only when the brief names it whole (`_named_in`), so a plan cannot
    invent or truncate one; the smoke then runs the mode on the person's sample (on protected
    copies) rather than on a default the builder hardcoded to it (c1_1129_2130)."""
    text = str(brief.get("brief") or "")
    raw = payload.get("samples")
    samples: dict[str, str] = {}
    if isinstance(raw, dict):
        for name, value in raw.items():
            value = str(value).strip() if isinstance(value, (str, int, float)) else ""
            if name in inputs and value and _named_in(value, text):
                samples[str(name)] = value
    if samples:
        brief["samples"] = samples
    else:
        brief.pop("samples", None)
    ctx.write_json("brief.json", brief)
    ctx.set_fact("requires_input", _requires_input_fact(
        tuple(inputs), source=source, samples=samples))


def _named_in(value: str, text: str) -> bool:
    """Whether *text* names *value* whole: not as part of a longer path or word
    (``/data/repo`` is not named by ``/data/repo2``, nor ``B1`` by ``B12.txt``). A
    trailing ``/`` and sentence punctuation after it are allowed."""

    def char(at: int) -> str:
        return text[at] if 0 <= at < len(text) else " "

    def ends_here(at: int) -> bool:
        after, later = char(at), char(at + 1)
        return (after.isspace() or after in ",;:)]}\"'`>"
                or (after in ".?!" and (later.isspace() or later in ",;:)]}\"'`>")))

    start = text.find(value)
    while start != -1:
        end = start + len(value)
        before = char(start - 1)
        if (before.isspace() or before in "([{\"'`=<:") and (
                ends_here(end) or (char(end) == "/" and ends_here(end + 1))):
            return True
        start = text.find(value, start + 1)
    return False


def _brief_samples(ctx: Any) -> dict[str, str]:
    """The samples the plan took from the brief, for inputs it declared."""
    brief = ctx.read_json("brief.json", {}) or {}
    raw = brief.get("samples")
    return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}


def _smoke_samples(ctx: Any) -> dict[str, str]:
    """The knob values a smoke runs with: the brief's samples, then the person's
    ``--sample`` values, which win."""
    return {**_brief_samples(ctx), **_sample_knobs(ctx.knob("sample_knobs", ""))}


def _review(raw: str) -> list[str]:
    """What is structurally wrong with a strategy answer, one line each; [] when nothing.

    Never raises (C34): an answer of any shape -- not JSON, a field of the wrong type, an
    entry that is not an object -- is a problem the strategy is sent back for, within the
    review's cap, and then shown on the card. A crash here stopped the run, and the
    driver restarted the step: the unbounded loop the owner ruled out.
    """
    try:
        return _structural_problems(raw)
    except Exception as exc:  # a shape no check above foresaw: still the strategy's problem
        return [f"the strategy could not be reviewed: {type(exc).__name__}: {exc}"]


def _list_field(payload: dict[str, Any], field: str, problems: list[str], *,
                of_objects: bool = True) -> list[Any]:
    """``payload[field]`` as a list (absent or null is empty), its non-object entries named
    as problems and left out; a value that is not a list is a problem and reads as empty."""
    value = payload.get(field)
    if value is None:
        return []
    if not isinstance(value, list):
        problems.append(f"`{field}` must be a list, not {type(value).__name__}")
        return []
    if not of_objects:
        return value
    kept = []
    for index, entry in enumerate(value):
        if isinstance(entry, dict):
            kept.append(entry)
        else:
            problems.append(f"`{field}` entry {index + 1} must be an object, not "
                            f"{type(entry).__name__}: {_excerpt(json.dumps(entry), 80)}")
    return kept


def _structural_problems(raw: str) -> list[str]:
    from refactory_dsh.nn import Graph, Knob, validate

    raw = str(raw or "")
    try:
        payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError) as exc:
        return [f"the strategy answer is not a JSON object: {exc}"]
    if not isinstance(payload, dict):
        return ["the strategy answer is not a JSON object"]

    problems: list[str] = []
    considered = _list_field(payload, "considered", problems, of_objects=False)
    if len(considered) < 2:
        problems.append(
            f"only {len(considered)} approach was considered; a choice needs at least two"
        )
    for field in ("chosen", "why", "score"):
        if not str(payload.get(field) or "").strip():
            problems.append(f"the strategy says nothing about {field!r}")

    existing = set(ctx_existing())
    closest = str(payload.get("closest_existing") or "none")
    if closest != "none" and closest not in existing:
        problems.append(
            f"closest_existing names {closest!r}, which is not an installed mode; "
            f"known: {sorted(existing)}"
        )

    knobs: dict[str, Knob] = {}
    for entry in _list_field(payload, "knobs", problems):
        try:
            knobs[str(entry["name"])] = Knob.from_spec({
                "default": entry.get("default"),
                "kind": entry.get("kind", "float"),
                "lo": entry.get("lo"),
                "hi": entry.get("hi"),
                "enum": entry.get("enum") or [],
                "frozen": entry.get("frozen", False),
                "description": entry.get("description", ""),
            })
        except Exception as exc:
            problems.append(f"knob {entry.get('name')!r} is not valid: {exc}")
    if not knobs:
        problems.append("the strategy declares no knobs, so there is nothing to optimize")

    nodes = _list_field(payload, "nodes", problems)
    unnamed = [index + 1 for index, node in enumerate(nodes) if "id" not in node]
    if unnamed:
        problems.append(f"`nodes` entr{'y' if len(unnamed) == 1 else 'ies'} "
                        f"{', '.join(map(str, unnamed))} name{'s' if len(unnamed) == 1 else ''} "
                        "no `id`")
    edges = _list_field(payload, "edges", problems)
    try:
        graph = Graph.from_state({
            "start": str(payload.get("start") or ""),
            "nodes": {str(n["id"]): n for n in nodes if "id" in n},
            "edges": edges,
        })
    except Exception as exc:
        return problems + [f"the declared graph does not build: {exc}"]

    try:
        issues = validate(graph, {name: knob.default for name, knob in knobs.items()},
                          declared_knobs=knobs, resolve_calls=False)
    except Exception as exc:
        return problems + [f"the declared graph cannot be checked: {exc}"]
    problems.extend(str(issue) for issue in issues)
    return problems


def ctx_existing() -> list[str]:
    """The installed mode ids, for a design to be compared against."""
    ids: list[str] = []
    for name in registry.discover_names(project_for_nodes()):
        try:
            package = registry.load(name, project_for_nodes())
        except PackageError:
            continue
        ids.extend(package.ids())
    return ids


def _package_relative(relative: str, name: str) -> str:
    """One emit path, as a path inside the package's own directory.

    The prompt asks for a path relative to the package root, and a model that reads
    "relative" as "relative to the checkout" answers with
    `refactory/refactory_packages/<name>/mode.py`. Joined onto the package root, that
    nests the package inside itself and the mistake surfaces four directories away as
    "__init__.py is missing". The prefix is stripped rather than accepted as a nesting,
    and a path that cannot be made package-relative is refused by name instead of
    written somewhere nobody looks.
    """
    from pathlib import PurePosixPath

    if refusal := unprintable_refusal(str(relative)):
        raise ValueError(refusal)
    raw = str(relative).replace("\\", "/").strip()
    parts = [part for part in PurePosixPath(raw).parts if part not in ("", ".")]
    if raw.startswith("/") or not parts:
        raise ValueError(
            f"the emit answer names {relative!r}, which is not a path inside the "
            f"package; write it relative to the package root, e.g. `mode.py`"
        )
    # Longest first, so `refactory/refactory_packages/<name>/x.py` loses the whole
    # prefix and `<name>/x.py` only its own.
    for prefix in (
        ("refactory", "refactory_packages", name),
        (".factory", "packages", name),
        ("refactory_packages", name),
        ("refactory", "refactory_packages"),
        (".factory", "packages"),
        (name,),
    ):
        if tuple(parts[: len(prefix)]) == prefix:
            parts = parts[len(prefix):]
            break
    if not parts or ".." in parts:
        raise ValueError(
            f"the emit answer names {relative!r}, which does not resolve to a file "
            f"inside the package root; write paths relative to it, e.g. `mode.py`"
        )
    return str(PurePosixPath(*parts))


def _baseline_root(staging_root: Path) -> Path:
    """The untouched copy of the source package for a staged package root."""
    return Path(staging_root).parent.parent.parent / SOURCE_BASELINE


def _dropped_link_warning(package: str, link: str) -> str:
    return (f"the symlink {link!r} in package {package!r} points outside the package, so "
            "the edit left it out; restore it if the package needs it")


def _copy_package(source: Path, target: Path) -> list[str]:
    """Copy a package's files from ``source`` into ``target``; return the links dropped.

    A symlink is never copied as the file it points at. One that stays inside the
    package -- relative, and resolving to a path under ``source`` -- is recreated as the
    same link; one that leaves the package (absolute, escaping, or dangling) is dropped,
    as it was when an edit kept only the files it wrote. Bytecode caches are skipped.
    """
    source, target = Path(source), Path(target)
    inside = source.resolve()
    dropped: list[str] = []
    target.mkdir(parents=True, exist_ok=True)
    for directory, dirnames, filenames in os.walk(source):
        here = Path(directory)
        dirnames[:] = [name for name in dirnames if name != "__pycache__"]
        for name in [*dirnames, *filenames]:
            path = here / name
            relative = path.relative_to(source)
            if (target / relative).is_symlink():
                (target / relative).unlink()  # never write through a link already there
            if path.is_symlink():
                link = os.readlink(path)
                resolved = path.resolve()
                if (os.path.isabs(link) or not resolved.exists()
                        or not resolved.is_relative_to(inside)):
                    dropped.append(str(relative))
                else:
                    (target / relative).parent.mkdir(parents=True, exist_ok=True)
                    os.symlink(link, target / relative)
                if name in dirnames:
                    dirnames.remove(name)  # a linked folder is the link, not its files
            elif name in dirnames:
                (target / relative).mkdir(parents=True, exist_ok=True)
            elif not name.endswith(".pyc"):
                (target / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target / relative)
    return sorted(dropped)


def materialise(ctx: Any) -> dict[str, Any]:
    """Turn the emit agent's answer into a package directory.

    The package is the one the run started from with the answer applied: every file
    the answer writes replaces or adds that file, every ``===DELETE:`` removes one, and
    every other file of the starting package -- its README, its data, anything that is
    not Python -- is kept. A create starts from nothing, so it holds what was written.
    """
    answer = ctx.read_text("emit.txt")
    try:
        files, deletes = parse_emission(answer)
    except ValueError as exc:
        if isinstance(exc, BuildLoopStop):
            raise  # not a refusal — re-raise the stop
        from refactory_dsh.repo_change import _count_refusal
        return _count_refusal(ctx, exc)
    if not files and not deletes:
        raise ValueError(
            "the answer contained no '===FILE: <name>===' blocks, so there is "
            "nothing to write"
        )
    name = str(ctx.facts["name"])
    # Every path is placed before anything is removed or written, and a path that cannot be
    # placed goes back to emit like a malformed header rather than ending the run.
    try:
        placed = {relative: _package_relative(relative, name) for relative in files}
        removed = {relative: _package_relative(relative, name) for relative in deletes}
    except ValueError as exc:
        from refactory_dsh.repo_change import _count_refusal
        return _count_refusal(ctx, exc)
    # When the run has a staging directory (from prepare_create), write there
    # instead of the shared .factory/packages/<name>/.
    staging_root = ctx.facts.get("package_root")
    if staging_root:
        root = Path(staging_root)
        baseline: Path | None = _baseline_root(root)
    else:
        # Written in place, without `prepare_create` (a caller that registers nothing):
        # there is no source package to start from, so the directory is cleared and holds
        # what the answer writes, as a create does. Never what an earlier answer left.
        root = registry.workspace_root(project_for_writes(workdir=ctx.workdir)) / name
        baseline = None
    # The files the answer starts from: the source package for a staged edit, never an
    # earlier attempt's output; nothing for a create or a write in place.
    start = baseline if baseline is not None and baseline.is_dir() else None
    present = {
        str(path.relative_to(start)) for path in start.rglob("*")
        if path.is_file() and "__pycache__" not in path.relative_to(start).parts
    } if start is not None and start.is_dir() else set()
    try:
        for relative, inside in removed.items():
            if inside in placed.values():
                raise ValueError(
                    f"the answer both writes and deletes {relative!r}; keep one of them"
                )
            if inside not in present:
                raise ValueError(
                    f"the answer deletes {relative!r}, which the package does not have; "
                    f"its files are: {', '.join(sorted(present)) or '(none)'}"
                )
    except ValueError as exc:
        from refactory_dsh.repo_change import _count_refusal
        return _count_refusal(ctx, exc)
    if root.is_symlink() or root.is_file():
        root.unlink()
    elif root.exists():
        shutil.rmtree(root)
    if start is not None:
        # The baseline holds only the package's own files and links (`_copy_package`).
        shutil.copytree(start, root, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
    root.mkdir(parents=True, exist_ok=True)
    for inside in removed.values():
        (root / inside).unlink()
    written: list[str] = []
    for relative, content in files.items():
        inside = placed[relative]
        refuse_truncated(Path(inside), content)
        target = root / inside
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{relative!r} escapes the package directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        written.append(inside)
    kept = sorted(present - set(written) - set(removed.values()) - {registry.ORIGIN})
    # What the writer records about where this came from, which outranks anything a
    # generated manifest claims about itself.
    (root / ".origin.json").write_text(
        json.dumps(
            {
                "origin": "create-mode",
                "ref": "",
                "trust": "generated",
                "at": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    # When staging, make the staged package importable for validation.
    staging_root = ctx.facts.get("package_root")
    if staging_root:
        staging_base = Path(staging_root).parent.parent.parent  # up from .factory/packages/<name>
        registry.install_workspace(project_for_nodes(), project_override=staging_base)
    else:
        registry.install_workspace(project_for_nodes())
    ctx.write_json(f"{STAGING}/manifest.json", {
        "package": name, "files": sorted(written), "kept": kept,
        "deleted": sorted(removed.values()),
    })
    cleared = {"emission_refused": ""} if ctx.facts.get("emission_refused") else {}
    reset_refusals = {"consecutive_refusals": 0} if ctx.facts.get("consecutive_refusals") else {}
    return {"package_path": str(root), "files": sorted(written), **cleared, **reset_refusals}


def parse_files(answer: str) -> dict[str, str]:
    """Split an answer into ``path -> source`` blocks (its deletions are left out)."""
    return parse_emission(answer)[0]


def parse_emission(answer: str) -> tuple[dict[str, str], list[str]]:
    """Split an answer into its whole files and the paths it deletes.

    ``===FILE: <path>===`` is followed by the file's full contents. ``===DELETE:
    <path>===`` stands alone: a deletion takes no text, and a path may not be both
    written and deleted.
    """
    for line in answer.splitlines():
        if line.startswith("===EDIT:"):
            raise ValueError(
                f"this mode takes whole files only (===FILE: <path>===, or "
                f"===DELETE: <path>=== to remove one); got: {line!r}"
            )
        if line.startswith(("===FILE:", "===DELETE:")) and BLOCK_MARKER.fullmatch(line) is None:
            raise ValueError(
                f"malformed emission header: {line!r}; "
                "a path may contain any characters except whitespace, '=', "
                "backtick, or quotes"
            )
    files: dict[str, str] = {}
    deletes: list[str] = []
    matches = list(BLOCK_MARKER.finditer(answer))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(answer)
        body = answer[match.end() : end].strip("\n")
        kind, path = match.group(1), match.group(2)
        if kind == "FILE":
            files[path] = body + "\n"
        elif body.strip():
            raise ValueError(
                f"the ===DELETE: block for {path} has text after it; a deletion takes "
                "none, so put the next header on the line after it"
            )
        elif path not in deletes:
            deletes.append(path)
    if both := sorted(set(files) & set(deletes)):
        raise ValueError(f"the answer both writes and deletes {', '.join(both)}; keep one")
    return files, deletes


def validate(ctx: Any) -> str:
    """Gate: import the staged package and say whether it is a usable mode.

    Every reason is written out and fed back into the next emit prompt, because a
    model that is told exactly which line broke can fix it in one attempt.
    """
    refused = str(ctx.facts.get("emission_refused") or "")
    if refused:
        detail = f"materialise could not apply emit.txt, so nothing was checked: {refused}"
        ctx.write_text("validation.txt", detail + "\n")
        ctx.set_fact("validation", detail)
        return Verdict("reloop", detail)
    name = str(ctx.facts["name"])
    attempts = int(ctx.knob("attempts", 3))
    # When the package is staged (prepare_create), the project for validation is
    # the staging base, not the shared checkout.
    staging_root = ctx.facts.get("package_root")
    staging_project = Path(staging_root).parent.parent.parent if staging_root else None
    requirements = package_requirements(ctx)
    try:
        problems = check_package(
            name, project_override=staging_project,
            requires_input=declared_inputs(ctx.knob("requires_input", "")), **requirements)
    except Exception as exc:
        problems = [f"{type(exc).__name__}: {exc}"]

    used = int(ctx.facts.get("attempts_used", 0)) + 1
    if not problems:
        ctx.write_text("validation.txt", "ok\n")
        ctx.set_fact("validation", "(the previous attempt validated)")
        return "proceed"
    report = "\n".join(f"- {problem}" for problem in problems)
    ctx.write_text("validation.txt", report + "\n")
    ctx.set_fact("validation", report)
    if used >= attempts:
        raise ValueError(
            f"the package {name!r} still does not work after {used} attempt(s):\n{report}"
        )
    ctx.set_fact("attempts_used", used)
    return Verdict("reloop", report)


def bindings_from_brief(brief: dict[str, Any]) -> tuple[list[str], bool] | None:
    """The Task refs and whether a data node is required, as ``brief.json`` records them;
    None for a brief from before it recorded them."""
    if "task_refs" in brief:
        return list(brief["task_refs"]), bool(brief.get("data_node"))
    if brief.get("task_ref") or brief.get("single_shot"):
        # Preserve an explicit directive already saved by an older prepare node.
        task_refs = [str(brief["task_ref"])] if brief.get("task_ref") else []
        return task_refs, bool(brief.get("data_node")) or bool(task_refs)
    return None


def package_requirements(ctx: Any) -> dict[str, Any]:
    """What `check_package` holds the run's package to, as keyword arguments: the Task
    refs and data node the brief asks for, and whether the package is new (a README
    problem blocks only a new one). The declared inputs are the caller's to add."""
    brief = ctx.read_json("brief.json", {}) or {}
    found = bindings_from_brief(brief)
    if found is None:
        # Saved authoring runs before this metadata existed still inherit their source.
        revision = str(ctx.facts.get("revision_of") or brief.get("mode") or "")
        task_refs, requires_data = _required_bindings(ctx, revision)
        requires_data = requires_data or bool(brief.get("data_node"))
    else:
        task_refs, requires_data = found
    return {
        # The same implication `prepare` publishes as a fact: naming a Task is
        # what asks for a data node, so the gate checks for one either way.
        "requires_data_node": requires_data,
        "requires_task_refs": tuple(task_refs),
        "is_new": not bool(str(ctx.facts.get("revision_of") or "").strip()),
    }


def _evict(module_name: str) -> None:
    """Drop a package and its submodules from the import cache.

    A regenerated package must not be judged by the module object an earlier
    attempt left behind: the whole point of the loop is that the second attempt is
    a different program.
    """
    for cached in [
        name
        for name in sys.modules
        if name == module_name or name.startswith(module_name + ".")
    ]:
        del sys.modules[cached]


def _requires_input_fact(inputs: tuple[str, ...] | list[str], *, source: str = "",
                         samples: dict[str, str] | None = None) -> str:
    """The ``requires_input`` fact text for a list of input names."""
    if not inputs:
        return (
            "No specific inputs were named. If this mode takes input data (a file, "
            "folder, text, or other data to process rather than a setting to "
            "configure), declare each such knob with `required=True` so the "
            "empty-input validation can verify the mode stops when its input is "
            "missing. A knob for a configuration file, reference database, or "
            "output location should not be required."
        )
    source_note = f" (from {source})" if source else ""
    return (
        f"The brief says this mode takes these as input{source_note}: "
        + ", ".join(f"`{name}`" for name in inputs)
        + ". It must receive each one as a declared knob named after it, or by "
        "reading a file under that name from the run directory. A mode that "
        "hardcodes a fixture instead of accepting the input is refused by "
        "validation."
        + (
            " The smoke runs the mode with these samples from the brief, on copies: "
            + ", ".join(f"`{name}` = `{value}`" for name, value in samples.items())
            + ". Do not use them as knob defaults, and never change the input the "
            "mode is given in place: work on a copy inside the run directory."
            if samples else ""
        )
    )


def declared_inputs(raw: Any) -> tuple[str, ...]:
    """The inputs a brief declared, from the comma-separated knob a run carries.

    A name, not a sentence: the check is whether the produced mode has a *way to
    receive* it — a knob named after it, or a read under that name — so the name has
    to be something a knob or a file could be called. Anything shorter than three
    characters is refused rather than accepted, because `"a" in "package_path"` is not
    a check.
    """
    names = tuple(
        part.strip() for part in str(raw or "").replace(";", ",").split(",") if part.strip()
    )
    for name in names:
        if len(name) < 3:
            raise ValueError(
                f"required input {name!r} is too short to check; name it the way a knob "
                "or a file would be named, e.g. `package` or `source_tree`"
            )
    return names


def baked_item_problems(root: Path) -> list[str]:
    """Every place a package bakes item data into its graph instead of reading it.

    A data node is the harness's input port. Its items come from the Task it binds or
    from the `source_path`/`source_format` it names, loaded at run time by
    :func:`refactory_dsh.nn.executor.load_items`; `inline_items` is read first by that
    loader, so a package that sets it never reads the run's items at all. That is the
    same failure as hardcoding one sample, one level up. The check reads the source
    because the driver must not import model-written code, and it names the file and
    line so the emit step can act on it.
    """
    import ast

    problems: list[str] = []
    seen: set[tuple[str, int]] = set()
    for path in sorted(Path(root).rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except (SyntaxError, OSError):
            # `ast_check` already reports a file that does not parse.
            continue
        for node in ast.walk(tree):
            baked = (
                isinstance(node, ast.keyword) and node.arg == BAKED_ITEMS_KEY
            ) or (
                isinstance(node, ast.Dict)
                and any(
                    isinstance(key, ast.Constant) and key.value == BAKED_ITEMS_KEY
                    for key in node.keys
                )
            )
            if not baked:
                continue
            where = (path.name, int(getattr(node, "lineno", 0)))
            if where in seen:
                continue
            seen.add(where)
            problems.append(
                f"{where[0]}:{where[1]} bakes a fixed item list into the graph with "
                f"`{BAKED_ITEMS_KEY}`; a data node takes the items of the class of work "
                "from the Task it binds or from the `source_path` it names, loaded at "
                "run time, so the harness can be fed any item and not only the ones the "
                "authoring run seeded"
            )
    return problems


def _empty_literal(value: Any) -> bool:
    """Whether a source expression is a literal that names nothing.

    A keyword the emit step writes as `task_ref=""` or `source_path=""` names no
    source; an expression it computes at import time is left alone, because the
    driver cannot evaluate it and the graph-level checks still run.
    """
    import ast

    return isinstance(value, ast.Constant) and not str(value.value or "").strip()


def _names_a_run_time_source(fields: dict[str, Any]) -> bool:
    """Whether a data node's own fields feed it from a Task or a source."""
    task_ref = fields.get("task_ref")
    if task_ref is not None and not _empty_literal(task_ref):
        return True
    source_path = fields.get("source_path")
    source_format = fields.get("source_format")
    if source_path is None or source_format is None:
        return False
    return not _empty_literal(source_path) and not _empty_literal(source_format)


def unfeedable_data_node_problems(root: Path) -> list[str]:
    """Every data node that names no way to be fed at run time.

    A data node is the harness's input port, and the executor feeds it from the Task
    it binds or from the `source_path` and `source_format` it names. A node that
    declares neither iterates nothing however much the class of work holds, so the
    port is closed and the harness is not a harness. The check reads the source
    because the driver must not import model-written code, and it judges only a
    `Node(...)` call whose kind is the literal `"data"`: a node built by a helper is
    left to the graph-level checks.
    """
    import ast

    problems: list[str] = []
    for path in sorted(Path(root).rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except (SyntaxError, OSError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if ast.unparse(node.func).rsplit(".", 1)[-1] != "Node":
                continue
            kind = ""
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
                kind = str(node.args[1].value)
            for keyword in node.keywords:
                if keyword.arg == "kind" and isinstance(keyword.value, ast.Constant):
                    kind = str(keyword.value.value)
            if kind != "data":
                continue
            fields = {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
            if _names_a_run_time_source(fields):
                continue
            line = int(getattr(node, "lineno", 0))
            problems.append(
                f"{path.name}:{line} declares a `data` node that names no way to be fed "
                "at run time; it takes the items of the class of work from `task_ref`, "
                "or from `source_path` with a `source_format` of `directory`, `jsonl` "
                "or `csv`, so the harness can be fed from outside the package"
            )
    return problems


def readme_problems(root: Path) -> list[str]:
    """Every reason a package's README is not fit for admission (C13).

    A package must carry a ``README.md`` covering what it does, how to run it,
    its outputs and its limits. Only presence and the four headings are checked
    here; judging the prose is C10's job.  Code blocks are stripped so a fenced
    example with a ``# comment`` is never mistaken for a heading.  The document
    title (the first ``#`` heading) counts toward "what it does" only when body
    text follows it.  Patterns match whole words so "Input files" does not count
    as outputs (the "file" pattern was removed), and a heading with no body text
    under it does not satisfy a section.  "Files written" and "Writes" both count
    as outputs.  "Running", "Running the mode" and "Quickstart" count as
    how-to-run.
    """
    import re

    readme_path = root / "README.md"
    if not readme_path.is_file():
        return [
            "the package has no README.md; every package needs one covering "
            "what it does, how to run it, its outputs and its limits"
        ]
    try:
        text = readme_path.read_text(errors="replace")
    except OSError as exc:
        return [f"the README at {readme_path} could not be read: {exc}"]
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    stripped = re.sub(r"~~~.*?~~~", "", stripped, flags=re.DOTALL)

    heading_re = re.compile(r"^(#{1,4})\s+(.+)", re.MULTILINE)
    all_headings = list(heading_re.finditer(stripped))
    title = all_headings[0].group(2).strip().lower() if all_headings else ""

    def _body_after(match_idx: int) -> str:
        m = all_headings[match_idx]
        rest = stripped[m.end():]
        nxt = heading_re.search(rest)
        between = rest[:nxt.start()] if nxt else rest
        return between.strip()

    has_body_after_title = bool(title and all_headings and _body_after(0))

    def _word_match(pat: str, heading_text: str) -> bool:
        return bool(re.search(r"(?<!\w)" + re.escape(pat) + r"s?(?!\w)", heading_text))

    missing: list[str] = []
    for label, patterns in README_REQUIRED_SECTIONS:
        matched = False
        for idx, m in enumerate(all_headings):
            h = m.group(2).strip().lower()
            if any(_word_match(pat, h) for pat in patterns):
                if _body_after(idx):
                    matched = True
                    break
        if not matched and label == "what it does" and title and has_body_after_title:
            matched = True
        if not matched:
            missing.append(label)
    if missing:
        return [
            f"the README is missing sections on: {', '.join(missing)}; every package's "
            "README must cover what it does, how to run it, its outputs and its limits"
        ]
    return []


#: How a README documents running a package's mode: the only form the CLI has.
RUN_COMMAND_FORM = "refactory ceo {name}/<mode> --knob <name>=<value>"


#: Where a documented command starts: after a ``$`` prompt, ``VAR=value`` settings and
#: ``uv run``, the word ``refactory`` and something after it.
_COMMAND_START = re.compile(
    r"^\s*(?:[$>]\s*)?(?:[A-Za-z_][A-Za-z0-9_]*=\S*\s+)*(?:uv\s+run\s+|uvx\s+)?"
    r"(refactory\s+\S.*)$")

#: The shell operators a documented command ends at: what follows is another command, a
#: pipe or a redirection, never the command's own arguments.
_SHELL_PUNCTUATION = "();<>|&"


def readme_argv(command: str) -> list[str] | None:
    """The arguments of a documented ``refactory ...`` command, as a shell would read them:
    a ``# comment`` and everything from the first ``|``, ``;``, ``&&`` or redirection on
    are dropped, a ``<placeholder>`` is one value, an optional ``[...]`` part and a
    trailing ``...`` are left out. None for a line no shell could read (an unbalanced
    quote, an apostrophe in prose)."""
    import re
    import shlex

    lexer = shlex.shlex(re.sub(r"<[^<>\n]*>", "VALUE", command), posix=True,
                        punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return None
    argv: list[str] = []
    optional = False
    for token in tokens:
        if optional or token.startswith("["):
            optional = not token.endswith("]")
            continue
        if all(char in _SHELL_PUNCTUATION for char in token):
            if argv and argv[-1].isdigit():
                argv.pop()  # the `2` of `2>&1`
            break
        if token not in ("...", "\u2026"):
            argv.append(token)
    return argv[1:]


def readme_commands(text: str) -> list[str]:
    """Every ``refactory ...`` command a README shows: a line of a fenced code block, or
    an inline code span, that starts with ``refactory`` (after a ``$`` prompt, ``uv run``
    or ``VAR=value`` settings). A line ending in ``\\`` continues on the next."""
    import re

    lines: list[str] = []
    for block in re.findall(r"(?:```|~~~)[^\n]*\n(.*?)(?:```|~~~)", text, flags=re.DOTALL):
        joined = re.sub(r"\\\n\s*", " ", block)
        lines.extend(joined.splitlines())
    prose = re.sub(r"(?:```|~~~).*?(?:```|~~~)", "", text, flags=re.DOTALL)
    lines.extend(re.findall(r"`([^`\n]+)`", prose))
    found: list[str] = []
    for line in lines:
        command = _COMMAND_START.match(line)
        if command:
            found.append(command.group(1).strip())
    return list(dict.fromkeys(found))


def readme_command_problems(root: Path, name: str, modes: dict[str, list[str]] | None, *,
                            required: bool = False) -> list[str]:
    """Every documented run command in the package's README that is not a real refactory
    invocation of one of its modes (C33): parsed by the CLI's own parser, then a
    ``refactory ceo <package>/<mode>`` (or ``optimize``) is held to this package, a mode
    it has and knobs that mode declares. ``required`` (a new package): a README that shows
    no ``refactory ceo {name}/<mode>`` command is refused too. ``modes`` maps each
    ``<package>/<mode>`` to its knobs (the sandboxed check's); without it only the parse
    is checked."""
    import contextlib
    import io

    from refactory_dsh import cli

    readme = Path(root) / "README.md"
    if not readme.is_file():
        return []
    form = RUN_COMMAND_FORM.format(name=name)
    problems: list[str] = []
    runs = 0
    for command in readme_commands(readme.read_text(errors="replace")):
        argv = readme_argv(command)
        if not argv:
            continue  # no shell could read it, or a bare `refactory` mentioned in prose
        errors = io.StringIO()
        try:
            with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(io.StringIO()):
                args = cli.build_parser().parse_args(argv)
        except SystemExit as stopped:
            said = errors.getvalue().strip().splitlines()
            if stopped.code == 0 or (said and "the following arguments are required" in said[-1]):
                # `refactory --help`, or a verb named in prose without its target:
                # `refactory ceo`, `refactory ceo --mode create`.
                continue
            problems.append(f"the README's command `{command}` is not a refactory command"
                            f"{f' ({said[-1]})' if said else ''}; document running the mode "
                            f"as `{form}`")
            continue
        verb = getattr(args, "verb", "")
        if verb == "ceo":
            target = next((t for t in (args.what, args.mode) if "/" in t and " " not in t), "")
        elif verb == "optimize":
            target = args.mode
        else:
            continue
        if not target:
            continue
        package, _, mode = target.partition("/")
        if package != name:
            problems.append(f"the README's command `{command}` runs {target}, not a mode of "
                            f"this package ({name}); document `{form}`")
            continue
        if modes is not None and target not in modes:
            problems.append(f"the README's command `{command}` runs {target}, which the package "
                            f"does not have: {', '.join(sorted(modes)) or '(no modes)'}")
            continue
        if verb != "ceo":
            continue
        runs += 1
        for setting in getattr(args, "knob", None) or []:
            knob, separator, _value = setting.partition("=")
            if not separator:
                problems.append(f"the README's command `{command}` passes --knob {setting}; a "
                                "knob is set as --knob <name>=<value>")
            elif modes is not None and knob not in modes[target]:
                problems.append(f"the README's command `{command}` sets the knob {knob!r}, which "
                                f"{target} does not declare: "
                                f"{', '.join(modes[target]) or '(no knobs)'}")
    if required and not runs:
        problems.append(f"the README shows no command that runs the mode: document it as "
                        f"`{form}`, with the knobs it needs (there is no `refactory run`)")
    return problems


def check_package(
    name: str,
    *,
    requires_data_node: bool = False,
    requires_task_ref: str = "",
    requires_task_refs: tuple[str, ...] = (),
    requires_input: tuple[str, ...] = (),
    project_override: Path | None = None,
    is_new: bool = True,
    requires_adversarial: bool = False,
) -> list[str]:
    """Everything wrong with a staged package, as a list of reasons.

    A generated package is **never imported here**. It is parsed, and then every
    semantic check — the name, the ops modules, each mode's construction, its score
    and its knobs, every validator rule — runs in a subprocess, because loading a
    package is executing it and the model's code has no business running in the
    driver. See :func:`refactory_dsh.sandbox.verify_sandboxed`.

    The two checks are both run rather than the first that fires: the retry prompt
    is more useful the more of the truth it carries, and parsing and semantics
    catch different things.

    ``project_override``, when given, is the directory whose ``.factory/packages/``
    holds the staged package (e.g. the per-run staging base).  Without it, the
    shared project checkout is used.

    The README's run commands are held to the CLI (`readme_command_problems`; a new
    package must show one), and the package's adversarial cases (`adversarial.FILE`) to
    their declaration, which ``requires_adversarial`` makes required (C33).
    """
    from refactory_dsh import sandbox

    shared_project = project_for_nodes() if project_override else None
    project = project_override or project_for_nodes()
    if shared_project:
        registry.install_workspace(shared_project, project_override=project)
    else:
        registry.install_workspace(project)
    root = registry.workspace_root(project) / name
    if not root.is_dir():
        return [f"no directory at {root}"]
    problems: list[str] = []
    for required in REQUIRED_FILES:
        if not (root / required).exists():
            problems.append(
                sandbox.missing_init(root)
                if required == "__init__.py"
                else f"{required} is missing from the package root {root}; a package needs one"
            )
    if problems:
        return problems

    problems.extend(sandbox.ast_check(name, project))
    if any("does not parse" in problem for problem in problems):
        # Nothing further can be learned from a file that is not valid Python.
        return problems
    # Read before the graph is loaded: a harness whose items are baked in, or whose
    # input port names nothing, is refused for the same reason a hardcoded sample is,
    # and the emit step can fix the source.
    problems.extend(baked_item_problems(root))
    problems.extend(unfeedable_data_node_problems(root))
    readme_issues = readme_problems(root)
    if is_new:
        problems.extend(readme_issues)
    elif readme_issues:
        from refactory_dsh import target_guard
        target_guard.warn(f"README (non-blocking): {'; '.join(readme_issues)}")

    checked = sandbox.verify_sandboxed(
        name,
        project=project,
        shared_project=shared_project,
        requires_data_node=requires_data_node,
        requires_task_ref=requires_task_ref,
        requires_task_refs=requires_task_refs,
        requires_input=requires_input,
        is_new=is_new,
    )
    problems.extend(checked.payload.get("problems") or [])
    from refactory_dsh import adversarial
    modes = checked.payload.get("modes") if checked.ok else None
    problems.extend(readme_command_problems(root, name, modes, required=is_new))
    problems.extend(adversarial.problems(root, required=requires_adversarial, modes=modes,
                                         package=name))
    for cap_warning in checked.payload.get("warnings") or []:
        from refactory_dsh import target_guard
        target_guard.warn(f"cap (non-blocking): {cap_warning}")
    if not checked.ok and not problems:
        return [checked.problem() or "the structural check could not be run"]
    return problems


def install_conflict(ctx: Any, project: Path, kept: str) -> None:
    """Refuse when the shared package changed since this run's prepare; ``kept`` says
    where this run's work is kept for inspection.

    The shared ``.factory/packages/<name>/`` must be as ``prepare_create`` recorded it
    (``source_hash``, ``source_existed``), including not existing when it did not; an
    edit into a new name also needs its source package unchanged, and its destination
    as recorded (``dest_hash``, ``dest_existed``). The refusal names the other run (read
    from ``.origin.json``).

    Reloop safety: when the shared package's ``.origin.json`` names this run, it is this
    run's own earlier registration, and replacing it is the intended behaviour.
    """
    name = str(ctx.facts["name"])
    shared = registry.workspace_root(project) / name
    source_hash = ctx.facts.get("source_hash", "")
    source_existed = ctx.facts.get("source_existed", source_hash != "")
    own_run_id = _invocation_run_id(ctx.workdir)
    # When editing from a different source package, verify the source
    # hasn't changed since prepare recorded its hash.
    _revision_of_fact = str(ctx.facts.get("revision_of") or "")
    _source_pkg = _revision_of_fact.split("/")[0] if _revision_of_fact else ""
    if _source_pkg and _source_pkg != name:
        source_loc = registry.workspace_root(project) / _source_pkg
        if source_existed:
            if source_loc.exists():
                current_source = _dir_hash(source_loc)
                if current_source != source_hash:
                    other_run = _origin_run_id(source_loc)
                    other_info = f" (registered by run {other_run})" if other_run else ""
                    raise ValueError(
                        f"the source package {_source_pkg!r} changed since this run's "
                        f"prepare (hash {source_hash[:12]} -> {current_source[:12]})"
                        f"{other_info}; another run registered it first. This run's "
                        f"package is kept at {kept} for inspection."
                    )
            else:
                raise ValueError(
                    f"the source package {_source_pkg!r} existed when this run's "
                    f"prepare ran, but it is gone now; another run deleted it. "
                    f"This run's package is kept at {kept} "
                    f"for inspection."
                )
        # For the destination check below: use the destination's recorded
        # state from prepare, not the source's.  An edit whose destination
        # already existed at prepare must not be falsely refused.
        source_hash = ctx.facts.get("dest_hash", "")
        source_existed = ctx.facts.get("dest_existed", False)
    if shared.exists():
        current = _dir_hash(shared)
        # A reloop: this run already registered the package on a previous
        # iteration.  The origin stamp written by _stamp_origin_run_id
        # identifies the registering run, so a match means the shared
        # package is ours and safe to overwrite.
        if _origin_run_id(shared) != own_run_id:
            if not source_existed:
                # Package did not exist at prepare but now does: another run created it.
                other_run = _origin_run_id(shared)
                other_info = f" (registered by run {other_run})" if other_run else ""
                raise ValueError(
                    f"the shared package {name!r} did not exist when this run's prepare "
                    f"ran, but it exists now{other_info}; another run registered it first. "
                    f"This run's package is kept at {kept} for inspection."
                )
            if current != source_hash:
                other_run = _origin_run_id(shared)
                other_info = f" (registered by run {other_run})" if other_run else ""
                raise ValueError(
                    f"the shared package {name!r} changed since this run's prepare "
                    f"(hash {source_hash[:12]} -> {current[:12]}){other_info}; another run "
                    f"registered it first. This run's package is kept at "
                    f"{kept} for inspection."
                )
    elif source_existed:
        raise ValueError(
            f"the shared package {name!r} existed when this run's prepare ran, "
            f"but it is gone now; another run deleted it. "
            f"This run's package is kept at {kept} for inspection."
        )


def swap_in(source: Path, shared: Path) -> None:
    """Put a copy of ``source`` at ``shared`` atomically: copy it to a sibling temporary
    directory, rename the old package aside, rename the new one in, then delete the old.
    A failure part way puts the old package back."""
    import tempfile

    name = shared.name
    shared.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=shared.parent))
    old_aside: Path | None = None
    try:
        dest = temp / name
        # Links stay links: the staged package holds only links inside itself.
        shutil.copytree(source, dest, symlinks=True)
        if shared.exists():
            old_aside = shared.with_name(f".{name}-old-{os.getpid()}")
            shared.rename(old_aside)
        dest.rename(shared)
    except BaseException:
        # Roll back: if we moved the old aside, put it back.
        if old_aside is not None and old_aside.exists() and not shared.exists():
            old_aside.rename(shared)
        raise
    finally:
        if old_aside is not None and old_aside.exists():
            shutil.rmtree(old_aside, ignore_errors=True)
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)


def register(ctx: Any) -> dict[str, Any]:
    """Confirm the registry now sees the package under its own name.

    When the run staged the package in its own directory, copy it atomically to the
    shared ``.factory/packages/<name>/`` (`swap_in`), unless the shared package changed
    since this run's prepare (`install_conflict`).
    """
    name = str(ctx.facts["name"])
    staging_root = ctx.facts.get("package_root")
    # The one project this step writes into and reads back from (C1).
    project = project_for_writes(workdir=ctx.workdir)
    if staging_root:
        shared = registry.workspace_root(project) / name
        install_conflict(ctx, project, str(staging_root))
        # Record the source-versus-staged diff for reviewers before copying.
        _record_staging_diff(ctx, Path(staging_root))
        # Write this run's id into the staged .origin.json before copying, and that its
        # smoke has not passed yet: the listing marks it until it does (dm-264).
        _stamp_origin_run_id(Path(staging_root), ctx.workdir)
        registry.record_smoke(Path(staging_root), registry.SMOKE_PENDING)
        swap_in(Path(staging_root), shared)
    elif (registry.workspace_root(project) / name).is_dir():
        # Written in place by `materialise`: it is listed from now on, unverified.
        registry.record_smoke(registry.workspace_root(project) / name,
                              registry.SMOKE_PENDING)
    registry.install_workspace(project)
    importlib.invalidate_caches()
    if name not in registry.discover_names(project):
        raise ValueError(f"the registry does not list a package named {name!r}")
    # Read the manifest where it is safe to load it. Reporting what was registered
    # must not run the package in the driver's process to find out.
    from refactory_dsh import sandbox

    described = sandbox.describe_package(name, project=project)
    if not described.ok:
        raise ValueError(
            f"the package is registered but not readable: {described.problem()}"
        )
    ctx.write_json("registered.json", described.payload["describe"])
    result: dict[str, Any] = {"registered": ", ".join(described.payload["ids"])}
    if staging_root:
        # Point package_path to the shared location so downstream steps
        # (smoke / _revision) write provenance into the installed package,
        # not the per-run staging copy that register already consumed.
        result["package_path"] = str(registry.workspace_root(project) / name)
    return result


def _record_staging_diff(ctx: Any, staged_root: Path) -> None:
    """Record the diff between the source package and the staged result for reviewers.

    ``prepare_create`` saves a snapshot of the source package's files in
    ``staging/source-snapshot.json``.  This function compares that snapshot with
    the staged package (after ``materialise`` wrote into it) and writes a
    structured diff to ``staging/package-diff.json`` so reviewers can see exactly
    what the run changed.  For a new create every file is ``added``; for an edit
    the diff shows modifications, additions and deletions.
    """
    import difflib

    source_snapshot: dict[str, str | None] = ctx.read_json(
        f"{STAGING}/source-snapshot.json", {}
    )
    staged_files: dict[str, str | None] = {}
    for path in sorted(staged_root.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(staged_root))
            try:
                staged_files[rel] = path.read_text()
            except (UnicodeDecodeError, OSError):
                staged_files[rel] = None

    all_paths = sorted(set(source_snapshot) | set(staged_files))
    if not all_paths:
        return

    changes: list[dict[str, str]] = []
    diff_lines: list[str] = []
    for rel in all_paths:
        old_content = source_snapshot.get(rel)
        new_content = staged_files.get(rel)
        in_source = rel in source_snapshot
        in_staged = rel in staged_files

        if not in_source:
            changes.append({"path": rel, "kind": "added"})
            diff_lines.append(f"--- /dev/null")
            diff_lines.append(f"+++ staged/{rel}")
            if new_content is not None:
                for line in new_content.splitlines():
                    diff_lines.append(f"+{line}")
            diff_lines.append("")
        elif not in_staged:
            changes.append({"path": rel, "kind": "deleted"})
            diff_lines.append(f"--- source/{rel}")
            diff_lines.append(f"+++ /dev/null")
            if old_content is not None:
                for line in old_content.splitlines():
                    diff_lines.append(f"-{line}")
            diff_lines.append("")
        elif old_content != new_content:
            changes.append({"path": rel, "kind": "modified"})
            if old_content is not None and new_content is not None:
                diff = difflib.unified_diff(
                    old_content.splitlines(keepends=True),
                    new_content.splitlines(keepends=True),
                    fromfile=f"source/{rel}",
                    tofile=f"staged/{rel}",
                )
                diff_lines.extend(line.rstrip("\n") for line in diff)
            else:
                diff_lines.append(f"--- source/{rel} (binary)")
                diff_lines.append(f"+++ staged/{rel} (binary)")
                diff_lines.append("Binary files differ")
            diff_lines.append("")

    ctx.write_json(f"{STAGING}/package-diff.json", {
        "source_file_count": len(source_snapshot),
        "staged_file_count": len(staged_files),
        "changes": changes,
        "diff": "\n".join(diff_lines),
    })


def _origin_run_id(shared: Path) -> str:
    """Read the registering run's id from the package's ``.origin.json``, or empty."""
    origin_path = shared / ".origin.json"
    if origin_path.exists():
        try:
            data = json.loads(origin_path.read_text())
            return str(data.get("run_id", ""))
        except (json.JSONDecodeError, OSError):
            pass
    return ""


def _invocation_run_id(workdir: Path) -> str:
    """The run's invocation id, or the workdir basename as fallback.

    Uses the same source as ``repo_change._run_id``: the ``invocation.json``
    file the spine writes into the run directory before the first node runs.
    """
    from refactory_dsh import worktree as _wt
    inv_path = Path(workdir) / _wt.INVOCATION
    if inv_path.exists():
        try:
            data = json.loads(inv_path.read_text())
            found = str(data.get("id") or "")
            if re.fullmatch(r"[0-9a-f]{12,}", found):
                return found[:12]
        except (json.JSONDecodeError, OSError):
            pass
    return Path(workdir).name


def _stamp_origin_run_id(staging_root: Path, workdir: Path) -> None:
    """Write the registering run's id into the staged package's ``.origin.json``."""
    origin_path = staging_root / ".origin.json"
    run_id = _invocation_run_id(workdir)
    try:
        data = json.loads(origin_path.read_text()) if origin_path.exists() else {}
    except (json.JSONDecodeError, OSError):
        data = {}
    data["run_id"] = run_id
    origin_path.write_text(json.dumps(data, indent=2))


def _dir_hash(root: Path) -> str:
    """A content hash of every file under ``root``, for change detection.

    Skips ``__pycache__`` directories and ``.pyc`` bytecode files, as the
    repository's other content hashes do (``authoring_evidence.py`` and
    ``registry.py``).  An import of the shared package between prepare and
    register must not change the hash.
    """
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def prepare_create(ctx: Any) -> dict[str, Any]:
    """Read the brief, and set the run up on the build loop (`build_loop.wire_build_loop`).

    The package is built in the run's own scratch repository (`package_delivery.open_repo`):
    its base commit is the package an edit revises, its files as they are now, or nothing
    for a creation, and the run's worktree is opened on it (`repo_change.locate`), so the
    builder edits a clone of the last attempt and every attempt is a commit. Nothing is
    written into the person's project until the reviews pass (`package_delivery`), and the
    shared package's state is recorded here for that install's conflict check
    (`install_conflict`).

    The loop's own facts and files come from `design_ops.build_loop_start`, its
    acceptance is the package check (``acceptance`` ``package``, `package_check`), and
    ``delivery.md`` says where the package will be installed, for the approval card.

    Why a scratch repository rather than a worktree of the project: ``.factory/`` is in
    ``.gitignore``, so a worktree of the project contains no ``.factory/packages/``, and
    nothing written there can become a commit.
    """
    # The project the package is written into, said before anything is: never
    # refactory's own checkout (C1).
    from refactory_dsh import design_ops, package_check, package_delivery, repo_change, target_guard

    project = project_for_writes(workdir=ctx.workdir)
    # A holdout the smoke could not use is said now, before the first model call.
    _given_holdout(ctx)
    prepared = prepare(ctx)
    name = str(prepared["name"])

    # When revision_of is set (edit mode), the package component of revision_of (the
    # part before the first '/') is the source.
    revision_of = str(prepared.get("revision_of") or "")
    source_pkg_name = revision_of.split("/")[0] if revision_of else name
    shared = registry.workspace_root(project_for_nodes()) / source_pkg_name
    # Record both the hash and whether the package existed, so the install can refuse
    # when a package appears, changes or goes while the run works.
    source_hash = _dir_hash(shared) if shared.is_dir() else ""
    source_existed = shared.is_dir()
    # When revision_of differs from name (editing into a new destination), record the
    # destination's state separately, so the install checks each against its own record.
    dest_hash = ""
    dest_existed = False
    if revision_of and source_pkg_name != name:
        dest_shared = registry.workspace_root(project_for_nodes()) / name
        if dest_shared.is_dir():
            dest_hash = _dir_hash(dest_shared)
            dest_existed = True

    repo, dropped = package_delivery.open_repo(ctx.workdir, name,
                                               shared if revision_of and shared.is_dir() else None)
    if dropped:
        # Said where the person reads it: as a run warning now, and in the report
        # (`result_payload` reads them back from the brief).
        for link in dropped:
            target_guard.warn(_dropped_link_warning(source_pkg_name, link))
        ctx.write_json("brief.json", {**(ctx.read_json("brief.json", {}) or {}),
                                      "dropped_links": dropped})
    located = repo_change.locate(ctx, name, {"target": str(repo)}, in_worktree=True,
                                 record=False)
    # The guard watches the person's project (C1), and refactory's checkout under its
    # package roots (dm-164); an edit of the run's worktree by emit is refused there too.
    target_guard.record(ctx.workdir, project, output_only=repo_change.OUTPUT_ONLY,
                        also=(Path(located["worktree"]),))
    loop = design_ops.build_loop_start(ctx, brief=str(prepared["brief"]),
                                       deliverable_kind="artifact")
    ctx.write_json("brief.json", {**(ctx.read_json("brief.json", {}) or {}),
                                  "check": package_check.COMMAND})
    planned = package_delivery.plan(project, name, revision_of)
    ctx.write_text("delivery.md", package_delivery.delivery_md(planned, located))
    ctx.write_text("reviews/design-review-feedback.txt",
                   "not run: initial design pass; no prior review\n")
    return {
        **prepared,
        **loop,
        **located,
        "check": package_check.COMMAND,
        "acceptance": package_check.PACKAGE,
        "delivery": planned,
        # A finish run's open items, which design's prepare reads (`finish.prepare`): a
        # package run is never a finish, and the QA judge's prompt reads it empty.
        "finish_items_check": "",
        # What the design prompt and the approval card read before their steps have
        # run (C36-3), as design's prepare sets them.
        **DESIGN_FRONT_FACTS,
        "source_hash": source_hash,
        "source_existed": source_existed,
        "dest_hash": dest_hash,
        "dest_existed": dest_existed,
    }


#: A wheel's mandatory members, beside `RECORD`, for it to be a wheel at all.
WHEEL_REQUIRED = ("METADATA", "WHEEL")

#: How deep to look for the artifacts a run produced.
ARTIFACT_DEPTH = 6


def artifact_problems(root: Path) -> list[str]:
    """What is wrong with the archives a run produced, judged by their own format.

    No domain knowledge and no declaration needed: a file that says it is a wheel has
    to *be* one. This is what the other half of #69 needed — the revision's new input
    path emitted a `.dist-info` holding only `RECORD`, which is not a wheel, and the
    default fixture path emitted all three, so nothing noticed.

    A `.whl` or `.zip` that cannot be opened is a problem; a wheel missing `METADATA`
    or `WHEEL` beside its `RECORD` is a problem. Both name the file so the emit step
    can act on them.
    """
    import zipfile

    problems: list[str] = []
    if not Path(root).is_dir():
        return problems
    for path in sorted(Path(root).rglob("*")):
        if path.suffix.lower() not in (".whl", ".zip") or not path.is_file():
            continue
        if len(path.relative_to(root).parts) > ARTIFACT_DEPTH:
            continue
        try:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        except (zipfile.BadZipFile, OSError) as exc:
            problems.append(f"{path.relative_to(root)} is not a readable archive: {exc}")
            continue
        if path.suffix.lower() != ".whl":
            continue
        for required in WHEEL_REQUIRED:
            if not any(
                name.endswith(f".dist-info/{required}") for name in names
            ):
                problems.append(
                    f"{path.relative_to(root)} is not a valid wheel: it has no "
                    f"{required} beside its RECORD. A wheel needs the metadata that "
                    "names the distribution and the version of the wheel format."
                )
    return problems


#: Where the smoke keeps its copy of the produced mode's parts manifest, in the run
#: directory: both smokes (the revision's and its source's) sample the same train ids.
SMOKE_PARTS = "smoke-parts.json"


class SplitRefused(ValueError):
    """The split a smoke was told to sample cannot be sampled: an unreadable profile or
    manifest, a manifest with no train ids, or train ids none of the Task's items have.
    Not a defect in the produced code, so `gate_smoke` stops rather than repairs."""


def _given_holdout(ctx: Any) -> float | None:
    """The ``holdout`` knob as a fraction, or None when it is not given (missing or
    empty; 0 is given). Anything else than a number from 0 to below 1 is `SplitRefused`,
    at the run's first node (`prepare_create`) as well as at the smoke."""
    raw = ctx.knob("holdout", "")
    text = "" if raw is None else str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise SplitRefused(f"holdout {text!r} is not a number from 0 to below 1") from exc
    if not 0 <= value < 1:
        raise SplitRefused(f"holdout {value} must be at least 0 and less than 1")
    return value


def _check_manifest_disjoint(manifest: dict[str, Any], source: str) -> None:
    """Refuse a parts manifest whose train, val and test share items.

    Extraction candidate: the outer loop checks this inline in
    ``Loop._load_parts_manifest`` (loop.py); this standalone version lets
    create mode call it without a Loop instance.
    """
    from refactory_dsh import task as task_module

    parts = {k: [str(x) for x in v] for k, v in manifest.items() if isinstance(v, list)}
    names = [n for n in (task_module.TRAIN, task_module.VAL, task_module.TEST) if n in parts]
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            shared = set(parts[first]) & set(parts[second])
            if shared:
                raise SplitRefused(
                    f"parts_manifest {source!r}: {first} and {second} share items "
                    f"{sorted(shared)}; train, val and test must be disjoint"
                )


def _smoke_split(ctx: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The split the produced mode's real runs use, for `sandbox.smoke`'s sample, and a
    record of it for ``smoke.json``.

    Each of ``holdout`` and ``parts_manifest`` comes from the knob of that name when it
    is given, else from the saved optimize profile the ``profile`` knob names (the one
    source of truth for a mode's runs), else the default: the outer loop's holdout
    fraction and no manifest. A relative manifest path is the project's
    (`project_for_nodes`), never the node's working directory, which is the run's. The
    manifest is read here, outside the smoke's sandbox, and copied into the run
    directory (`SMOKE_PARTS`). Anything that cannot be sampled is `SplitRefused` before
    any smoke runs -- falling back to a fraction split would sample items the mode's
    runs hold out.
    """
    from refactory_dsh import profiles
    from refactory_dsh import task as task_module

    project = project_for_nodes()
    name = str(ctx.knob("profile", "") or "").strip()
    settings: dict[str, Any] = {}
    if name:
        try:
            settings = dict(profiles.load(project, name)["settings"])
        except (profiles.ProfileError, OSError, ValueError, KeyError) as exc:
            raise SplitRefused(f"profile {name!r} cannot be read from {project}: {exc}") from exc
    given_holdout = _given_holdout(ctx)
    if given_holdout is not None:
        holdout_from, raw = "knobs", given_holdout
    elif settings.get("holdout") is not None:
        holdout_from, raw = "profile", settings["holdout"]
    else:
        holdout_from, raw = "default", task_module.DEFAULT_HOLDOUT
    try:
        holdout = float(raw)
    except (TypeError, ValueError) as exc:
        raise SplitRefused(f"holdout {raw!r} is not a number") from exc
    if not 0 <= holdout < 1:
        raise SplitRefused(f"holdout {holdout} must be at least 0 and less than 1")
    given = str(ctx.knob("parts_manifest", "") or "").strip()
    source, manifest_from = ((given, "knobs") if given else
                             (str(settings["parts_manifest"]), "profile") if settings.get("parts_manifest")
                             else ("", None))
    froms = {holdout_from, manifest_from}
    record = {"source": "knobs" if "knobs" in froms else "profile" if "profile" in froms else "default",
              "profile": name or None, "holdout": holdout, "holdout_from": holdout_from,
              "parts_manifest": source or None, "parts_manifest_from": manifest_from}
    if not source:
        return {"holdout": holdout, "parts_manifest": None}, record
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = project / path
    try:
        manifest = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitRefused(f"parts_manifest {source!r} ({path}) cannot be read as JSON: {exc}") from exc
    if not isinstance(manifest, dict) or not task_module.manifest_part_ids(manifest, task_module.TRAIN):
        raise SplitRefused(f"parts_manifest {source!r} names no train ids for the smoke to sample")
    _check_manifest_disjoint(manifest, source)
    record["parts_manifest"] = str(path)
    copy = ctx.workdir / SMOKE_PARTS
    copy.write_text(json.dumps(manifest, indent=2))
    return {"holdout": holdout, "parts_manifest": copy.resolve()}, record


def _split_warnings(split: dict[str, Any], sample: dict[str, Any]) -> list[str]:
    """What a person should know about the split a Task-bound smoke sampled: that none
    was given, so the default fraction may have run val or test items; and any train
    ids of the manifest a Task does not have (`sandbox.smoke_sample`)."""
    warnings = [str(warning) for warning in sample.get("warnings") or []]
    if sample.get("nodes") and split.get("source") == "default":
        warnings.insert(0, (
            f"the smoke sampled {', '.join(sample['nodes'])} on the default holdout fraction "
            f"({split.get('holdout')}): no profile, holdout or parts_manifest was given, so "
            "it may have run items the mode's real runs keep as val or test"))
    return warnings


def _sample_knobs(raw: Any) -> dict[str, str]:
    """The knob values a validation run should use, as `NAME=VALUE` pairs.

    A person states them when the brief's inputs are real: without them the smoke runs
    the default path, and the path the brief asked for goes untested. The value travels
    as a JSON array of strings in a knob (so a path containing `=`, a comma or a space
    survives), or as a list when a caller passes it directly.
    """
    items: Any = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            items = []
        else:
            try:
                items = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"the sample knobs are not a JSON array of NAME=VALUE strings: {exc}"
                ) from exc
    pairs: dict[str, str] = {}
    for item in list(items or []):
        name, separator, value = str(item).partition("=")
        if not separator or not name.strip() or not value.strip():
            raise ValueError(f"--sample takes NAME=VALUE, not {item!r}")
        pairs[name.strip()] = value.strip()
    return pairs


def _model_context(ctx: Any) -> dict[str, str]:
    from refactory_dsh.model import DshModelClient

    client = getattr(ctx, "model", None)
    return (client if isinstance(client, DshModelClient) else DshModelClient()).context()


def _read_smoke_item_records(workdir: Path) -> list[dict[str, Any]]:
    """Read per-item records the sandbox wrote (walker or spine)."""
    path = workdir / "item_records.json"
    if not path.exists():
        return []
    try:
        records = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return records if isinstance(records, list) else []


def _settle_smoke_incidents(
    item_records: list[dict[str, Any]],
    identifier: str,
    workdir: Path,
    *,
    project: Path,
    model: bool,
    knobs: dict[str, Any] | None,
    model_context: dict[str, str],
    timeout_s: int,
) -> tuple[set[str], list[dict[str, Any]]]:
    """Rerun harness-incident items, return ``(excluded ids, updated records)``.

    Reuses `items.harness_incident` to identify incidents and
    `loop.INCIDENT_RERUNS` for the retry cap. Each rerun calls
    `sandbox.smoke` with a manifest containing only the incident ids.
    """
    from refactory_dsh import sandbox
    from refactory_dsh import task as task_module
    from refactory_dsh.items import harness_incident
    from refactory_dsh.loop import INCIDENT_RERUNS

    remaining = list(dict.fromkeys(
        str(r.get("id")) for r in item_records if harness_incident(r)))
    if not remaining:
        return set(), item_records
    records = list(item_records)
    for attempt in range(1, INCIDENT_RERUNS + 1):
        if not remaining:
            break
        rerun_dir = workdir / "incident_reruns" / str(attempt)
        rerun_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = rerun_dir / task_module.MANIFEST
        manifest_path.write_text(json.dumps({task_module.TRAIN: remaining}))
        rerun = sandbox.smoke(
            identifier, rerun_dir, project=project, model=model,
            knobs=knobs, model_context=model_context, timeout_s=timeout_s,
            smoke_items=0, holdout=0, parts_manifest=manifest_path,
        )
        fresh_records = _read_smoke_item_records(rerun_dir)
        fresh = {str(r.get("id")): r for r in fresh_records}
        records = [{**fresh[str(r.get("id"))], "incident_reruns": attempt}
                   if str(r.get("id")) in fresh else r for r in records]
        remaining = [i for i in remaining
                     if i not in fresh or harness_incident(fresh[i])]
    return set(remaining), records


def _smoke_timeout_record(result: Any, identifier: str, workdir: Path, *, model: bool) -> dict[str, Any]:
    """Describe an incomplete pass without claiming a score or model request occurred."""
    return {
        "mode": identifier, "ok": False, "score": None, "timed_out": True,
        "timeout_kind": result.timeout_kind,
        "returncode": result.returncode, "timeout_s": result.timeout_s,
        "elapsed_s": result.elapsed_s, "progress": result.progress,
        "workdir": str(workdir), "sandboxed": True,
        "model": "requested" if model else "none", "error": result.problem(),
    }


from refactory_dsh.input_guard import InputChanged  # re-export for backward compat


def _check_empty_required_inputs(
    identifier: str, samples: dict[str, str], ctx: Any, *, project: Path | None = None,
) -> None:
    """Refuse to smoke when a required input knob has no value. ``project`` is where the
    mode is loaded from (`smoke`'s)."""
    from refactory_dsh import empty_input

    brief = ctx.read_json("brief.json", {}) or {}
    required = brief.get("requires_input") or ()
    if not required:
        return
    info = empty_input.describe(identifier, project or project_for_nodes())
    values = info.get("values") or {}
    for wanted in required:
        slug = str(wanted).strip().lower()
        if not slug:
            continue
        value = samples.get(wanted)
        matched_knob = False
        if not value:
            for knob, knob_val in values.items():
                if slug in knob.lower() or knob.lower() in slug:
                    value = knob_val
                    matched_knob = True
                    break
        else:
            matched_knob = True
        if not matched_knob:
            continue
        if not str(value or "").strip():
            raise ValueError(
                f"required input knob {wanted!r} is empty; the brief must "
                "provide a value or the mode must declare a default"
            )


def describe_for_guard(identifier: str, project: Path, *, timeout_s: int) -> dict[str, Any] | None:
    """``identifier`` described for the input guard (`empty_input.describe`), or None, with
    a warning, when it cannot be: the guard then covers only what needs no description."""
    from refactory_dsh import empty_input as _ei, target_guard

    try:
        return _ei.describe(identifier, project, timeout_s=min(timeout_s, _ei.DESCRIBE_TIMEOUT_S))
    except (ValueError, OSError) as error:
        target_guard.warn(f"input protection is off for this run: describe failed ({error})")
        return None


_DESCRIBE = object()


def guarded_inputs(ctx: Any, identifier: str, project: Path, *, timeout_s: int,
                   described: Any = _DESCRIBE) -> list[Any]:
    """The person's inputs a run of ``identifier`` (loaded from ``project``) could reach, as
    the input guard protects them (C18): its declared inputs, by the brief's samples or the
    mode's defaults, the folders an undeclared knob defaults to that could be the person's
    input, and its data nodes' sources (`input_guard.resolve`, with the mode described by
    `describe_for_guard` unless ``described`` is given). The smoke copies them, and every
    input window's baseline holds them (`package_check.open_review_window`)."""
    from refactory_dsh import input_guard

    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input")
                     or declared_inputs(ctx.knob("requires_input", "")))
    if described is _DESCRIBE:
        described = describe_for_guard(identifier, project, timeout_s=timeout_s)
    return input_guard.resolve(identifier, project_for_nodes(), described,
                               samples=_smoke_samples(ctx), declared=declared,
                               run_root=ctx.workdir)


def smoke(ctx: Any, *, project: Path | None = None, guard: Path | None = None) -> dict[str, Any]:
    """One canonical execution of the revision, followed by optional comparison.

    ``project`` is the project the package is loaded from, when that is not the person's
    (`project_for_nodes`): a view holding a commit's package (`package_check`). The
    person's input is still found and judged against their own project, and the source of
    a revision is still theirs. ``guard`` is a folder for this smoke's own input baseline
    (`input_guard.window_baseline`) instead of the run's.
    """
    from refactory_dsh import sandbox
    from refactory_dsh.authoring_evidence import failure_kind
    import uuid

    name = str(ctx.facts["name"])
    revision = str(ctx.facts.get("revision_of") or "").strip()
    # Distinct directories preserve outputs from earlier repair attempts.
    workdir = ctx.workdir / "smoke" / uuid.uuid4().hex
    timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    if not 1 <= timeout_s <= 86400:
        raise ValueError("smoke_timeout_s must be between 1 and 86400 seconds")
    smoke_items = int(ctx.knob("smoke_items", 3))
    try:
        split, split_record = _smoke_split(ctx)
    except SplitRefused as exc:
        ctx.write_json("smoke.json", {"ok": False, "score": None, "status": "split_refused",
                                      "error": str(exc), "sandboxed": False})
        raise
    person = project_for_nodes()
    view = Path(project) if project is not None else None
    project = view or person
    described_result = sandbox.describe_package(name, project=project)
    if not described_result.ok:
        raise ValueError(f"the package could not be read: {described_result.problem()}")
    identifier = described_result.payload["ids"][0]
    samples = _smoke_samples(ctx)
    _check_empty_required_inputs(identifier, samples, ctx, project=project)
    agent_nodes = _agent_nodes(name) if view is None else _agent_nodes(name, view)
    context = _model_context(ctx)
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    from refactory_dsh import input_guard

    described = describe_for_guard(identifier, project, timeout_s=timeout_s)
    guard_inputs = guarded_inputs(ctx, identifier, project, timeout_s=timeout_s,
                                  described=described)
    if guard is None:
        input_guard.baseline(ctx.workdir, guard_inputs)
    else:
        input_guard.window_baseline(ctx.workdir, guard, guard_inputs)
    copies_dir = workdir / "input-copies"
    knob_overrides, source_overrides = input_guard.copy(
        guard_inputs, copies_dir, run_dir=workdir,
    )
    for node_id, override in source_overrides.items():
        from refactory_dsh.items import write_source
        write_source(workdir, node_id=node_id, **override)
    # The copies are checked too (C33): a write into them is a write the mode would make
    # into the person's folder in real use.
    copies_before = input_guard.snapshot_copies(copies_dir)
    smoke_knobs = {**(samples or {}), **knob_overrides}
    result = sandbox.smoke(
        identifier, workdir, project=project, model=bool(agent_nodes),
        knobs=smoke_knobs or None, model_context=context, timeout_s=timeout_s,
        smoke_items=smoke_items, **split,
    )
    try:
        input_guard.check(ctx.workdir, at=guard)
    except input_guard.InputChanged as exc:
        ctx.write_json("smoke.json", {
            "mode": identifier, "ok": False, "score": None, "sandboxed": True,
            "status": "input_changed", "error": str(exc),
            "changes": exc.changes, "workdir": str(workdir.resolve()),
        })
        raise
    error = result.problem() if not result.ok else str(result.payload.get("error") or "")
    refused = bool(result.payload.get("sample_refused"))
    exit_ok = result.payload.get("exit_ok")
    # --- harness-incident retry and per-item error check ---
    item_records = _read_smoke_item_records(workdir)
    excluded_ids: set[str] = set()
    item_errors: list[dict[str, Any]] = []
    had_incidents = False
    if item_records and result.ok and not refused:
        if exit_ok is not False:
            excluded_ids, item_records = _settle_smoke_incidents(
                item_records, identifier, workdir, project=project,
                model=bool(agent_nodes), knobs=smoke_knobs or None,
                model_context=context, timeout_s=timeout_s,
            )
            input_guard.check(ctx.workdir, at=guard)
        had_incidents = bool(excluded_ids) or any(
            r.get("incident_reruns") for r in item_records)
    copy_writes = input_guard.copy_changes(copies_before, input_guard.snapshot_copies(copies_dir))
    if copy_writes:
        ctx.write_json("smoke.json", {
            "mode": identifier, "ok": False, "score": None, "sandboxed": True,
            "status": "input_copy_changed", "changes": copy_writes,
            "workdir": str(workdir.resolve()),
        })
        raise input_guard.InputCopyChanged(copy_writes)
    if item_records:
        from refactory_dsh.optim.base import pipeline_item_errors
        active = [r for r in item_records if str(r.get("id")) not in excluded_ids]
        item_errors = pipeline_item_errors(active)
    if item_errors:
        ok = False
        error = error or "; ".join(
            f"{e['kind']}" + (f" at node {e['node']}" if e.get("node") else "")
            + f" (item {e.get('item')}): {e.get('first')}"
            for e in item_errors[:2])
    elif excluded_ids and not [r for r in item_records if str(r.get("id")) not in excluded_ids]:
        ok = False
        error = error or "every item was a harness incident"
    elif had_incidents or excluded_ids:
        ok = result.ok and exit_ok is not False and not refused
    else:
        ok = result.ok and exit_ok is not False and not refused
    # Determine timeout_kind: prefer the outer SandboxResult's kind; fall back to payload.
    _timeout_kind = result.timeout_kind or result.payload.get("timeout_kind") or None
    sample = result.payload.get("sample") or {}
    warnings = _split_warnings(split_record, sample) if ok else []
    payload = {
        "mode": identifier, "ok": ok, "score": result.payload.get("score") if ok else None,
        "iterations": result.payload.get("iterations"), "workdir": str(workdir.resolve()),
        "sandboxed": True, "model": "used" if agent_nodes else "none",
        "timeout_s": timeout_s, "elapsed_s": result.elapsed_s,
        "timed_out": result.timed_out, "returncode": result.returncode,
        "stdout": result.stdout, "stderr": result.stderr, "error": error,
        "sample_knobs": samples,
        # The mode as described for the input guard, for the adversarial cases to reuse.
        "described": described,
        "timeout_kind": _timeout_kind,
        "item_limit": result.payload.get("item_limit"),
        # The split sampled and the items each Task-bound node ran, so a reader can see
        # that no val or test item ran (`_smoke_split`, `sandbox.smoke_sample`).
        "split": split_record,
        "sampled_items": sample.get("per_node"),
        "warnings": warnings,
        "incident_reruns": {"excluded": sorted(excluded_ids)} if excluded_ids else None,
        "item_errors": item_errors or None,
        "status": ("pass" if ok else "split_refused" if refused else
                   failure_kind(error, timed_out=result.timed_out, returncode=result.returncode)),
    }
    for warning in warnings:
        print(f"refactory: warning: {warning}", file=sys.stderr)
    if budget is not None:
        budget.checkpoint()
    if refused:
        ctx.write_json("smoke.json", payload)
        raise SplitRefused(error)
    if not ok:
        ctx.write_json("smoke.json", payload)
        qualifier = " with a model" if agent_nodes else ""
        raise ValueError(f"the new mode did not finish a run{qualifier}: {error or 'it failed without saying why'}")
    try:
        _check_artifacts(workdir, samples)
    except ValueError:
        payload["ok"] = False
        payload["error"] = str(sys.exc_info()[1])
        payload["status"] = failure_kind(payload["error"])
        ctx.write_json("smoke.json", payload)
        raise
    score = float(result.payload.get("score") or 0.0)
    ctx.write_json("smoke.json", payload)
    try:
        _check_unscored_result(identifier, workdir, smoke_score=score, project=project)
    except ValueError:
        payload["ok"] = False
        payload["error"] = str(sys.exc_info()[1])
        payload["status"] = failure_kind(payload["error"])
        ctx.write_json("smoke.json", payload)
        raise
    revised = _revision(ctx, revision, score, not_comparable=(
        f"{identifier} calls a model ({', '.join(agent_nodes)}), and one sample of a model call "
        "is not a score to refuse a revision on" if agent_nodes else ""),
        revised_knobs=result.payload.get("knobs"),
        smoke_knobs=smoke_knobs, source_overrides=source_overrides, guard=guard,
        package_dir=_checked_package(ctx, name, view))
    return {"smoke_score": score, "smoke_ok": True,
            **({"smoke_model": "used"} if agent_nodes else {}), **revised}


def repair(ctx: Any, findings: list[str], *, kind: str = "check",
           early_stop: bool = False) -> str:
    """`_repair_full`, and a stop that ends the run names any input damage it found."""
    from refactory_dsh import input_guard
    try:
        return _repair_full(ctx, findings, kind=kind, early_stop=early_stop)
    except BuildLoopStop as exc:
        notice = input_guard.stop_notice(ctx.workdir)
        if not notice:
            raise
        raise BuildLoopStop(f"{notice}{exc}") from exc


def _repair_full(ctx: Any, findings: list[str], *, kind: str = "check",
                 early_stop: bool = False) -> str:
    """Share the existing full-mode attempt allowance across all build failures.

    ``kind`` is ``'check'`` for a failed runtime check and ``'review'`` for a
    review-driven reloop.  Each kind has its own counter and limit; both
    increment ``attempts_used`` against the overall cap.
    """
    feedback = "\n".join(findings)
    used = int(ctx.facts.get("attempts_used", 0)) + 1
    ctx.write_text("validation.txt", feedback + "\n")
    ctx.set_fact("validation", feedback)
    ctx.set_fact("attempts_used", used)

    if kind == "check":
        kind_used = int(ctx.facts.get("check_attempts_used", 0)) + 1
        ctx.set_fact("check_attempts_used", kind_used)
        kind_limit = int(ctx.knob("check_attempts", ctx.knob("attempts", 3)))
        if kind_used >= kind_limit:
            if not early_stop:
                # R6: rolling convergence — grant another check attempt each time
                # the failure set is a non-empty strict subset of the previous
                # one, with no new failures and the runner completed fully.
                # Repeats at every attempt past the regular limit, up to
                # check_attempt_cap total check attempts.  Replaces the old
                # one-shot convergence_extra_attempts knob.
                from refactory_dsh import base_check
                history = list(ctx.facts.get("check_failures_history", []))
                extras_used = int(ctx.facts.get("convergence_extras_used", 0))
                cap = int(ctx.knob("check_attempt_cap", 8))
                # 0 or a value at or below the regular attempts disables extension.
                granted = False
                if cap > kind_limit and kind_used < cap and len(history) >= 2:
                    current = set(history[-1])
                    previous = set(history[-2])
                    # R6 correction 3: judge from the recorded check output,
                    # not the feedback text.  The check_blocker_history fact
                    # records the excusal_blocker result computed from the full
                    # check output at each attempt.
                    blocker_history = list(ctx.facts.get("check_blocker_history", []))
                    if blocker_history:
                        blocker = blocker_history[-1]
                    else:
                        # Fallback: compute from feedback (first attempt).
                        check_command = str(ctx.facts.get("check") or "").strip()
                        blocker = base_check.excusal_blocker(
                            check_command, feedback, current
                        ) if current else "empty failure set"
                    all_prior = set().union(*(set(h) for h in history[:-1]))
                    if (current
                            and current < previous
                            and current <= all_prior
                            and blocker is None):
                        ctx.set_fact("convergence_extras_used", extras_used + 1)
                        ctx.set_fact("convergence_granted", True)
                        granted = True
                if not granted:
                    if cap > kind_limit and kind_used >= cap:
                        raise BuildLoopStop(
                            f"check attempt cap ({cap}) reached after {kind_used} "
                            f"check attempt(s): {feedback}"
                        )
                    raise BuildLoopStop(
                        f"check attempts exhausted after {kind_used} check failure(s): {feedback}"
                    )
            else:
                # Early stop: do not grant convergence.
                raise BuildLoopStop(
                    f"check attempts exhausted after {kind_used} check failure(s): {feedback}"
                )
    else:
        kind_used = int(ctx.facts.get("review_attempts_used", 0)) + 1
        ctx.set_fact("review_attempts_used", kind_used)
        kind_limit = int(ctx.knob("review_attempts", ctx.knob("check_attempts", ctx.knob("attempts", 3))))
        if kind_used >= kind_limit:
            raise BuildLoopStop(
                f"review reloop limit reached after {kind_used} review cycle(s): {feedback}"
            )

    overall_limit = int(ctx.knob("attempts", ctx.knob("check_attempts", 3)))
    # R6: apply the granted extra attempt to the overall cap too.
    extras_granted = int(ctx.facts.get("convergence_extras_used", 0))
    if used >= overall_limit + extras_granted:
        raise BuildLoopStop(f"authoring unresolved after {used} attempt(s): {feedback}")
    return Verdict("reloop", feedback)


def archive_receipts(ctx: Any) -> None:
    """Move the last smoke's receipts aside (`.refactory/validation-history/prior`), so a
    receipt never outlives the attempt it was for."""
    for name in ("smoke.json", "revision.json", "empty-input.json", "adversarial.json"):
        if ctx.exists(name):
            path = ctx.workdir / ".refactory" / "validation-history" / "prior"
            path.mkdir(parents=True, exist_ok=True)
            import uuid
            (path / (uuid.uuid4().hex + "-" + name)).write_text(ctx.read_text(name))
            (ctx.workdir / name).unlink()


def gate_smoke(ctx: Any) -> str:
    # Never let a previous successful smoke survive a failed new attempt: not in the
    # facts, and not on the package, which the listing marks until its smoke passes.
    # `.origin.json` is in the hash a concurrent run's register compares, so it is
    # written only when its record changes: once after registering, on a pass.
    from refactory_dsh import authoring_evidence as evidence

    ctx.set_fact("smoke_ok", False)
    package = Path(str(ctx.facts.get("package_path") or ""))
    registered = bool(ctx.facts.get("package_path")) and (package / registry.ORIGIN).is_file()
    if registered and registry.recorded_smoke(package) != registry.SMOKE_PENDING:
        registry.record_smoke(package, registry.SMOKE_PENDING)
    archive_receipts(ctx)
    try:
        produced = smoke(ctx)
        check_empty_input(ctx)
    except Exception as exc:
        action, detail = smoke_failure(ctx, exc)
        if action == "halt":
            from refactory_dsh.nn.executor import Verdict
            return Verdict("halt", detail)
        from refactory_dsh.fast_ops import _repair
        return (_repair if "repair_attempts" in ctx.knobs else repair)(ctx, [detail])
    for key, value in produced.items():
        ctx.set_fact(key, value)
    if registered and registry.recorded_smoke(package) != registry.SMOKE_PASSED:
        registry.record_smoke(package, registry.SMOKE_PASSED)
    evidence.record(ctx, {"status": "pass", "smoke": ctx.read_json("smoke.json", {}),
                          "revision": ctx.read_json("revision.json", None)})
    qa_runs = ctx.workdir / "reviews" / "qa-runs.json"
    if qa_runs.is_file():
        qa_runs.unlink()
    qa_rerun = ctx.workdir / "reviews" / "qa-rerun.md"
    if qa_rerun.is_file():
        qa_rerun.unlink()
    ctx.set_fact("qa_reasks", "0")
    return "proceed"


def smoke_failure(ctx: Any, exc: Exception, *, guard: Path | None = None) -> tuple[str, str]:
    """What a failed `smoke` or `check_empty_input` means for the build: ``("repair",
    detail)`` for the builder to fix, or ``("halt", reason)`` for an outcome nobody can
    call (a timeout); a failure no repair can fix is raised (`BuildLoopStop`, or the
    unrepairable stop's `ValueError`). The evidence is recorded either way.

    The smoke gate's judgement, shared with the build loop's package check
    (`package_check`), whose ``guard`` folder holds the smoke's own input baseline.
    """
    from refactory_dsh import adversarial, authoring_evidence as evidence, empty_input, input_guard

    if isinstance(exc, (empty_input.Finding, adversarial.Finding, input_guard.InputCopyChanged)):
        # A typed, repairable code finding: its reason quotes file names the mode chose,
        # so it is never classified by its words (`evidence.failure_kind`). The empty-input
        # run reported on no input; an adversarial case was reported as a success; or the
        # run wrote into its copy of the input.
        detail = str(exc)
        receipt = ({"empty_input": exc.receipt} if isinstance(exc, empty_input.Finding) else
                   {"adversarial": exc.receipt} if isinstance(exc, adversarial.Finding) else {})
        evidence.record(ctx, {"status": "code_failure", "detail": detail,
                              "smoke": ctx.read_json("smoke.json", {}), **receipt,
                              "revision": ctx.read_json("revision.json", None)})
        return "repair", detail
    if isinstance(exc, input_guard.InputCopyFailed):
        # The person's input, not the mode's code: no repair can fix it, and its text
        # quotes their paths, so it is never classified by its words.
        evidence.record(ctx, {"status": "input_unavailable", "detail": str(exc),
                              "revision": ctx.read_json("revision.json", None)})
        raise BuildLoopStop(
            f"{exc}. Fix or remove the entry it names (an unreadable file, a socket, or "
            "links that point at each other) and rerun; code repair was not attempted"
        ) from exc
    if isinstance(exc, input_guard.InputChanged):
        if exc.repeated:
            paths = [inp.path for inp in input_guard._load_inputs(ctx.workdir, at=guard)]
            path_str = ", ".join(str(p) for p in paths[:3])
            # A run-ending limit, never retried by either runtime: a retry would
            # find nothing new (the damage is recorded) and let the gate pass.
            raise BuildLoopStop(
                f"{input_guard.stop_notice(ctx.workdir)}"
                f"your input {path_str} was written again after the build went back for a "
                f"fix ({'; '.join(exc.changes[:3])}), so the fix did not stop it (or "
                "something else wrote there); restore it from your own copy and rerun"
            ) from exc
        detail = (
            f"the smoke run modified the person's input: {'; '.join(exc.changes[:3])}. "
            "A created mode must never write into its input folders"
        )
        evidence.record(ctx, {"status": "code_failure", "detail": detail,
                              "smoke": ctx.read_json("smoke.json", {}),
                              "revision": ctx.read_json("revision.json", None)})
        return "repair", detail
    detail = f"{type(exc).__name__}: {exc}"
    receipt = ctx.read_json("smoke.json", {})
    kind = receipt.get("status") if receipt.get("status") not in (None, "pass") else evidence.failure_kind(detail)
    if isinstance(exc, SplitRefused):
        # Not the produced code's defect: no repair can make the split samplable.
        kind = "split_refused"
    revision_record = ctx.read_json("revision.json", None) or {}
    source_failed = "revision source" in detail and "did not finish" in detail
    if source_failed:
        # A source that was stopped before it finished is as uncertain as a new mode
        # that was; only one that ended on its own is unavailable.
        kind = "uncertain" if revision_record.get("timed_out") else "source_unavailable"
    # Intercept any uncertain outcome: halt instead of raising.
    if kind == "uncertain":
        evidence.record(ctx, {"status": kind, "detail": detail,
                              "smoke": receipt, "revision": revision_record or None})
        stopped = revision_record if source_failed else receipt
        timeout_kind = stopped.get("timeout_kind")
        if timeout_kind:
            items_info = ""
            if stopped.get("item_limit"):
                items_info = (f"; a sample of {stopped.get('item_limit')} items "
                              "per task-bound data node")
            which = "the revision source's smoke" if source_failed else "smoke"
            reason = (f"{which} timed out ({timeout_kind}, limit "
                      f"{stopped.get('timeout_s', '?')}s{items_info}); "
                      f"code repair was not attempted")
        else:
            reason = (f"smoke outcome uncertain ({detail}); "
                      f"code repair was not attempted")
        return "halt", reason
    evidence.record(ctx, {"status": kind, "detail": detail,
                          "smoke": receipt, "revision": ctx.read_json("revision.json", None)})
    if kind == "split_refused":
        raise ValueError(
            f"the smoke split does not match the Task: {exc}. Give a profile or "
            "parts_manifest whose train ids are items of the Task (and a holdout from 0 "
            "to below 1), then start a new run; code repair was not attempted")
    evidence.stop_unrepairable(kind, detail)
    return "repair", detail


def check_empty_input(ctx: Any, *, project: Path | None = None,
                      guard: Path | None = None) -> dict[str, Any]:
    """Run the new mode once more with its input empty; refuse it if it reports anyway.

    ``project`` and ``guard`` are `smoke`'s: where the mode is loaded from, and a folder
    for this run's own input baseline.

    Called by the smoke gate after the canonical smoke passed, on either runtime. The
    receipt is ``empty-input.json``. A finding is raised as `empty_input.Finding`, which
    the gate sends back to the builder with the reason, and the package is not marked as
    passed. A check that could not judge the mode (inconclusive, not applicable) is a run
    warning and goes into the run's report. See `refactory_dsh.empty_input` for what
    counts as an input and as a result.
    """
    from refactory_dsh import empty_input, sandbox, target_guard
    import uuid

    identifier = str(ctx.read_json("smoke.json", {}).get("mode") or "")
    if not identifier:
        return {}
    name = str(ctx.facts["name"])
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input") or declared_inputs(ctx.knob("requires_input", "")))
    context = _model_context(ctx)
    timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    # The canonical smoke's own sample: a Task-bound node runs the same train items,
    # never a val or test item. The smoke has just drawn it, so it cannot be refused here.
    split, _record = _smoke_split(ctx)
    person = project_for_nodes()
    view = Path(project) if project is not None else None
    samples = _smoke_samples(ctx)
    from refactory_dsh import input_guard
    guard_inputs = input_guard.resolve(
        identifier, person, None, samples=samples, declared=declared,
        run_root=ctx.workdir,
    )
    if guard is None:
        input_guard.baseline(ctx.workdir, guard_inputs)
    else:
        input_guard.window_baseline(ctx.workdir, guard, guard_inputs)
    receipt = empty_input.run(
        identifier, ctx.workdir / "smoke-empty-input" / uuid.uuid4().hex,
        run_root=ctx.workdir,
        project=person, modes_from=view, samples=samples, declared=declared,
        model=bool(_agent_nodes(name) if view is None else _agent_nodes(name, view)),
        timeout_s=timeout_s,
        model_context=context, smoke_items=int(ctx.knob("smoke_items", 3)), split=split,
    )
    try:
        input_guard.check(ctx.workdir, at=guard)
    except input_guard.InputChanged as exc:
        ctx.write_json(empty_input.RECEIPT, {
            **receipt, "status": "input_changed", "error": str(exc),
            "changes": exc.changes,
        })
        raise
    ctx.write_json(empty_input.RECEIPT, receipt)
    if receipt["status"] == "finding":
        checked = _checked_package(ctx, name, view)
        package = Path(str(checked or ""))
        if checked and (package / registry.ORIGIN).is_file():
            # Whoever called this, a mode that fabricates never stays marked as passed.
            registry.record_smoke(package, registry.SMOKE_PENDING)
        raise empty_input.Finding(receipt)
    if warned := empty_input.warning(receipt):
        target_guard.warn(warned)
    return receipt


def check_adversarial(ctx: Any, *, project: Path | None = None,
                      guard: Path | None = None) -> dict[str, Any]:
    """Run each case the package declares to tempt a false success (`adversarial`), after
    the smoke passed, and refuse the mode if it reports success on one (C33).

    ``project`` and ``guard`` are `smoke`'s. Each case runs as the smoke runs, but on one
    item and within `adversarial.TIMEOUT_S` (or the smoke's limit, when shorter), and the
    cases run at once: its knob values over the brief's samples, its inputs copied
    (`input_guard.copy`) and its copies checked after (`input_guard.snapshot_copies`). A
    case's fixture is the package's, not the person's: it is copied like an input, and a
    write into it is a write into the copy. One window of the guard covers the person's
    input for all the cases, checked once they are done. The mode is described once, by
    the smoke (``smoke.json``'s ``described``), for the smoke's mode.

    The receipt is `adversarial.RECEIPT`. A case the mode reports as a success is raised
    as `adversarial.Finding`, which goes back to the builder with the reason; an
    inconclusive case is a run warning. A package that declares no case has nothing to run.
    """
    from concurrent.futures import ThreadPoolExecutor

    from refactory_dsh import adversarial, input_guard, sandbox, target_guard
    from refactory_dsh.items import write_source
    from refactory_dsh.optim.base import pipeline_item_errors
    import uuid

    smoke_record = ctx.read_json("smoke.json", {}) or {}
    identifier = str(smoke_record.get("mode") or "")
    name = str(ctx.facts["name"])
    person = project_for_nodes()
    view = Path(project) if project is not None else None
    project = view or person
    root = registry.workspace_root(project) / name
    try:
        cases = adversarial.load(root) or []
    except ValueError:
        cases = []  # the structural check refused it already
    if not identifier or not cases:
        return {}
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input") or declared_inputs(ctx.knob("requires_input", "")))
    context = _model_context(ctx)
    smoke_timeout = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    timeout_s = max(1, min(adversarial.TIMEOUT_S, smoke_timeout))
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    split, _record = _smoke_split(ctx)
    model = bool(_agent_nodes(name) if view is None else _agent_nodes(name, view))
    smoke_score = smoke_record.get("score")
    described_by_mode = {identifier: smoke_record.get("described")}
    package_root = root.resolve()

    # Each case's inputs; the person's are guarded in one window, the package's fixtures
    # are only copied (and checked through their copies).
    planned: list[dict[str, Any]] = []
    for case in cases:
        mode = f"{name}/{case['mode']}" if case.get("mode") else identifier
        if mode not in described_by_mode:
            described_by_mode[mode] = describe_for_guard(mode, project, timeout_s=timeout_s)
        samples = {**_smoke_samples(ctx), **adversarial.knob_values(case, root)}
        inputs = input_guard.resolve(mode, person, described_by_mode[mode], samples=samples,
                                     declared=declared, run_root=ctx.workdir)
        # Every fixture runs from a copy, as an input does, declared input or not.
        named = {inp.name for inp in inputs if inp.kind == "knob"}
        inputs += [input_guard.DeclaredInput("knob", knob, Path(value))
                   for knob, value in adversarial.knob_values(case, root).items()
                   if str(case["knobs"][knob]).startswith(adversarial.IN_PACKAGE)
                   and knob not in named]
        planned.append({"case": case, "mode": mode, "samples": samples, "inputs": inputs,
                        "workdir": ctx.workdir / "smoke-adversarial" / uuid.uuid4().hex})
    # The person's inputs the smoke guards (a case's run may still reach them), and any
    # other input of a case that is not one of the package's fixtures.
    smoke_inputs = guarded_inputs(ctx, identifier, project, timeout_s=timeout_s,
                                  described=described_by_mode[identifier])
    persons = list({inp.path: inp for inp in [*smoke_inputs, *(
        inp for entry in planned for inp in entry["inputs"])]
        if not Path(inp.path).resolve().is_relative_to(package_root)}.values())
    if guard is None:
        input_guard.baseline(ctx.workdir, persons)
    else:
        input_guard.window_baseline(ctx.workdir, guard, persons)

    def run(entry: dict[str, Any]) -> dict[str, Any]:
        workdir, copies = entry["workdir"], entry["workdir"] / "input-copies"
        knob_overrides, source_overrides = input_guard.copy(entry["inputs"], copies,
                                                            run_dir=workdir)
        for node_id, override in source_overrides.items():
            write_source(workdir, node_id=node_id, **override)
        before = input_guard.snapshot_copies(copies)
        result = sandbox.smoke(
            entry["mode"], workdir, project=project, model=model,
            knobs={**entry["samples"], **knob_overrides}, model_context=context,
            timeout_s=timeout_s, smoke_items=1, **split)
        return {"result": result,
                "written": input_guard.copy_changes(before, input_guard.snapshot_copies(copies))}

    with ThreadPoolExecutor(max_workers=len(planned)) as pool:
        outcomes = list(pool.map(run, planned))

    results: list[dict[str, Any]] = []
    receipt: dict[str, Any] = {"mode": identifier, "timeout_s": timeout_s, "cases": results}
    for entry, outcome in zip(planned, outcomes):
        case, result = entry["case"], outcome["result"]
        results.append({"name": case.get("name"), "expect": case.get("expect"),
                        "mode": entry["mode"], "knobs": entry["samples"],
                        "workdir": str(entry["workdir"].resolve()),
                        "elapsed_s": result.elapsed_s})
    try:
        input_guard.check(ctx.workdir, at=guard)
    except input_guard.InputChanged as exc:
        receipt.update(status="input_changed", changes=exc.changes)
        ctx.write_json(adversarial.RECEIPT, receipt)
        raise
    written = [change for outcome in outcomes for change in outcome["written"]]
    if written:
        for entry, outcome in zip(results, outcomes):
            if outcome["written"]:
                entry.update(status="input_copy_changed", changes=outcome["written"])
        receipt.update(status="input_copy_changed", changes=written)
        ctx.write_json(adversarial.RECEIPT, receipt)
        raise input_guard.InputCopyChanged(written)
    finding = ""
    for plan, entry, outcome in zip(planned, results, outcomes):
        result, case = outcome["result"], plan["case"]
        error = result.problem() if not result.ok else str(result.payload.get("error") or "")
        ok = result.ok and result.payload.get("exit_ok") is not False
        item_errors = pipeline_item_errors(_read_smoke_item_records(Path(entry["workdir"])))
        if ok and item_errors:
            ok, error = False, "; ".join(f"{e['kind']} (item {e.get('item')}): {e.get('first')}"
                                         for e in item_errors[:2])
        score = result.payload.get("score") if ok else None
        status, reason = adversarial.verdict(
            case, ok=ok, timed_out=result.timed_out, error=error, score=score,
            smoke_score=smoke_score, returncode=result.returncode)
        entry.update(status=status, reason=reason, exit_ok=ok, score=score, error=error,
                     timed_out=result.timed_out, returncode=result.returncode)
        if status == "finding" and not finding:
            finding = reason
        if status == "inconclusive":
            target_guard.warn(f"an adversarial case was inconclusive for {entry['mode']}: "
                              f"{reason}")
    if budget is not None:
        budget.checkpoint()
    if finding:
        receipt.update(status="finding", reason=finding)
        ctx.write_json(adversarial.RECEIPT, receipt)
        raise adversarial.Finding(receipt)
    receipt["status"] = ("pass" if all(r["status"] == "pass" for r in results)
                         else "inconclusive")
    ctx.write_json(adversarial.RECEIPT, receipt)
    return receipt


def _changed_defaults(state: dict[str, Any], revised_knobs: Any,
                      samples: dict[str, str]) -> list[str]:
    """The knobs the revision runs with another value than its source does (dm-263).

    Both smokes run on their own defaults, except the sample knobs both are given, so a
    default the revision changed moves its score without the change being better: an
    edit that raised `budget` from 3 to 8 scored 0.875 → 1.08. Each as ``budget 3 → 8``.
    Only the knobs both modes have: a knob the revision adds is part of its change.
    """
    if not isinstance(revised_knobs, dict):
        return []
    source = {name: entry.get("value") for name, entry in (state.get("knobs") or {}).items()
              if isinstance(entry, dict)}
    # Compared as JSON, the form the revision's values came back in.
    source = json.loads(json.dumps(source, default=str))

    def shown(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, default=str)

    return [f"{name} {shown(source[name])} → {shown(revised_knobs[name])}"
            for name in sorted(set(source) & set(revised_knobs) - set(samples))
            if source[name] != revised_knobs[name]]


def _revision(
    ctx: Any, revision: str, after: float | None, *, not_comparable: str = "",
    revised_knobs: Any = None,
    smoke_knobs: dict[str, str] | None = None,
    source_overrides: dict[str, dict[str, str]] | None = None,
    guard: Path | None = None,
    package_dir: Path | None = None,
) -> dict[str, Any]:
    """Score the mode a revision came from, and refuse a revision that scores lower.

    ``guard`` is the smoke's own input baseline folder, when it had one; ``package_dir``
    is where the checked package is (`_checked_package`), which the provenance goes into.

    The comparison is only meaningful between two modes a single smoke run can be
    repeated on: one sample of a mode that calls a model is not a score to refuse on,
    and a source mode with no ``score()`` has no number to compare against. Both cases
    are recorded with the reason, because "not compared" and "compared and fine" must
    not read alike.

    The provenance is written next to the revision rather than kept in the run: what a
    package came from, at which state, and what it scored are facts about the package
    that outlive the run directory. ``revision_of_state`` is the source's state dict at
    the moment of the revision, so "revised from X" means a state and not a name that
    may have moved since.
    """
    if not revision:
        return {}
    from refactory_dsh import input_guard, registry, sandbox

    project = project_for_nodes()
    try:
        package, mode_class = registry.resolve(project, revision)
    except Exception as exc:
        raise ValueError(f"cannot revise {revision!r}: {exc}") from exc
    source = mode_class()
    state = source.state_dict()
    from refactory_dsh.optim.base import candidate_id

    task = ctx.task if isinstance(getattr(ctx, "task", None), dict) else {}
    original_state = task.get("revision_of_state")
    if original_state is not None and state != original_state:
        raise ValueError(
            f"the revision source {revision} changed state during authoring; "
            "start a new revision against its current state"
        )
    allowed = bool(ctx.knob("allow_regression", 0))
    reason = ("comparison intentionally skipped: allow_regression is enabled; "
              "the original mode was not executed and non-regression was not measured"
              if allowed else not_comparable)
    if not reason and getattr(mode_class, "unscored_reason", ""):
        reason = f"{revision} is unscored, so there is no score to compare against"
    if not reason and [n for n in source.build().nodes.values() if n.kind == "agent"]:
        reason = f"{revision} calls a model, and one sample of it is not a score"
    samples = _smoke_samples(ctx)
    missing_samples = sorted(set(samples) - set(state["knobs"]))
    if not reason and missing_samples:
        reason = (
            f"{revision} does not accept the sample knobs {', '.join(missing_samples)}, "
            "so the source cannot be measured on the revision's inputs"
        )

    before: float | None = None
    if not reason:
        source_workdir = ctx.workdir / "smoke-source"
        # Fresh copies for the source run so both modes run on unchanged inputs.
        source_inputs = input_guard._load_inputs(ctx.workdir, at=guard)
        if source_inputs:
            source_copy_dest = source_workdir / "input-copies"
            source_knob_ov, source_src_ov = input_guard.copy(
                source_inputs, source_copy_dest, run_dir=source_workdir)
            revision_knobs = {**(smoke_knobs or samples), **source_knob_ov}
            if source_src_ov:
                from refactory_dsh.items import write_source
                for node_id, override in source_src_ov.items():
                    write_source(source_workdir, node_id=node_id, **override)
        else:
            revision_knobs = smoke_knobs if smoke_knobs is not None else samples
            if source_overrides:
                from refactory_dsh.items import write_source
                for node_id, override in source_overrides.items():
                    write_source(source_workdir, node_id=node_id, **override)
        scored = sandbox.smoke(
            revision, source_workdir, project=project,
            knobs=revision_knobs or None,
            model_context=_model_context(ctx),
            timeout_s=int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S)),
            smoke_items=int(ctx.knob("smoke_items", 3)), **_smoke_split(ctx)[0],
        )
        if scored.payload.get("sample_refused"):
            raise SplitRefused(f"the revision source {revision}: {scored.payload.get('error')}")
        if scored.timed_out:
            # Keep the new mode's completed smoke receipt intact. The source pass
            # is incomplete, so neither non-regression nor provenance is established.
            ctx.write_json("revision.json", {
                **_smoke_timeout_record(scored, revision, ctx.workdir / "smoke-source", model=False),
                "phase": "source-comparison", "revision_of": revision,
                "before_score": None, "after_score": after, "regressed": None,
            })
            raise ValueError(f"the revision source {revision} did not finish a run: {scored.problem()}")
        if not scored.ok or scored.payload.get("exit_ok") is False:
            error = scored.problem() if not scored.ok else (
                scored.payload.get("error") or "it failed without saying why"
            )
            ctx.write_json("revision.json", {
                "phase": "source-comparison", "revision_of": revision,
                "before_score": None, "after_score": after, "regressed": None,
                "exit_ok": False, "returncode": scored.returncode, "error": error,
                "workdir": str(ctx.workdir / "smoke-source"), "sandboxed": True,
                "sample_knobs": samples,
            })
            raise ValueError(f"the revision source {revision} did not finish a run: {error}")
        before = float(scored.payload.get("score") or 0.0)

    regressed = None if allowed else bool(before is not None and after is not None and after < before)
    # Said beside the comparison, not acted on: whether to re-score on equal settings is
    # a separate decision.
    changed = _changed_defaults(state, revised_knobs, samples)
    recorded = {
        "revision_of": revision,
        "revision_of_state": state,
        "revision_of_digest": candidate_id(state),
        "before_score": before,
        "after_score": after,
        "regressed": regressed,
        "allow_regression": allowed,
        "changed_defaults": changed,
        "brief": ctx.facts.get("brief", ""),
        "note": reason,
    }
    ctx.write_json("revision.json", recorded)
    # Where the package is, when the run has got that far. A node invoked without one
    # (a test, or a run that stopped earlier) must not write provenance into whatever
    # directory it happens to be standing in.
    package = str(package_dir or "")
    if package:
        path = Path(package) / ".origin.json"
        current = json.loads(path.read_text()) if path.exists() else {}
        current.update({key: value for key, value in recorded.items() if key != "note"})
        if not (regressed and not allowed):
            # The smoke passed and the revision stands: recorded in this same write, so
            # the file changes once after registering (`gate_smoke`).
            current[registry.SMOKE] = registry.SMOKE_PASSED
        path.write_text(json.dumps(current, indent=2, default=str))
    if regressed and not allowed:
        raise ValueError(
            f"the revision scores {after} where {revision} scores {before}, so it is not "
            "an improvement; pass `--knob allow_regression=1` if that is intended"
        )
    return {
        "before_score": before,
        "after_score": after,
        "regressed": regressed,
        "revision_note": (
            reason or f"compared with {revision}: {before} → {after}"
            + (f" (not like for like: {', '.join(changed)})" if changed else "")
        ),
    }


def _check_unscored_result(
    identifier: str, workdir: Path, *, smoke_score: float | None,
    project: Path | None = None,
) -> None:
    """For an unscored mode, verify its declared result exists after smoke.

    Checks terminal nodes' writes — the mode's actual output — not intermediate
    nodes.  For nodes inside a data body, writes resolve under
    ``passes/<node>/<item>/``.

    Scored modes (smoke_score > 0) are skipped — their score is signal enough.
    """
    if smoke_score is not None and smoke_score > 0:
        return
    from refactory_dsh import empty_input

    info = empty_input.describe(identifier, project or project_for_nodes())
    declared_writes = info.get("terminal_writes") or info.get("writes") or []
    if not declared_writes:
        return
    data_body_nodes = set(info.get("data_body_nodes") or ())
    produced = empty_input.produced_results(workdir, declared_writes)
    if not produced and data_body_nodes:
        passes_dir = workdir / "passes"
        if passes_dir.is_dir():
            for node_dir in passes_dir.iterdir():
                if not node_dir.is_dir():
                    continue
                for item_dir in node_dir.iterdir():
                    if not item_dir.is_dir():
                        continue
                    produced = empty_input.produced_results(item_dir, declared_writes)
                    if produced:
                        break
                if produced:
                    break
    if not produced:
        raise ValueError(
            f"the unscored mode finished (exit 0) but produced none of its declared "
            f"results: {', '.join(sorted(set(declared_writes)))}. A smoke pass for an "
            "unscored mode must show the mode's declared result, not just exit 0"
        )


def _check_artifacts(workdir: Path, samples: dict[str, str]) -> None:
    """Refuse a run whose archives are not the format they claim to be.

    The score is not enough: a mode can score above zero while emitting a file that is
    not a wheel. A sample run is the one that produces a real artifact, so this is
    where the check belongs.
    """
    problems = artifact_problems(workdir)
    if not problems:
        return
    with_samples = f" (run with {samples})" if samples else ""
    detail = "\n".join(f"- {problem}" for problem in problems)
    raise ValueError(
        f"the run produced an artifact that is not what it claims to be{with_samples}:\n{detail}"
    )


def _could_not_reach_a_model(result: Any) -> bool:
    """Whether a smoke failed because there was no model, rather than because of the mode.

    The two are different facts: a mode that cannot reach a model is unmeasured, and a
    mode that ran and failed is a defect the emit step has to fix.
    """
    problem = result.problem().lower()
    return any(
        marker in problem
        for marker in ("needs a model client", "model completion failed", "no model", "credentials", "api key")
    )


def _checked_package(ctx: Any, name: str, view: Path | None) -> str:
    """Where the package a smoke checks is: in ``view`` (`package_check`'s project view)
    when it was loaded from one, else the registered package the run recorded
    (``package_path``), else nowhere (empty)."""
    if view is not None:
        return str(registry.workspace_root(Path(view)) / name)
    return str(ctx.facts.get("package_path") or "")


def _agent_nodes(name: str, project: Path | None = None) -> list[str]:
    """The agent nodes of a package's first mode, or an empty list.

    Read from the package rather than from a prompt: "does this mode call a model" is
    a property of its graph. ``project`` is where it is loaded from (`smoke`'s).
    """
    from refactory_dsh import registry

    try:
        package = registry.load(name, project or project_for_nodes())
        mode = package.modes[0]()
        return [node.id for node in mode.build().nodes.values() if node.kind == "agent"]
    except Exception:
        # A package that will not build is the validate gate's finding, not this
        # one's; saying nothing here keeps the two failures distinguishable.
        return []


def write_result(ctx: Any) -> dict[str, Any]:
    """The run's own summary, written where a person can read it."""
    from refactory_dsh.authoring_evidence import require_completion

    require_completion(ctx)
    payload = result_payload(ctx, _mode_contracts(str(ctx.facts["name"])),
                             package_dir=str(ctx.facts.get("package_path") or ""))
    ctx.write_json("create.json", payload)
    return {"created": json.dumps(payload, default=str)}


def result_payload(ctx: Any, contracts: dict[str, list[dict[str, Any]]], *,
                   package_dir: str) -> dict[str, Any]:
    """What create mode's report says about the package a run made: its files, its Task
    binding and contracts (``contracts``, as `_mode_contracts` reads them), its smoke and
    empty-input receipts, its README (at ``package_dir``), the evidence and the audit, any
    damage to the person's input, and for an edit the comparison with what it revises."""
    nodes = [node for mode_nodes in contracts.values() for node in mode_nodes]
    metadata = _binding_metadata([node["task_ref"] for node in nodes if node.get("task_ref")], bool(nodes))
    smoke = ctx.read_json("smoke.json", {}) or {}
    payload = {
        "package": ctx.facts.get("name"),
        "extends": ctx.facts.get("extends"),
        "files": ctx.facts.get("files", []),
        "registered": ctx.facts.get("registered"),
        "smoke_score": ctx.facts.get("smoke_score", smoke.get("score")),
        # What kind of harness this run produced: the Task it is bound to, or that it
        # is the single-shot special case. A reader of the run's own result must not
        # have to infer that from the package.
        **metadata,
        "mode_contracts": contracts,
        # The split the smoke sampled and what a person should know about it.
        "smoke_split": smoke.get("split"),
        "smoke_warnings": smoke.get("warnings") or [],
        "validation_evidence": ctx.read_json("authoring-evidence.json", None),
        "empty_input_check": ctx.read_json("empty-input.json", None),
        **_readme_report(ctx, package_dir),
        "intent_audit": ctx.read_json("intent-audit.json", None),
    }
    from refactory_dsh import empty_input, input_guard
    dropped = (ctx.read_json("brief.json", {}) or {}).get("dropped_links") or []
    damaged = input_guard.damage(ctx.workdir)
    if damaged:
        payload["input_damage"] = damaged
    damage_notice = input_guard.damage_notice(ctx.workdir)
    if damage_notice:
        from refactory_dsh import target_guard
        target_guard.warn(damage_notice)
    warnings = [*payload.pop("warnings", []),
                *filter(None, [damage_notice]),
                *filter(None, [empty_input.warning(payload["empty_input_check"])]),
                *(_dropped_link_warning(str(ctx.facts.get("revision_of") or ctx.facts.get("name")
                                            or "").split("/")[0], link) for link in dropped)]
    if warnings:
        payload["warnings"] = warnings
    if ctx.facts.get("revision_of"):
        revision = ctx.read_json("revision.json", {}) or {}
        payload.update({
            "revision_of": ctx.facts.get("revision_of"),
            "before_score": ctx.facts.get("before_score", revision.get("before_score")),
            "after_score": ctx.facts.get("after_score", revision.get("after_score")),
            "regressed": ctx.facts.get("regressed", revision.get("regressed")),
            "revision_note": ctx.facts.get("revision_note", revision.get("note")),
        })
    return payload


def _readme_report(ctx: Any, package: str | None = None) -> dict[str, Any]:
    """Whether the package the run leaves behind (at ``package``, by default the run's
    ``package_path``) has a README.md.

    New packages are required to have one (C13); edits of existing packages
    warn when it is missing.
    """
    if package is None:
        package = str(ctx.facts.get("package_path") or "")
    if not package or not Path(package).is_dir():
        return {}
    if (Path(package) / "README.md").is_file():
        return {"readme": "README.md"}
    return {"readme": None, "warnings": [
        f"the package {ctx.facts.get('name')!r} has no README.md "
        f"at {package}; every package should carry one"
    ]}


# ── the v2 review phases ───────────────────────────────────────────────────
#
# create-v2 runs three reviews in parallel (a health check, a code review, and an
# adversarial QA director), merges them into one synthesis, and then audits the
# synthesis with an overwatch pass. Our fork/join does the parallel part; these
# ops do the merge and the two gates, so the three verdicts a reader cares about
# (did every review run, is anything blocking, did overwatch pass) are decided by
# the runtime rather than by an agent's summary of itself.

#: The reviews the fork produces, in the order the synthesis reads them.
QA_REVIEWS = (
    "reviews/health-check.md",
    "reviews/code-review.md",
    "reviews/qa.md",
)

#: How a review marks a finding it will not pass with.
BLOCKING_MARK = "BLOCKING"


# ── finding-scope filter ──────────────────────────────────────────────────
#
# A post-build gate (one that reloops to ``emit``) may block only on findings
# about files the builder can change.  A finding citing a run document owned
# by an earlier step is downgraded to a non-blocking note at the gate layer.
#
# Classification uses only the structured form ``<path>: <rest>`` at the
# start of the finding text (after ``blocking_findings`` has stripped the
# ``BLOCKING:`` prefix).  Free-form findings stay blocking.


def _run_doc_owners(workdir: Path) -> dict[str, str]:
    """Map run-document names to their owning node ids.

    Derived from the graph's node ``writes`` declarations in
    ``.refactory/declarations.json``.  A file no node writes is not a run
    document.  Only exact file names are indexed, not directory writes.
    """
    from refactory_dsh.lowering import read_declarations

    decls = read_declarations(workdir)
    owners: dict[str, str] = {}
    for node_id, entry in decls.items():
        if not isinstance(entry, dict):
            continue
        for written in entry.get("writes", ()):
            if isinstance(written, str) and not written.endswith("/"):
                if written not in owners:
                    owners[written] = node_id
    return owners


def classify_finding(
    finding_text: str, run_doc_owners: dict[str, str],
) -> tuple[bool, str | None]:
    """Classify a single finding by its structured target path.

    Only the structured form ``<path>: <rest>`` (where *path* matches a
    node's ``writes`` declaration exactly) names its target.  When that
    path is a run document, the finding becomes non-blocking.  Every other
    finding — free-form text, or a path not in the owners map — stays
    blocking.

    Returns ``(is_blocking, owning_step_or_None)``.
    """
    m = re.match(r'^([\w][\w/._-]*\.\w+):\s', finding_text)
    if not m:
        # Free-form finding, no structured path → stays blocking.
        return (True, None)
    target = m.group(1)
    if target in run_doc_owners:
        return (False, run_doc_owners[target])
    return (True, None)


def scope_filter_findings(
    findings: list[str], workdir: Path,
) -> tuple[list[str], list[str]]:
    """Separate blocking findings from non-blocking notes about run documents.

    Returns ``(blocking, notes)`` where *blocking* are findings that remain
    blocking and *notes* are human-readable strings for downgraded findings.
    """
    owners = _run_doc_owners(workdir)
    if not owners:
        return (list(findings), [])
    blocking: list[str] = []
    notes: list[str] = []
    for finding in findings:
        is_blocking, owning_step = classify_finding(finding, owners)
        if is_blocking:
            blocking.append(finding)
        else:
            target_m = re.match(r'^([\w][\w/._-]*\.\w+):\s', finding)
            target_name = target_m.group(1) if target_m else "?"
            notes.append(
                f"Non-blocking note ({owning_step} owns {target_name}): {finding}"
            )
    return (blocking, notes)


def marks(line: str, marker: str) -> bool:
    """Whether a line states the marker, however a markdown author decorated it.

    A reviewer that writes `**BLOCKING:** the test is deleted` has marked a blocking
    finding, and `line.startswith("BLOCKING")` does not see it. That is not
    hypothetical: a real run merged three reviews into a synthesis that said "0
    blocking finding(s)" and let the QA gate say `proceed` while the same body held
    four bolded blockers — and it was the overwatch pass, refusing to state PASS,
    that caught it.
    """
    cleaned = line.strip().lstrip("*-+>#\t ").lstrip("*_` ")
    return cleaned.upper().startswith(marker.upper())

#: How the overwatch pass states its own verdict.
PASS_MARK = "VERDICT: PASS"


def blocking_findings(text: str) -> list[str]:
    """Current marked findings, without empty verdicts or appended old reports."""
    findings: list[str] = []
    historical = False
    fence: tuple[str, int] | None = None
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        fence_line = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)
        if fence is not None:
            if (fence_line and fence_line[1][0] == fence[0]
                    and len(fence_line[1]) >= fence[1] and not fence_line[2].strip()):
                fence = None
            continue
        if fence_line:
            fence = (fence_line[1][0], len(fence_line[1]))
            continue
        heading = re.match(r"^#{1,6}\s+(.*)$", stripped)
        if heading:
            title = heading[1].strip(" *_`")
            if re.match(r"^(?:current|latest) (?:review|findings|verdict|result|revision)\b", title, re.I):
                historical = False
            elif re.match(r"^(?:previous (?:review|run|attack)|superseded|historical (?:review|findings)|archived review)\b", title, re.I) or re.search(r"\(superseded\)", title, re.I):
                historical = True
        if historical:
            continue
        if stripped.startswith(">"):
            continue
        # `BLOCKING` with no separator after the span is a prose mention
        # (`BLOCKING` finding), not a marker; `BLOCKING`: the CLI crashes is one.
        # A span that quotes more than the marker is refused where the line's
        # start is read, below.
        without_mentions = re.sub(r"`BLOCKING`(?![*_]*\s*[:—–-])", "", stripped, flags=re.I)
        if not re.search(r"BLOCKING", without_mentions, re.I):
            continue
        cleaned = stripped.lstrip("*-+>#\t ")
        cleaned = re.sub(r"^\d+[.)]\s+", "", cleaned).lstrip("*_ ")
        # A line that opens with a code span marks a finding only when the span
        # holds the marker itself (`BLOCKING`, `BLOCKING:`). A span that quotes
        # more, as a review quoting an example does (`- **BLOCKING** x`), is a
        # quotation however its text begins.
        if cleaned.startswith("`"):
            if not re.match(r"`BLOCKING(?:[*_]*\s*[:—–-])?`", cleaned, re.I):
                continue
            cleaned = cleaned[1:]
        # A numbered finding is still a finding, including when its marker is
        # a heading: "### BLOCKING 1: ..." is not an empty section title.
        cleaned = re.sub(
            r"^(BLOCKING[*_`]*)\s+\d+\s*[:.)—–-]\s*", r"\1: ", cleaned, flags=re.I,
        )
        # Retain existing decorated/no-colon finding syntax. A bare BLOCKING
        # heading or a 'Blocking findings' section title carries no finding.
        marked = re.match(r"^BLOCKING(?:(?:[*_`]*\s*[:—–-][*_`]*\s*)|(?:[*_`]+\s+)|\s+)(.*)$", cleaned, re.I)
        if marked is None:
            continue
        # Bare-space/decoration-only match (no separator) requires uppercase BLOCKING.
        # "Blocking finding: `x`" and "**Blocking** finding: `x`" are prose,
        # not findings; "BLOCKING foo" and "**BLOCKING** foo" still are.
        gap = cleaned[8:marked.start(1)]
        if not re.search(r'[:—–\-]', gap) and cleaned[:8] != 'BLOCKING':
            continue
        content = marked[1].strip()
        if heading and not re.match(r"^BLOCKING[*_`]*\s*[:—–-]", cleaned, re.I):
            continue
        verdict_text = re.sub(r"[*_`]", "", content)
        # A numbered/code-formatted title such as "## 11. `BLOCKING:` findings"
        # names a section. Keep actual findings written as headings, however.
        if heading and re.fullmatch(r"(?:findings|issues|defects|items|blockers)[.:]?", verdict_text, re.I):
            continue
        # Reviewers also label their verdict: "BLOCKING defects: none.".
        # Strip only the category, then apply the same narrow negative verdict
        # grammar; "defects: none, except ..." must remain a finding.
        verdict_text = re.sub(
            r"^(?:findings|issues|defects|items|blockers)\s*:\s*", "", verdict_text, flags=re.I,
        )
        # 'none.' is a verdict; the following explanation does not turn it into
        # a defect. 'none, except ...' remains actionable instead of being hidden.
        verdict = re.split(r"[.!](?:\s|$)", verdict_text, maxsplit=1)[0].strip()
        if not content or re.fullmatch(
            r"(?:none|0|no(?: current)?(?: blocking)?(?: findings| issues| defects| items| blockers)?)"
            r"(?:\s*\(current revision\)|\s+(?:in|for)\s+(?:(?:the\s+)?"
            r"(?:(?:current|latest|revised|emitted|reviewed)\s+)+|this\s+)"
            r"(?:artifact|revision|version|package|implementation|code))?", verdict, re.I,
        ):
            continue
        continuation = []
        for following in lines[index + 1:]:
            if not following.strip() or following.lstrip().startswith(("#", "```", "~~~")) or marks(following, BLOCKING_MARK):
                break
            continuation.append(following.strip())
        findings.append("\n".join([content, *continuation]))
    return findings


# ── core and non-core findings ────────────────────────────────────────────
#
# A build is held back only by a defect in its core: an ask in the brief, an
# accepted criterion, a correction or constraint the person gave, or existing
# behaviour it breaks. Every other blocking finding is real work for later, and
# the run delivers with it listed as a follow-up instead of spending a round.

#: What every post-build reviewer is told about classifying its blocking findings.
SEVERITY_RULE = (
    "End the first line of each BLOCKING finding with `[core]` when it breaks an ask in "
    "the brief, an acceptance criterion, a correction or constraint the person gave, or "
    "existing behaviour (a regression: name the test or file:line that shows it), and "
    "with `[non-core]` otherwise: extra tests, docs, edge cases beyond the asks, "
    "refactors and style. A finding with no tag counts as core. Non-core findings do "
    "not hold the change back; its pull request lists them as follow-ups."
)

#: What every reviewer is told about where and how to write the blocking marker
#: (dm-198).  Held by test_every_reviewer_carries_marker_rule.
MARKER_RULE = (
    "Write the blocking marker only at the start of a finding line, in its "
    "plain form: BLOCKING: <path>: <description>. Never wrap it in backticks, "
    "a code span, or quotation marks while explaining a check or describing "
    "the parser. When discussing the marker itself, call it \"the blocking "
    "marker\". Write every real finding as a plain line outside any fenced "
    "code block, because fenced blocks are not read as findings. When you show "
    "the format as an example rather than report a finding, put the example "
    "inside a fenced code block."
)

#: What the overwatch pass is told about its verdict, beside SEVERITY_RULE.
OVERWATCH_VERDICT_RULE = (
    "State `VERDICT: FAIL` only for a core defect or an ask with no evidence; when every "
    "finding left is non-core, state `VERDICT: PASS`."
)

_CORE_TAG = re.compile(r"\[\s*core\b[^\]]*\]", re.I)
_NON_CORE_END = re.compile(r"\[\s*non[\s_-]?core\s*\][\s*_`.]*$", re.I)


def is_non_core(finding: str) -> bool:
    """Whether a finding's first line ends with the non-core tag, and nothing in it is
    tagged core. A tag anywhere else, an untagged finding and a doubly tagged one are
    core, so a missing or misplaced tag never lets a core defect through."""
    lines = finding.strip().splitlines()
    return (bool(lines) and bool(_NON_CORE_END.search(lines[0].strip()))
            and not _CORE_TAG.search(finding))


def split_core(findings: list[str]) -> tuple[list[str], list[str]]:
    """``(core, non_core)``, each in the order given."""
    return ([f for f in findings if not is_non_core(f)],
            [f for f in findings if is_non_core(f)])


def non_core_ride_along(non_core: list[str]) -> str:
    """The part of a repair's feedback that carries the round's non-core findings."""
    if not non_core:
        return ""
    return ("Non-core findings (fix them if it is cheap; otherwise leave them, and the "
            "pull request lists them as follow-ups):\n"
            + "\n".join(f"- {finding}" for finding in non_core))


#: The run's non-core findings at the point each gate let the build through.
FOLLOW_UPS = "reviews/follow-ups.json"


def record_follow_ups(ctx: Any, gate: str, findings: list[str]) -> None:
    """Replace ``gate``'s follow-ups with the findings it proceeded with.

    Called only when the gate proceeds, so a finding a later round fixed is not
    listed, and ``reviews/follow-ups.md`` always says what the delivered change leaves.
    """
    recorded = ctx.read_json(FOLLOW_UPS, {}) if ctx.exists(FOLLOW_UPS) else {}
    if not isinstance(recorded, dict):
        recorded = {}
    recorded[gate] = list(findings)
    ctx.write_json(FOLLOW_UPS, recorded)
    lines = [f"- {item}" for item in follow_ups(ctx)]
    ctx.write_text("reviews/follow-ups.md",
                   "# Follow-ups (non-core findings)\n\n"
                   + ("\n".join(lines) if lines else "None.") + "\n")


def follow_ups(ctx: Any) -> list[str]:
    """Every recorded follow-up, each with the gate that let it through."""
    recorded = ctx.read_json(FOLLOW_UPS, {}) if ctx.exists(FOLLOW_UPS) else {}
    if not isinstance(recorded, dict):
        return []
    return [f"{finding} ({source})" for source, items in recorded.items()
            if isinstance(items, list) for finding in items]


def _review_snapshot(ctx: Any) -> dict[str, Any]:
    reviews: list[dict[str, Any]] = []
    missing: list[str] = []
    for name in QA_REVIEWS:
        text = ctx.read_text(name) if ctx.exists(name) else ""
        if not text.strip():
            missing.append(name)
            continue
        reviews.append({"path": name, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "findings": blocking_findings(text)})
    return {"version": 1, "reviews": reviews, "missing": missing}


def synthesize_qa(ctx: Any) -> dict[str, Any]:
    """Preserve the full reports and publish the current findings used by the gate."""
    snapshot = _review_snapshot(ctx)
    blocking = sum(len(review["findings"]) for review in snapshot["reviews"])
    missing = snapshot["missing"]
    sections = [f"## {review['path']}\n\n{ctx.read_text(review['path']).strip()}"
                for review in snapshot["reviews"]]
    body = (
        "# QA synthesis\n\n"
        f"{len(sections)} review(s) merged, {blocking} blocking finding(s), "
        f"{len(missing)} review(s) missing.\n"
        + ("\n## WARNING: NO REVIEW FROM " + ", ".join(missing) + "\n" if missing else "")
        + "\n" + "\n\n".join(sections) + "\n"
    )
    # ── verifier status section ──
    if ctx.exists("reviews/verification.md"):
        v_text = ctx.read_text("reviews/verification.md").strip()
        if v_text:
            v_findings = list(blocking_findings(v_text))
            body += (f"\n## Verification\n\nVerification: present "
                     f"({len(v_findings)} finding(s)).\n\n{v_text}\n")
        else:
            body += "\n## Verification\n\nVerification: missing (branch failed or empty).\n"
    else:
        body += "\n## Verification\n\nVerification: not run.\n"
    rerun_text = ctx.read_text("reviews/qa-rerun.md").strip() if ctx.exists("reviews/qa-rerun.md") else ""
    if rerun_text:
        rerun_findings = blocking_findings(rerun_text)
        blocking += len(rerun_findings)
        body += (f"\n## reviews/qa-rerun.md (QA director re-run)\n\n{rerun_text}\n")
    manifest = {"version": 1, "digests": {review["path"]: review["sha256"] for review in snapshot["reviews"]},
                "missing": missing}
    body += "\n<!-- refactory-qa-snapshot " + json.dumps(manifest, sort_keys=True) + " -->\n"
    ctx.write_text("reviews/qa-synthesized.md", body)
    return {"qa": body, "qa_blocking": blocking, "qa_missing": len(missing)}


def _check_qa_runs(ctx: Any) -> str:
    """Validate that the QA director actually ran the built mode.

    Returns an empty string if the runs are valid, or a reason string to reloop.
    Only applies when qa_director is part of the graph (full create mode).
    Fast modes use focused_qa instead and skip this check.
    """
    if not ctx.exists("reviews/qa.md"):
        return ""
    if not ctx.exists("reviews/qa-runs.json"):
        return "qa_director did not write reviews/qa-runs.json; it must run the built mode"
    try:
        runs = json.loads(ctx.read_text("reviews/qa-runs.json"))
    except (json.JSONDecodeError, ValueError):
        return "reviews/qa-runs.json is not valid JSON"
    if not isinstance(runs, list) or not runs:
        return "reviews/qa-runs.json must be a non-empty list of runs"
    kinds_seen: set[str] = set()
    for i, run in enumerate(runs):
        if not isinstance(run, dict):
            return f"reviews/qa-runs.json entry {i} is not an object"
        kind = run.get("kind", "")
        if kind not in ("fresh", "literal"):
            return f"reviews/qa-runs.json entry {i} has invalid kind {kind!r}; expected 'fresh' or 'literal'"
        if not run.get("command"):
            return f"reviews/qa-runs.json entry {i} has no command"
        if not run.get("output_excerpt"):
            return f"reviews/qa-runs.json entry {i} has no output_excerpt"
        kinds_seen.add(kind)
    missing_kinds = {"fresh", "literal"} - kinds_seen
    if missing_kinds:
        return f"reviews/qa-runs.json is missing {', '.join(sorted(missing_kinds))} run(s)"
    return ""


def gate_qa(ctx: Any) -> str:
    """Route from current findings, checking the synthesis's review snapshots."""
    text = ctx.read_text("reviews/qa-synthesized.md")
    snapshot = _review_snapshot(ctx)
    manifest = {"version": 1, "digests": {review["path"]: review["sha256"] for review in snapshot["reviews"]},
                "missing": snapshot["missing"]}
    # A synthesis without its snapshot (one written before synthesize_qa recorded it)
    # is not known to be fresh: the reviews and the synthesis run again.
    recorded = re.search(r"<!-- refactory-qa-snapshot (.+) -->\s*$", text)
    try:
        fresh = recorded is not None and json.loads(recorded[1]) == manifest
    except ValueError:
        fresh = False
    from refactory_dsh import authoring_evidence as evidence

    for review in snapshot["reviews"]:
        detail = ctx.read_text(review["path"])
        unavailable = re.search(r"(?im)^\s*UNAVAILABLE:.*$", detail)
        if unavailable:
            evidence.stop_unrepairable("unavailable", unavailable[0])
    scope_notes: list[str] = []
    non_core: list[str] = []
    stale = evidence.current_problems(ctx, ("health_checker", "code_reviewer", "qa_director"))
    if stale:
        reason = "reloop: " + "; ".join(stale)
    elif not fresh:
        reason = "reloop: review reports changed after synthesis; run fresh reviews and synthesis"
    elif snapshot["missing"]:
        reason = "reloop: a review did not run: " + ", ".join(snapshot["missing"])
    elif (qa_runs_problem := _check_qa_runs(ctx)):
        reason = "reask_qa: " + qa_runs_problem
    else:
        # Collect raw findings per review, then apply scope filter.
        raw_findings = [finding for review in snapshot["reviews"]
                        for finding in review["findings"]]
        rerun_text = ctx.read_text("reviews/qa-rerun.md").strip() if ctx.exists("reviews/qa-rerun.md") else ""
        rerun_findings = list(blocking_findings(rerun_text)) if rerun_text else []
        raw_findings.extend(rerun_findings)
        filtered, scope_notes = scope_filter_findings(raw_findings, ctx.workdir)
        # Rebuild with review-path prefixes for the still-blocking findings.
        blocking_indexed: list[str] = []
        idx = 0
        for review in snapshot["reviews"]:
            for finding in review["findings"]:
                if finding in filtered:
                    blocking_indexed.append(f"{review['path']}: {finding}")
                    filtered.remove(finding)  # consume first match
                idx += 1
        for finding in rerun_findings:
            if finding in filtered:
                blocking_indexed.append(f"reviews/qa-rerun.md: {finding}")
                filtered.remove(finding)
        # Only a core defect sends the build back; non-core findings ride along with it.
        core, non_core = split_core(blocking_indexed)
        reason = "reloop: " + "\n".join(core) if core else ""
        if reason and non_core:
            reason += "\n" + non_core_ride_along(non_core)
        if scope_notes:
            note_text = "\n".join(scope_notes)
            if reason:
                reason += "\n" + note_text
    # ── per-changed-function entry validation (design mode only) ──
    deliverable_kind_value = str(ctx.facts.get("deliverable_kind", ""))
    advisory = ""
    if not reason and deliverable_kind_value == "repository_change":
        from refactory_dsh.authoring_evidence import (
            advisory_repo_questions, check_review_questions)
        from refactory_dsh.changed_functions import review_functions
        import json as _json

        changed_fns: list[str] = []
        if ctx.exists("changed-functions.json"):
            try:
                changed_fns = review_functions(_json.loads(ctx.read_text("changed-functions.json")))
            except ValueError:
                pass

        if changed_fns:
            rq_problems: list[str] = []
            _review_file_to_node = {
                "reviews/health-check.md": "health_checker",
                "reviews/code-review.md": "code_reviewer",
                "reviews/qa.md": "qa_director",
            }
            for review in snapshot["reviews"]:
                reviewer_name = _review_file_to_node.get(
                    review["path"],
                    review["path"].rsplit("/", 1)[-1].replace(".md", "").replace("-", "_"),
                )
                review_text_content = ctx.read_text(review["path"])
                rq_problems.extend(
                    check_review_questions(review_text_content, changed_fns, reviewer_name))
            if rq_problems:
                advisory = advisory_repo_questions(rq_problems)

    # ── verifier advisory handling ──
    from refactory_dsh.verification import parse_verification_findings
    verifier_raw = parse_verification_findings(ctx) if ctx.exists("reviews/verification.md") else []
    verifier_filtered = [f for f in verifier_raw
                         if f != "reviews/verification.md is empty or missing"]
    verifier_text = "\n".join(verifier_filtered) if verifier_filtered else ""
    verifier_rebuttals: list[str] = []

    # ── C18: check that QA runs did not modify the person's input ──
    from refactory_dsh import input_guard
    try:
        input_guard.check(ctx.workdir)
    except input_guard.InputChanged as exc:
        if exc.repeated:
            paths = [inp.path for inp in input_guard._load_inputs(ctx.workdir)]
            path_str = ", ".join(str(p) for p in paths[:3])
            # A run-ending limit, never retried by either runtime: a retry would
            # find nothing new (the damage is recorded) and let the gate pass.
            raise BuildLoopStop(
                f"{input_guard.stop_notice(ctx.workdir)}"
                f"your input {path_str} was written again after the build went back for a "
                f"fix ({'; '.join(exc.changes[:3])}), so the fix did not stop it (or "
                "something else wrote there); restore it from your own copy and rerun"
            ) from exc
        detail = (
            f"a QA run modified the person's input: {'; '.join(exc.changes[:3])}. "
            "A created mode must never write into its input folders"
        )
        evidence.record(ctx, {"status": "code_failure", "detail": detail,
                              "smoke": ctx.read_json("smoke.json", {}),
                              "revision": ctx.read_json("revision.json", None)})
        from refactory_dsh.fast_ops import _repair
        return (_repair if "repair_attempts" in ctx.knobs else repair)(ctx, [detail])

    # Case 1: QA blocking + verifier findings → combine
    if reason and verifier_text:
        reason += "\n[verifier] " + verifier_text + "\n\n" + VERIFIER_RESPONSE

    if reason:
        ctx.write_text("reviews/qa-gate.txt", reason + "\n")
        ctx.set_fact("qa_gate", reason)
        _write_finding_sources_full(ctx, snapshot, verifier_filtered)
        if reason.startswith("reask_qa:"):
            prior = int(ctx.facts.get("qa_reasks", 0))
            if prior >= 1:
                return Verdict("halt", f"QA could not produce run evidence: {reason.removeprefix('reask_qa: ')}")
            ctx.set_fact("qa_reasks", str(prior + 1))
            qa_runs = ctx.workdir / "reviews" / "qa-runs.json"
            if qa_runs.is_file():
                qa_runs.unlink()
            return Verdict("reask_qa", reason)
        return repair(ctx, [reason], kind='review') if ctx.exists(evidence.EVIDENCE) else Verdict("reloop", reason)

    # Case 2: Only verifier findings, QA passed. The verifier never gets a builder
    # round of its own: Overwatch reads what it found and sends the build back only
    # for a finding that breaks an ask, and the pull request lists the rest.
    verifier_rebuttals = _parse_verifier_rebuttals_full(ctx) if verifier_filtered else []
    record_verification_unresolved(ctx, verifier_filtered, verifier_rebuttals)

    # Case 3: No core defect — proceed, with any non-core findings as follow-ups
    record_follow_ups(ctx, "qa", non_core)
    found = (f"no core defect; {len(non_core)} non-core finding(s) are follow-ups"
             if non_core else "nothing blocking")
    # Before the advisory: delivery reads the repository-question advisory to the end.
    notes = "".join(f"{note}\n" for note in (
        *scope_notes, *(f"follow-up: {finding}" for finding in non_core), advisory) if note)
    ctx.write_text("reviews/qa-gate.txt",
                   ("proceed: no core finding\n" if non_core else "proceed: no blocking finding\n")
                   + notes)
    ctx.set_fact("qa_gate", f"(the reviews found {found})" + (f"\n{advisory}" if advisory else ""))
    ctx.write_text("validation.txt", "(reviews passed)\n")
    ctx.set_fact("validation", "(reviews passed)")
    _write_finding_sources_full(ctx, snapshot, verifier_filtered,
                                rebuttals=verifier_rebuttals, proceeding=True)
    return "proceed"


def _finding_description(finding: str) -> str:
    """Strip the optional file:line: prefix from a verifier finding for matching."""
    m = re.match(r'\S+:\d+:\s*', finding)
    return finding[m.end():] if m else finding


def _parse_verifier_rebuttals_full(ctx: Any) -> list[str]:
    """The builder's rebuttals of the verifier's findings (`verifier_rebuttals`)."""
    return verifier_rebuttals(ctx)


_FULL_REVIEW_FILE_TO_NODE = {
    "reviews/health-check.md": "health_checker",
    "reviews/code-review.md": "code_reviewer",
    "reviews/qa.md": "qa_director",
}


def _write_finding_sources_full(ctx: Any, snapshot: dict[str, Any],
                                verifier_findings: list[str],
                                rebuttals: list[str] | None = None,
                                proceeding: bool = False) -> None:
    """Write reviews/finding-sources.json on every gate_qa visit (full mode)."""
    existing: list[dict[str, Any]] = []
    if ctx.exists("reviews/finding-sources.json"):
        try:
            existing = json.loads(ctx.read_text("reviews/finding-sources.json"))
        except (json.JSONDecodeError, ValueError):
            existing = []

    round_num = max((e.get("last_round", 0) for e in existing), default=0) + 1
    rebuttals = rebuttals or []

    current: dict[tuple[str, str], str] = {}
    for review in snapshot["reviews"]:
        source = _FULL_REVIEW_FILE_TO_NODE.get(
            review["path"],
            review["path"].rsplit("/", 1)[-1].replace(".md", "").replace("-", "_"),
        )
        for finding in review["findings"]:
            current[(source, finding)] = review["path"]

    for finding in verifier_findings:
        current[("verifier", finding)] = "reviews/verification.md"

    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in existing:
        key = (entry["source"], entry["finding"])
        seen.add(key)
        entry = dict(entry)
        if key in current:
            entry["last_round"] = round_num
            if entry["source"] == "verifier" and any(_finding_description(entry["finding"]).lower() in r.lower() for r in rebuttals):
                entry["fate"] = "rebutted"
            else:
                entry["fate"] = "unresolved"
        else:
            entry["fate"] = "fixed"
        entries.append(entry)

    for key, review_path in current.items():
        if key not in seen:
            source, finding = key
            fate = "unresolved"
            if source == "verifier" and any(_finding_description(finding).lower() in r.lower() for r in rebuttals):
                fate = "rebutted"
            entries.append({
                "source": source, "review_path": review_path,
                "finding": finding, "first_round": round_num,
                "last_round": round_num, "fate": fate,
            })

    ctx.write_text("reviews/finding-sources.json",
                   json.dumps(classify_finding_sources(entries, round_num, proceeding),
                              indent=2) + "\n")


def classify_finding_sources(entries: list[dict[str, Any]], round_num: int,
                             proceeding: bool) -> list[dict[str, Any]]:
    """Give each finding record its class, and its fate when the gate let the build through.

    A non-core finding still open in the round the gate proceeded on is a follow-up.
    """
    for entry in entries:
        entry["class"] = "non-core" if is_non_core(entry["finding"]) else "core"
        if (proceeding and entry["class"] == "non-core" and entry["last_round"] == round_num
                and entry["fate"] == "unresolved"):
            entry["fate"] = "follow-up"
    return entries


#: Where a builder answers the verifier's findings: its own output file, since a builder
#: that works in a workspace no longer writes emit.txt (`workspace.collect` derives it).
VERIFIER_RESPONSE_FILE = "verifier-response.md"

#: What a builder sent back for a core defect is told about the verifier's findings
#: that ride along with it, when it writes its own emission (create, edit, fast-create):
#: its answers go in emit.txt.
VERIFIER_RESPONSE = ("For each verifier finding, respond in emit.txt under "
                     "## Verifier findings with the finding, then: fixed, or "
                     "rebutted: <reason> <file:line>")

#: The same, for a builder that works in a workspace (design_fast's), whose emit.txt is
#: derived from its diff: its answers are its final message, saved as their own file.
VERIFIER_RESPONSE_WORKSPACE = ("For each verifier finding, answer in your final message, which is saved as "
                               f"{VERIFIER_RESPONSE_FILE}: the finding, then fixed, or "
                               "rebutted: <reason> <file:line>")


def verifier_rebuttals(ctx: Any) -> list[str]:
    """The builder's answers to the verifier: its ``fixed`` and ``rebutted:`` lines.

    Read from `VERIFIER_RESPONSE_FILE`, the builder's final message: the lines of its
    ``## Verifier findings`` section when it has one, else every line. From that section
    of emit.txt for a builder that still writes its emission itself.
    """
    if ctx.exists(VERIFIER_RESPONSE_FILE):
        lines = ctx.read_text(VERIFIER_RESPONSE_FILE).splitlines()
        sectioned = any(line.strip().startswith("## Verifier findings") for line in lines)
    elif ctx.exists("emit.txt"):
        lines = ctx.read_text("emit.txt").splitlines()
        sectioned = True
    else:
        return []
    in_section = not sectioned
    rebuttals: list[str] = []
    for line in lines:
        stripped = line.strip()
        if sectioned and stripped.startswith("## Verifier findings"):
            in_section = True
            continue
        if in_section:
            if sectioned and (stripped.startswith("## ") or stripped.startswith("===FILE:")):
                break
            if "rebutted:" in stripped.lower() or "fixed" in stripped.lower():
                rebuttals.append(stripped)
    return rebuttals


def record_verification_unresolved(ctx: Any, findings: list[str], rebuttals: list[str]) -> None:
    """Write this round's verifier findings, each with the builder's rebuttal if any.

    Overwatch reads the file and the pull request lists it. A round with no finding
    empties it, so an earlier round's findings are never reported as current.
    """
    lines = []
    for finding in findings:
        desc = _finding_description(finding)
        reb = next((r for r in rebuttals if desc.lower() in r.lower()), None)
        lines.append(finding + (f" — {reb}" if reb else ""))
    if lines or ctx.exists("reviews/verification-unresolved.md"):
        ctx.write_text("reviews/verification-unresolved.md",
                       "\n".join(lines) + ("\n" if lines else ""))


def gate_overwatch(ctx: Any) -> str:
    """Proceed when the overwatch pass stated PASS, raised no core finding, and the
    evidence, intent audit and correction audit all hold."""
    text = ctx.read_text("reviews/overwatch.md")
    from refactory_dsh import authoring_evidence as evidence

    unavailable = re.search(r"(?im)^\s*UNAVAILABLE:.*$", text)
    if unavailable:
        evidence.stop_unrepairable("unavailable", unavailable[0])

    # Compute four separate problem categories so the reason names each one.
    evidence_problems = evidence.current_problems(ctx, ("overwatch",))
    audit_problems_list = evidence.audit_problems(ctx)
    correction_problems = evidence.correction_audit_problems(ctx)
    review_findings_raw = blocking_findings(text)
    review_findings, ow_scope_notes = scope_filter_findings(review_findings_raw, ctx.workdir)
    # Non-core findings never block; a FAIL verdict always does, because the overwatch
    # is told to state PASS when only non-core findings remain.
    review_findings, ow_non_core = split_core(review_findings)
    verdict = text.strip().splitlines()[-1].strip() if text.strip() else ""
    passed = verdict == PASS_MARK

    if (passed and not evidence_problems and not audit_problems_list
            and not review_findings and not correction_problems):
        record_follow_ups(ctx, "overwatch", ow_non_core)
        not_measured = evidence.correction_audit_advisories(ctx)
        ctx.write_text("reviews/overwatch-gate.txt", "proceed: overwatch passed\n"
                       + "".join(f"follow-up: {finding}\n" for finding in ow_non_core)
                       + (evidence.advisory_correction_audit(not_measured) + "\n"
                          if not_measured else ""))
        ctx.set_fact("overwatch_review", "(overwatch passed)")
        ctx.write_text("validation.txt", "(overwatch passed)\n")
        ctx.set_fact("validation", "(overwatch passed)")
        return "proceed"

    # ── Correction-audit path: route to repair, not back to overwatch ────
    if (passed and not review_findings
            and not evidence_problems and not audit_problems_list
            and correction_problems):
        reason = ("correction audit: " + "; ".join(correction_problems)
                  + "\n" + _excerpt(text, 2000))
        ctx.write_text("reviews/overwatch-gate.txt", reason + "\n")
        ctx.set_fact("overwatch_review", reason)
        ctx.write_text("validation.txt", reason + "\n")
        ctx.set_fact("validation", reason)
        return repair(ctx, [reason], kind='review')

    # ── Audit-only path: code is not at fault ────────────────────────────
    # When VERDICT: PASS, no blocking findings and no evidence problems,
    # but audit_problems exist, route back to overwatch without spending
    # an attempt.  gate_overwatch's max_iterations bounds this.
    if (passed and not review_findings
            and not evidence_problems and audit_problems_list):
        reason = ("intent audit problems: "
                  + "; ".join(audit_problems_list)
                  + "\n" + _excerpt(text, 2000))
        ctx.write_text("reviews/overwatch-gate.txt", reason + "\n")
        ctx.set_fact("overwatch_review", reason)
        ctx.write_text("validation.txt", reason + "\n")
        ctx.set_fact("validation", reason)
        return Verdict("audit", reason)

    # ── Reloop path: at least one non-audit problem ──────────────────────
    parts: list[str] = []
    if evidence_problems:
        parts.append("evidence problems: " + "; ".join(evidence_problems))
    if audit_problems_list:
        parts.append("intent audit problems: " + "; ".join(audit_problems_list))
    if correction_problems:
        parts.append("correction audit: " + "; ".join(correction_problems))
    if review_findings:
        parts.append("blocking review findings: " + "; ".join(review_findings))
    if not passed:
        parts.append(
            f"overwatch verdict is missing or not {PASS_MARK!r}"
            f" (last line: {verdict!r})"
        )
    if ow_scope_notes:
        parts.append("non-blocking notes: " + "; ".join(ow_scope_notes))
    reason = ("reloop: " + "; ".join(parts) + "\n"
              + (non_core_ride_along(ow_non_core) + "\n" if ow_non_core else "")
              + _excerpt(text, 2000))
    ctx.write_text("reviews/overwatch-gate.txt", reason + "\n")
    ctx.set_fact("overwatch_review", reason)
    ctx.write_text("validation.txt", reason + "\n")
    ctx.set_fact("validation", reason)
    return repair(ctx, [reason], kind='review') if ctx.exists(evidence.EVIDENCE) else Verdict("reloop", reason)
