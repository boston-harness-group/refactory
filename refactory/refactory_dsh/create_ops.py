"""The operations create-mode's own graph calls.

Creating a package is a mode like any other: it has a graph, it runs through the
same executor, and its gate refuses a package that will not run. The difference
is only what it produces — a directory of Python that becomes a new package.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

from refactory_dsh import package_contract, registry
from refactory_dsh.run import BuildLoopStop
from refactory_dsh.paths import project_root, project_for_nodes, project_for_writes
from refactory_dsh.nn import Package, PackageError, Verdict, validate_state
from refactory_dsh.repo_change import EMISSION_PATH

#: The markers the emit agent uses to separate files. JSON would need every newline
#: escaped, which is where a generated source file usually dies. A block is a whole
#: file (``FILE``) or the removal of one (``DELETE``, with no body): an edit starts
#: from the package it revises, so a file the answer leaves out is kept, and a
#: deletion is how the answer says a file must go.
BLOCK_MARKER = re.compile(
    rf"^===(FILE|DELETE):\s*({EMISSION_PATH})\s*===\s*$", re.MULTILINE
)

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
    "create needs --task module:Class (a harness for many items: it runs once for each "
    "item the Task lists) or --single (a harness for one input). Add one and run the "
    "command again (as knobs: task_ref or single_shot)."
)

#: Where `prepare` writes the authoring API, the reference package's source and (`survey`)
#: the full survey, in the run directory: prompts point at them rather than inline them.
API_FILE = "api.md"
REFERENCE_FILE = "reference.md"
SURVEY_FILE = "survey.md"

def _node_kinds_section() -> str:
    """Generated from graph.py and declarations.py: one line per node kind."""
    from refactory_dsh.nn.graph import NODE_KINDS, MAX_PARALLELISM
    from refactory_dsh.nn.fork import MAX_WORKERS
    from refactory_dsh.nn.declarations import KINDS as MEM_KINDS, RETENTIONS

    _KIND_LINE = {
        "op": "op — runs a `call` function; may use threads or ProcessPoolExecutor.",
        "agent": "agent — runs a model session with `prompt_template`; "
                 "per-node `route` overrides model/effort/output cap.",
        "gate": "gate — returns a verdict (one of its out-edges' conditions); "
                "kinds: fn, user, agent.",
        "fork": "fork — starts concurrent branches listed in `targets` "
                f"(up to {MAX_WORKERS} at once); `optional_targets` tolerate failure.",
        "join": "join — waits for all `sources` to finish before continuing.",
        "data": "data — runs a subgraph (`subgraph_entry`→`subgraph_exit`) "
                "once per item; `parallelism` > 1 runs items concurrently "
                f"(up to {MAX_PARALLELISM}); bind a `parallelism_knob` to "
                "control it at run time.",
    }
    for kind in NODE_KINDS:
        if kind not in _KIND_LINE:
            raise ValueError(f"node kind {kind!r} has no API line in _node_kinds_section")

    lines = ["Node kinds:"]
    for kind in NODE_KINDS:
        lines.append(f"  {_KIND_LINE[kind]}")
    lines.append(
        f"Memory — declare with nn.Memory(namespace, kind={'/'.join(MEM_KINDS)}, "
        f"retention={'/'.join(RETENTIONS)}) in the mode's memory() method."
    )
    return "\n".join(lines)


#: The `refactory_dsh.outcomes` names a built mode calls, which api.md lists with their real
#: arguments (`_outcomes_section`): a builder that saw `run_tests` only in an example
#: guessed `timeout_s=` and lost a build (c2_rc4_1210_0550). Every `outcomes.<name>` the
#: API's text uses must be here (test_create_api).
OUTCOMES_HELPERS = ("run_tests", "run_script", "claim_from_tests", "claim_from_script",
                    "record_claim", "not_reproducible", "Unreachable")
#: What those helpers return, listed by their fields and properties.
OUTCOMES_RESULTS = ("TestOutcome", "ScriptOutcome", "ClaimRun")


def _call_signature(obj) -> str:
    """``obj``'s parameters as code calls them (names, defaults, ``*``), without
    annotations, and its return type."""
    import inspect

    signature = inspect.signature(obj)
    bare = signature.replace(
        parameters=[p.replace(annotation=inspect.Parameter.empty)
                    for p in signature.parameters.values()],
        return_annotation=inspect.Signature.empty)
    returns = signature.return_annotation
    if inspect.isclass(obj) or returns is inspect.Signature.empty:
        return str(bare)
    return f"{bare} -> {returns if isinstance(returns, str) else inspect.formatannotation(returns)}"


def _first_sentence(obj) -> str:
    """The first sentence of ``obj``'s docstring, on one line, in api.md's backticks."""
    import inspect
    import re

    paragraph = (inspect.getdoc(obj) or "").split("\n\n", 1)[0]
    text = " ".join(paragraph.split()).replace("``", "`")
    match = re.match(r"(.+?\.)(\s|$)", text)
    return match.group(1) if match else text


def _example_names() -> dict[str, list[str]]:
    """The `refactory_dsh` names the worked examples (`examples.ROOT`, what `reference.md`
    shows a builder) use, by module, in the order first seen: `module.name` after
    ``from refactory_dsh import module``, and ``name`` after ``from refactory_dsh.module
    import name``."""
    import ast

    from refactory_dsh import examples

    found: dict[str, list[str]] = {}

    def note(module: str, name: str) -> None:
        names = found.setdefault(module, [])
        if name not in names:
            names.append(name)

    for path in sorted(examples.ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text())
        modules = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "refactory_dsh":
                modules.update({alias.asname or alias.name: alias.name for alias in node.names})
            elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("refactory_dsh."):
                for alias in node.names:
                    note(node.module.split(".", 1)[1], alias.name)
        for node in ast.walk(tree):
            if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                    and node.value.id in modules):
                note(modules[node.value.id], node.attr)
    return found


#: Called by no worked example but by builders, who guessed its arguments: a builder
#: passed `worktree.venv_bin` an argument, and it takes none.
EXTRA_HELPERS = {"worktree": ("venv_bin",)}
#: What the helpers section lists by its fields: what `worktree.recorded` returns.
HELPER_RESULTS = {"worktree": ("Worktree",)}
#: Modules api.md covers elsewhere: `nn` is the authoring API itself, `outcomes` has its
#: own section, the text above gives `repo_change`'s steps and the reproduction gate
#: (`repro_gate`) (each module the examples use must be one of these or in the helpers
#: section: test_create_api).
COVERED_MODULES = ("nn", "outcomes", "repo_change", "repro_gate")


def _helper_line(prefix: str, obj) -> str:
    return f"  {prefix}{_call_signature(obj)} — {_first_sentence(obj)}"


def _fields(cls) -> list[str]:
    import dataclasses

    public = [field.name for field in dataclasses.fields(cls) if not field.name.startswith("_")]
    return public + [attr for attr, value in vars(cls).items()
                     if isinstance(value, property) and not attr.startswith("_")]


def _outcomes_section() -> str:
    """Generated from outcomes.py: each helper's real signature and the first sentence of
    its docstring, and the fields of what they return, so api.md cannot drift from the code.
    The helpers are `OUTCOMES_HELPERS` and every other outcomes name the worked examples use."""
    from refactory_dsh import outcomes

    used = _example_names().get("outcomes", [])
    helpers = [*OUTCOMES_HELPERS, *(name for name in used if name not in OUTCOMES_HELPERS
                                    and callable(getattr(outcomes, name)))]
    constants = [name for name in used if name.isupper() and name not in ("BEFORE", "AFTER")]
    lines = ["Outcomes helpers (`from refactory_dsh import outcomes`), generated from the code; "
             "pass only these arguments:"]
    lines += [_helper_line(f"outcomes.{name}", getattr(outcomes, name)) for name in helpers]
    lines.append(f"  `stage` is outcomes.BEFORE ({outcomes.BEFORE!r}) or outcomes.AFTER "
                 f"({outcomes.AFTER!r})"
                 + ("; the worked examples also use " if constants else "")
                 + ", ".join(f"outcomes.{name} ({getattr(outcomes, name)!r})" for name in constants)
                 + ".")
    for name in OUTCOMES_RESULTS:
        if name not in helpers:
            lines.append(f"  {name}: {', '.join(_fields(getattr(outcomes, name)))}.")
    keys = ", ".join(outcomes.NOT_REPRODUCIBLE_KEYS)
    lines.append(f"  outcomes.not_reproducible returns a dict with the keys {keys}: an op that "
                 f"returns it as is lists {keys} in its produces; the worked examples remap it: "
                 f"`{NOT_REPRODUCIBLE_REMAP}`, with claim_verdict in produces.")
    return "\n".join(lines)


#: How the worked examples report `not_reproducible`'s result as a fact of their own
#: (test_create_api pins it to the examples' code).
NOT_REPRODUCIBLE_REMAP = 'return {"claim_verdict": verdict["verdict"]}'


def _helpers_section() -> str:
    """Generated from the worked examples and the code: every `refactory_dsh` name the
    examples use from a module not covered elsewhere (`COVERED_MODULES`), with
    `EXTRA_HELPERS`; a function or class by its real signature and docstring's first
    sentence, a constant by its value, and `HELPER_RESULTS` by their fields."""
    from importlib import import_module

    lines = ["Other helpers the worked examples call, generated from the code; pass only "
             "these arguments:"]
    used = _example_names()
    for module in sorted({*used, *EXTRA_HELPERS} - set(COVERED_MODULES)):
        loaded = import_module(f"refactory_dsh.{module}")
        for name in [*used.get(module, ()), *EXTRA_HELPERS.get(module, ())]:
            obj = getattr(loaded, name)
            lines.append(_helper_line(f"{module}.{name}", obj) if callable(obj)
                         else f"  {module}.{name} = {obj!r}")
        for name in HELPER_RESULTS.get(module, ()):
            lines.append(f"  {module}.{name}: {', '.join(_fields(getattr(loaded, name)))}.")
    return "\n".join(lines)


#: The `RunContext` attributes api.md describes from their `#:` comments in its definition.
#: Only values that mean the same on the walker and the spine: `ctx.iteration` (a whole-run
#: step count on the walker, always 0 on the spine) is left out, so packages never use it.
RUN_CONTEXT_ATTRIBUTES = ("attempt",)


def _run_context_section() -> str:
    """Generated from RunContext's definition: the `#:` comment above each attribute in
    `RUN_CONTEXT_ATTRIBUTES`, so api.md says what the code says it is."""
    import inspect
    import re

    from refactory_dsh.nn.executor.context import RunContext

    source = inspect.getsource(RunContext.__init__)
    lines = []
    for name in RUN_CONTEXT_ATTRIBUTES:
        match = re.search(rf"((?:[ \t]*#:.*\n)+)(?:[ \t]*#(?!:).*\n)*[ \t]*self\.{name}\b", source)
        if match is None:
            raise ValueError(f"RunContext.{name} has no `#:` comment for api.md")
        text = " ".join(line.strip()[2:].strip() for line in match.group(1).splitlines())
        lines.append(f"  ctx.{name} — {text}")
    return "\n".join(lines)


_API_BODY = """\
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

        # What score() measures, declared: the outer loop refuses a scored mode without
        # it. A mode bound to a Task leaves this out; its Task declares the metrics.
        metrics = {"best": nn.Metric("the best value the run found", "maximize")}

        def score(self, run):              # read run.facts here, never a knob
            return float(run.facts["best"])

        def ports(self):                   # the outputs a person or another mode reads
            return (nn.Port("best", "best.json", media_type="application/json"),)

        def invariants(self):              # what the validator must keep true
            return (nn.fact_produced("best"),)

        def insertable(self):              # blocks a structural edit may add
            return (nn.Node("observe", "op", call="refactory_packages.my_pkg.ops:observe",
                            reads=("a.json",), writes=("observations.json",),
                            produces=("spread",)),)

    PACKAGE = nn.Package(name="my_pkg", description="...", modes=(MyMode,),
                         ops=("refactory_packages.my_pkg.ops",))
    INPUTS = ()        # the knobs for the person's inputs, optional ones too, e.g. ("data_dir",)

For required deliverables that score() does not measure, protect their actual
producer in invariants(), e.g. nn.artifact_produced("solution.md", by="explain").
This refuses removing that producer even when another node can write a fallback
file with the same name. It is a structural constraint, not proof of semantic
quality: run checks must still reject absent or placeholder content, and reviews
must inspect the actual delivered output. Invariants are code outside the optimizer's state;
notes and optimization intent alone are not enforceable constraints.

Declare INPUTS beside PACKAGE: every knob for the person's own input, optional ones too: a
file, a folder, or text given as a path or inline (inline text is left as it is). A run points the knob at a writable copy inside the run, so an op
never sees the person's original; a repo_change mode's `target` points at the run's
snapshot or clone. Never construct a path to input-copies/ or read a path the person named
by any other route.

An agent's shell commands have no network: declare NETWORK = True beside PACKAGE when an
agent must install packages or fetch something (outbound only; the host's own services
stay out of reach). The model calls themselves never need it.

An agent's temporary files go in `$TMPDIR` (`os.environ["TMPDIR"]`), which is inside the run folder; never hard-code `/tmp`.

A package that calls an outside service declares the keys it needs as `SECRETS = ("NAME",)` beside PACKAGE. In the self-check the keys are dummies and the network is off, so a live call raises `outcomes.Unreachable`, which is expected there. The person's first real run is the live check.

A package that needs libraries (numpy, scipy, torch, …) lists them in `requirements.txt`
beside its `__init__.py`, in pip format. Refactory builds and manages the environment
automatically; only ops and agents use the libraries (never import them in `mode.py` or
`__init__.py`).

An operation is a plain function of the run context:

    def first(ctx):
        value = int(ctx.knob("rounds", 3))      # read a declared knob
        ctx.write_json("a.json", {"value": value})   # write a file you declared
        return {"a": value}                     # return the facts you declared

The context offers `ctx.knob(name, default)`, `ctx.read_json(name, default)`,
`ctx.write_json(name, payload)`, `ctx.write_text`, `ctx.append_text`,
`ctx.read_text`, `ctx.exists`, `ctx.set_fact(name, value)`, `ctx.facts`,
`ctx.task` (what the run was started with), `ctx.workdir`, `ctx.model`,
`ctx.attempt` (use it for retry limits and loop visits):
<<RUN_CONTEXT>>
After an agent node runs on a worker or walker (the default for `refactory run` and the GUI), `ctx.facts["{node_id}_reply"]` holds its conversational reply (set automatically; no declaration needed).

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
`verification.wire_verification(graph, check_node=..., proceed_target=..., output_kind=...,
success_condition=...)`, with the plan's `output` kind and success condition, after
the check and report edges are connected, to add the design-blind verifier between
the check gate and the proceed target.  This custom form is used by packages.
`refactory_packages.fix_pack` is a complete example. `target` may be a git repository or a
plain folder: `repo_change.locate` clones a repository (with the person's uncommitted and
untracked changes committed on top) or snapshots a plain folder into the run, never writes
to it, and `repo_change.report` returns the change as `result/changes.patch` and the changed
files under `result/files/`, with the command that applies them in the report's `apply`.
The `branch_in_target` knob, off by default, makes the run's branch in the repository
instead; declare it with `**repo_change.knobs()`, never turn it on by default. A built mode never runs `git init`, `chmod` or `git commit`
in a target or input folder itself, nor makes one writable.

A mode acting on a claim (a bug report, a defect: brief.json's `claim`) keeps its checks
of the claim with `refactory_dsh.outcomes` and acts on what `record_claim` returns:

    from refactory_dsh import outcomes

    before = outcomes.record_claim(ctx.workdir, outcomes.BEFORE, outcomes.claim_from_tests(
        outcomes.run_tests([...], cwd=copy)))
    if not before.holds:
        verdict = outcomes.not_reproducible(ctx.workdir, before)   # changes nothing
        return {"claim_verdict": verdict["verdict"]}   # declared in this node's produces

A reproducer or fix patch given as input is checked this way before any agent; a test or
script the agent writes is recorded on its first version. The package check runs the mode
once with `record_claim` forced to return holds=False: it must end not reproducible, write
nothing and, when the reproduction was given, call no model. A before-check that says the
claim holds without running anything is a placebo and is refused.
Every outcomes helper's arguments, and the keys `not_reproducible` returns, are listed
under "Outcomes helpers" at the end; the other helpers the worked examples call after it.

A test a mode writes must import the repository's real code. Call
`repro_gate.import_stubbing(tree, copy)` before judging it: it returns why the test made
an import of its own (a `.py` stub it writes, an entry patched into `sys.modules`, an
import hook, or a copy of the code behind `except`), and `repro_gate.from_repo(import_node,
copy)` says whether an import is the repository's own module.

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

API = (_API_BODY.replace("<<RUN_CONTEXT>>", _run_context_section()) + "\n"
       + package_contract.API_NOTE + "\n" + _node_kinds_section() + "\n"
       + _outcomes_section() + "\n" + _helpers_section() + "\n")

#: What the prompts show of the API (the ``api`` fact): where it is, and what it covers,
#: so a node knows what to look up. The text itself is `API_FILE`.
def _api_fact() -> str:
    from refactory_dsh.nn.graph import NODE_KINDS
    kinds = ", ".join(NODE_KINDS)
    return (
        f"The authoring API is in `{API_FILE}` in the run directory; read it in full before "
        "you plan, design or write code against it. It covers: a package's "
        "`PACKAGE = nn.Package(...)` and a mode's `declare()`, `build()`, `score()` with "
        "the `metrics` that say what it measures, "
        "`invariants()` (which protect required deliverables score() does not measure), "
        "`ports()` and `insertable()`; operations as plain functions of the run context, "
        "and what the context offers; missing input as an error, never a reason to invent one; parsing an "
        "agent's JSON answer with `parse_agent_json`; gates and `nn.Verdict`; declared "
        "libraries in `requirements.txt` (refactory builds and manages the environment); "
        "`repo_change`'s steps for a mode that changes a repository; the generated-package "
        "namespace; confined execution of model-written code; every node kind ("
        f"{kinds}) with their required fields and concurrency limits, Memory "
        "declarations, and per-node route; and the rules the validator enforces."
    )

API_FACT = _api_fact()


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
    from refactory_dsh.nn.package import check_name

    problem = check_name(name)
    if problem:
        raise ValueError(problem)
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
    # and emit prompts state them, and read by the package check (`check_package`) so a
    # mode that hardcodes a fixture instead is refused rather than shipped.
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
    reference = write_reference(ctx, revision, extends, brief)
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


def record_perspectives(ctx: Any) -> dict[str, Any]:
    """Set the ``strategy_plan`` fact from the perspective plan the writer wrote.

    The perspectives step writes ``strategy-plan.json`` and the perspective
    files (``strategy/<slug>.md``).  This op reads the plan and formats it
    into the fact that tells ``synthesize_strategy`` what to compile,
    the same shape ``skip_perspectives`` sets when perspectives are off.

    It also reads every perspective file and concatenates them into
    ``perspectives_content`` so the synthesis prompt carries the full text
    and the agent does not need file-read tool calls (which cause O(N²)
    token growth in multi-turn runtimes).
    """
    raw = ctx.read_text("strategy-plan.json")
    entries = _plan(raw)
    if not entries:
        return {
            "strategy_plan": "(perspectives were written but their plan did not parse)",
            "perspectives_content": "",
        }
    lines = []
    content_parts: list[str] = []
    for entry in entries:
        slug = entry.get("slug") or entry.get("perspective") or ""
        perspective = entry.get("perspective") or slug
        ids = entry.get("ids") or []
        lines.append(f"- **{perspective}** (`strategy/{slug}.md`): {', '.join(ids)}")
        path = f"strategy/{slug}.md"
        if ctx.exists(path):
            content_parts.append(f"### {perspective} (`{path}`)\n\n{ctx.read_text(path)}")
    return {
        "strategy_plan": "\n".join(lines),
        "perspectives_content": "\n\n---\n\n".join(content_parts),
    }


_RESEARCH_SOURCE_FILES = ("survey.md", "api.md", "reference.md", "graph-context.md")
#: The research director's one line on `REFERENCE_FILE`, when it holds a package's source
#: (an extended or revised package's, or a worked example's; not the skeleton): a search
#: of the disk for that package is wasted (c2/d1_rc3_1209_2344: 10-20 min in a home-wide
#: ``find`` for the worked example's package).
REFERENCE_WHOLE = ("`reference.md` in the run directory holds the reference package's "
                   "source: read it there; don't search the disk for the package.")
#: How a package's source in `REFERENCE_FILE` starts each file (`_reference`,
#: `examples.source`).
_SOURCE_FILE_MARK = "# --- "


def prepare_research(ctx: Any) -> dict[str, Any]:
    """Pre-read source files so the research agent gets them in the prompt.

    Eliminates tool-call file reads that cause O(N²) token growth: the agent
    answers from the prompt content instead of reading files one by one.
    Create mode stages survey.md, api.md, reference.md; design mode stages
    graph-context.md.  Files that do not exist are silently skipped.
    """
    parts: list[str] = []
    for name in _RESEARCH_SOURCE_FILES:
        if ctx.exists(name):
            text = ctx.read_text(name)
            if name == REFERENCE_FILE and _SOURCE_FILE_MARK in text:
                text = f"{REFERENCE_WHOLE}\n\n{text}"
            parts.append(f"## {name}\n\n{text}")
    return {"source_context": "\n\n---\n\n".join(parts) if parts else ""}


def record_findings(ctx: Any) -> dict[str, Any]:
    """Put every direction's answer on disk, so the evidence exists before it is used.

    The research director writes `research/<slug>.md` itself; this fills
    in a direction that has no note from the finding the plan carries. It is what makes
    the plan's `finding` field load-bearing rather than decorative, and it is why a
    walker run — where the agent's answer *is* the plan, and no subagent exists — leaves
    the same artifacts a DSH run does.

    Also reads every research file and concatenates them into
    ``research_content`` so downstream prompts carry the full text
    and agents do not need file-read tool calls.
    """
    recorded: list[str] = []
    entries = _plan(ctx.read_text("research-plan.json"))
    for entry in entries:
        slug = entry["slug"]
        if not slug or not RESEARCH_SLUG.fullmatch(slug):
            continue
        path = f"research/{slug}.md"
        if ctx.exists(path) and ctx.read_text(path).strip():
            continue
        fnd_id = f"FND-{slug}-1"
        ctx.write_text(path, f"### {fnd_id} \u2014 {entry['finding']}\n\n# {entry['focus']}\n\n{entry['finding']}\n")
        recorded.append(path)
    content_parts: list[str] = []
    for entry in entries:
        slug = entry.get("slug") or ""
        if not slug or not RESEARCH_SLUG.fullmatch(slug):
            continue
        focus = entry.get("focus") or slug
        path = f"research/{slug}.md"
        if ctx.exists(path):
            content_parts.append(f"### {focus} (`{path}`)\n\n{ctx.read_text(path)}")
    return {
        "findings_recorded": recorded,
        "research_content": "\n\n---\n\n".join(content_parts),
    }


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


def write_reference(ctx: Any, revision: str, extends: str, brief: str = "") -> str:
    """Write the reference package's source to `REFERENCE_FILE` and return what the
    prompts show of it (the ``reference`` fact): what it is, and where its source is.
    A new package that names no reference gets the worked example of its brief's kind
    (`examples.write_reference`).

    The source of a mid-size package is tens of thousands of characters, and four prompts
    showed it whole, the builder's too, whose workspace already holds an edit's package.
    The file is always written, so the nodes that declare it as a read find it.
    """
    if not revision and not extends:
        from refactory_dsh import examples

        return examples.write_reference(ctx, brief)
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
        pkg_name = registry.split(identifier)[0]
        project = project_for_nodes()
        if not (registry.where(pkg_name, project)):
            raise ValueError(
                f"{pkg_name} is not installed (its create run did not finish); "
                "run create again or pass an installed mode"
            ) from exc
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
 "claim": "<the input carrying a claim the tool acts on (a bug report, defect, feature request), or null; then a node records it (`outcomes.record_claim`) and a branch ends `not_reproducible`>",
 "needs": {"libraries": "<and why, or 'none'>", "programs": "<external programs, or 'none'>", "services": "<and keys, or 'none'>"},
 "samples": {"<input knob>": "<the sample the brief gives for it, copied exactly: a path or a short text>"},
 "output": {"kind": "changes_code|writes_test|writes_check|writes_report",
            "success": "<when the mode's output counts as correct, in the brief's terms>"},
 "findings": {"FND-<slug>-<n>": "<node or knob that handles it, or [set-aside: reason]>"}}

Rules:
- At least two approaches in `considered`. One approach is not a choice.
- `output` says what the mode produces and when that output has succeeded, as the brief
  means it: a mode that writes a test to reproduce a bug succeeds when its test fails on
  the code as it is, for that bug; one that fixes the bug succeeds when the fix works.
  The run's verifier judges the output against this condition.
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
{% if data_node == 'yes' %}- A `data` node requires `subgraph_entry` and `subgraph_exit`, naming the first
  and last nodes of the per-item subgraph. Bind the requested `task_ref`, or use a
  runtime `source_path` and `source_format`; do not bake instances into the graph.
  It writes `current_item.json` before each pass; declare that write when consumed.
  {% if revision_of == '' %}A Task-bound data node MUST declare `produces=("item_scores",)` so the spine
  writes per-item scores to facts.json; without it, the run finishes but records
  no results.{% endif %}
  The subgraph is entered through these fields, NOT through an ordinary edge.
  The data node has at most one outgoing edge, to the continuation AFTER all items;
  the per-item exit does not need an edge back to the data node or to that
  continuation. For example, `items` with subgraph_entry=`solve` and
  subgraph_exit=`publish` has per-item edges solve -> execute -> explain -> publish
  and one outer edge items -> finish. Do not add items -> solve or publish -> finish.
  {% if revision_of == '' %}When the requested harness is Task-bound, its start node is the data node
  and it needs `parallelism_knob: "data_parallelism"` with a frozen int knob
  (default 8, lo 1, hi 64). Default 1 when items share a mutable target.
  A Task declares `metrics` and an `objective` naming the primary one, and its
  `verify` returns `metrics` (and `components`) with exactly the declared names. For a
  Task-bound harness `score()` is the mean of the primary, each item's `score`:
  `scores = [e["score"] for e in run.facts.get("item_scores", [])]` then
  `sum(scores) / len(scores) if scores else 0.0`. The outer loop refuses any other
  `score()` for it.{% endif %}
{% endif %}- A `fork` declares `targets` naming its branch entries. A `join` declares `sources`
  naming the branch exits it waits for. These fields connect the parallel branches;
  do not replace them with extra ordinary edges from the fork or to the join.
- Omit kind-specific fields that do not apply to that node. All node ids named by
  edges, subgraph boundaries, targets and sources must exist in `nodes`.
- Every read must be written by some node, and every declared knob consumed.
- Every fact an agent's prompt fills in must be in an earlier node's `produces`.
- `closest_existing` must name a mode from the survey, or be 'none' if none is close.
- `inputs` names every knob that receives *data to process* (a file, a folder, text),
  as opposed to a *setting* (a threshold, a model name, a timeout). Each must be a
  declared knob with `required: true`. A mode that generates output without input data
  has an empty `inputs` list. A folder or repository the mode reads or changes is an
  input too, not only the item it processes (a repo *and* a bug report: two inputs).
- A tool with a `claim` checks it on the original before any change or agent call, keeps
  both checks, and stops with "not reproducible" when it does not hold (`outcomes`).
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
#: default 0 since C42, the wiring check at least once): the person reads the design at
#: the gate, so a plan still wrong after that goes to them with its problems shown.
STRATEGY_SENDBACKS_CAP = 2

#: How many times the strategy's wiring problems (`_review_parts`) send it back even when
#: ``design_attempts`` is 0: the graph validator is a code check, not a model's opinion.
WIRING_SENDBACKS = 1


def review_design(ctx: Any) -> str:
    """Gate: check the intended graph before any code is written.

    Catching a bad design here is far cheaper than catching bad code at `emit`, and
    it needs no new machinery: it is the same validator the loop uses, applied to
    the design's declared nodes and knobs rather than to a built graph. Calls are not
    resolved, because the package that will define them does not exist yet.

    Only those structural problems (`_review`) send the strategy back, at most
    ``design_attempts`` times (default 0 since C42, at most `STRATEGY_SENDBACKS_CAP`; the
    wiring check, at least once, `WIRING_SENDBACKS`); sends-back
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
    # The owner (C42): reviews before the person's gate advise. Form problems send the
    # plan back only when ``design_attempts`` is raised (default 0); the wiring check
    # (`_review_parts`) is mechanical and stays binding: at least one send-back. Never
    # more than `STRATEGY_SENDBACKS_CAP`.
    allowed = min(int(ctx.knob("design_attempts", 0)), STRATEGY_SENDBACKS_CAP)
    binding = min(max(allowed, WIRING_SENDBACKS), STRATEGY_SENDBACKS_CAP)
    # C46: the strategy a repair answered is held to the strategy it was given: only its
    # wiring may change (`repair_changes`), or it is set aside and the send-back follows.
    repaired = bool(ctx.facts.get("strategy_repair_pending"))
    ctx.set_fact("strategy_repair_pending", False)
    notes: list[str] = [note for note in str(ctx.facts.get("strategy_declared") or "")
                        .split("; ") if note] if repaired else []
    if repaired and ctx.exists(REPAIR_INPUT):
        given = ctx.read_text(REPAIR_INPUT)
        accepted, added = repair_changes(given, raw)
        if accepted:
            notes += [f"repaired: {added}"] if added else []
        else:
            raw = given
            ctx.write_text("strategy.json", raw)
            ctx.set_fact("strategy", raw)
            notes.append("a repair that changed more than the wiring was set aside")
    # A required knob declared with no default gets the contract's placeholder, in code,
    # before the validator reads the knobs (`fill_required_placeholders`).
    # Its note is kept with the others across a repair (``strategy_declared``).
    raw, filled = fill_required_placeholders(raw)
    if filled:
        notes += filled
        ctx.write_text("strategy.json", raw)
        ctx.set_fact("strategy", raw)
    # An input the plan gives a sample and a knob but left out of ``inputs`` is declared in
    # code (`declare_sampled_inputs`), with no model call, before the input check below.
    raw, declared = _declare_sampled_inputs(ctx, raw)
    if declared:
        notes += declared
        ctx.write_text("strategy.json", raw)
        ctx.set_fact("strategy", raw)
    form, wiring = _review_parts(raw)
    # C46: a fact an agent names that a node of the strategy provably produces (it calls a
    # platform op that declares it) is declared in code, with no model call.
    if any(problem.startswith("V15") for problem in wiring):
        raw, now = auto_declare(raw)
        notes += now
        if now:
            ctx.write_text("strategy.json", raw)
            ctx.set_fact("strategy", raw)
            form, wiring = _review_parts(raw)
    # The plan's inputs against the samples the brief names (`PLAN_INPUTS_RULE`): wiring,
    # so binding, and never a repair (a repair cannot add an input); a named path the plan
    # never references is advice only.
    unset, unsure = _plan_input_check(ctx, raw)
    wiring += unset
    # A claim that names no input sends the plan back (`plan_claim_problems`), never a
    # silent drop at `_adopt_claim`.
    wiring += plan_claim_problems(raw, ctx.read_json("brief.json", {}) or {})
    problems = wiring + form
    try:
        coverage = findings_coverage.gate_problems(ctx, document='strategy.json')
    except Exception as exc:  # a strategy whose nodes or knobs are not lists (`_review`)
        coverage = [f"the findings could not be checked against the strategy: "
                    f"{type(exc).__name__}: {exc}"]
    advisories = [f"- {_finding_source(problem)}: {_finding_advisory(problem)}"
                  for problem in coverage]
    advisories += [f"- inputs: {line}" for line in unsure]
    if notes:
        advisories.insert(0, "- wiring: " + "; ".join(notes))
    sent = int(ctx.facts.get("design_attempts_used", 0) or 0)
    report = "\n".join(f"- {problem}" for problem in problems)
    # A rewrite also shows what is advisory, to fix while it is there, as design's does.
    advisory_block = _advisory_block([line[2:] for line in advisories])
    ctx.write_text("strategy-review.txt", (report or "ok") + advisory_block + "\n")
    sends = (wiring and sent < binding) or (form and sent < allowed)
    # C46: a send-back for wiring alone (the graph validator's V-rules a repair can fix,
    # `_repairable`) is first a small repair (`repair_strategy`), not a whole synthesis: the
    # problems name the node to fix. Any other problem goes straight to the send-back.
    # One repair per strategy the synthesis writes; review checks the repaired one again,
    # and a repair that does not fix it falls back to the send-back below.
    if sends and not repaired and _repairable(wiring) and not (form and sent < allowed):
        ctx.set_fact("strategy_repair_pending", True)
        ctx.set_fact("strategy_repairs_used", int(ctx.facts.get("strategy_repairs_used", 0) or 0) + 1)
        ctx.set_fact("strategy_repair", _repair_brief(wiring, raw))
        ctx.set_fact("strategy_declared", "; ".join(notes))
        ctx.write_text(REPAIR_INPUT, raw)
        return Verdict("repair", "\n".join(f"- {problem}" for problem in wiring))
    ctx.set_fact("strategy_declared", "" if sends else "; ".join(notes))
    if sends:
        ctx.set_fact("design_attempts_used", sent + 1)
        ctx.set_fact("design_review", report + advisory_block)
        ctx.set_fact("strategy_review_status", "")
        ctx.set_fact("strategy_review_advisory", "")
        return Verdict("reloop", report)
    # Passed, or out of sends-back: the person decides at the gate after the design, its
    # card (`design_ops.design_review_status`) showing what is unresolved and advisory.
    ctx.set_fact("design_review", report or "(the intended design is coherent)")
    ctx.set_fact("strategy_review_status", strategy_review_status(problems) + success_check_line(ctx.workdir))
    ctx.set_fact("strategy_review_advisory", "\n".join(_collapsed(advisories)))
    _adopt_strategy_inputs(ctx, raw)
    _reference_for_strategy(ctx, raw)
    return "proceed"


def _declare_sampled_inputs(ctx: Any, raw: str) -> tuple[str, list[str]]:
    """`declare_sampled_inputs` for the run's brief; the plan as it was when it cannot run
    (the input check after it then names what is missing)."""
    try:
        return declare_sampled_inputs(raw, ctx.read_json("brief.json", {}) or {})
    except Exception:
        return raw, []


def _plan_input_check(ctx: Any, raw: str) -> tuple[list[str], list[str]]:
    """`plan_input_problems` for the run's brief and the person's ``--sample`` values; a
    check that cannot run is named as a problem, never a crash (C34)."""
    try:
        return plan_input_problems(raw, ctx.read_json("brief.json", {}) or {},
                                   given=_sample_knobs(ctx.knob("sample_knobs", "")))
    except Exception as exc:
        return [f"The plan's inputs could not be checked against the brief's samples "
                f"({type(exc).__name__}: {exc})."], []


def _reference_for_strategy(ctx: Any, raw: str) -> None:
    """A new package's worked example, picked again once a plan exists: by the output kind
    the plan declares (C57's ``output.kind``, or brief.json's ``output_kind``), else by the
    plan's approach (its ``chosen`` and ``why``) beside the brief's words."""
    from refactory_dsh import examples

    brief = ctx.read_json("brief.json", {}) or {}
    if brief.get("extends") or brief.get("mode"):
        return
    try:
        strategy = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
    except ValueError:
        strategy = {}
    strategy = strategy if isinstance(strategy, dict) else {}
    kind = examples.declared_kind(strategy) or examples.declared_kind(brief)
    approach = " ".join(str(strategy.get(key) or "") for key in ("chosen", "why"))
    ctx.set_fact("reference", examples.write_reference(ctx, str(brief.get("brief") or ""), approach,
                                                       kind=kind))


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
    times, whatever ``design_review_attempts`` says (its knob bound says so too).
    Validates the access declaration in design-contract.json."""
    from refactory_dsh.design_ops import gate_design_review

    routed = gate_design_review(ctx, max_rewrites=STRATEGY_SENDBACKS_CAP)
    # Access declaration: validate from design-contract.json.
    draft_raw, _ = package_contract.read(ctx.workdir)
    access_probs = package_contract.access_problems(draft_raw)
    if access_probs:
        existing = str(ctx.facts.get("design_review_findings") or "")
        combined = existing.rstrip() + "\n" + "\n".join(f"- {p}" for p in access_probs)
        ctx.set_fact("design_review_findings", combined.strip())
    return routed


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


#: How many finding ids an advisory line names before it points at the file (C42).
SHOWN_FINDINGS = 3


def _collapsed(advisories: list[str]) -> list[str]:
    """The strategy's advisories for the card, short (C42): the unmapped findings of one
    source in one line, naming the first few ids and pointing at strategy-review.txt,
    which lists each; any other line as it is."""
    unmapped: dict[str, list[str]] = {}
    lines: list[str] = []
    marker = ": finding not mapped to a node or knob, nor [set-aside: reason]: "
    for line in advisories:
        label, sep, rest = line[2:].partition(marker)
        if not sep:
            lines.append(line)
            continue
        if label not in unmapped:
            unmapped[label] = []
            lines.append(label)  # placeholder, replaced below in order
        unmapped[label].append(rest.split(" ", 1)[0])
    out: list[str] = []
    for line in lines:
        if line in unmapped:
            ids = unmapped[line]
            named = ", ".join(ids[:SHOWN_FINDINGS]) + (
                f" and {len(ids) - SHOWN_FINDINGS} more" if len(ids) > SHOWN_FINDINGS else "")
            out.append(f"- {line}: {len(ids)} finding{'s' if len(ids) != 1 else ''} not mapped "
                       f"to a node or knob, nor set aside ({named}; strategy-review.txt lists each)")
        else:
            out.append(line)
    return out


@functools.lru_cache(maxsize=1)
def platform_producers() -> dict[str, frozenset[str]]:
    """Each platform op (``refactory_dsh.…`` call or evaluator) and the facts it declares,
    read from the installed modes' own graphs, so the list follows the ops' declarations."""
    found: dict[str, set[str]] = {}
    for name in registry.discover_names(project_for_nodes()):
        try:
            package = registry.load(name, project_for_nodes())
        except PackageError:
            continue
        for mode_class in package.modes:
            try:
                graph = mode_class().graph()
            except Exception:  # a mode that cannot build declares nothing here
                continue
            for node in graph.nodes.values():
                ref = node.call or node.evaluator
                if ref and ref.startswith("refactory_dsh."):
                    found.setdefault(ref, set()).update(node.produces)
    return {ref: frozenset(facts) for ref, facts in found.items()}


def _strategy_graph(raw: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]], Any,
                                       list[tuple[str, str]]] | None:
    """A strategy's payload, its nodes by id, its graph, and each (agent, fact) where an
    agent's prompt names a fact no earlier node declares on every path (V15); None for a
    shape `_review` names instead."""
    from refactory_dsh.nn import Graph
    from refactory_dsh.nn.validate import available_inputs, template_facts

    try:
        payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
        nodes = {str(n["id"]): n for n in payload["nodes"] if isinstance(n, dict) and "id" in n}
        graph = Graph.from_state({"start": str(payload.get("start") or ""), "nodes": nodes,
                                  "edges": list(payload.get("edges") or ())})
        knob_values = {str(k["name"]): k.get("default") for k in payload.get("knobs") or ()
                       if isinstance(k, dict) and "name" in k}
        available = available_inputs(graph)
    except Exception:
        return None
    missing = []
    for node_id in sorted(graph.reachable()):
        node = graph.nodes.get(node_id)
        if node is None or node.kind != "agent":
            continue
        have = available.get(node_id, set())
        missing += [(node_id, fact) for fact in sorted(template_facts(node, knob_values))
                    if ("fact", fact) not in have]
    return payload, nodes, graph, missing


def auto_declare(raw: str) -> tuple[str, list[str]]:
    """Declare in code a fact a strategy's agent names that a node of it really produces
    (C46): the node calls a platform op whose own declaration produces it
    (`platform_producers`, read from the platform's graphs), as repo_change's materialise
    produces ``change``. A fact no node of the strategy provably produces is a real gap,
    left to the repair, so the builder produces it. Returns the strategy (as JSON) and one
    note per declaration; the validator checks the result again."""
    found = _strategy_graph(raw)
    if found is None:
        return raw, []
    payload, nodes, _graph, missing = found
    producers = platform_producers()
    refs = {node_id: str(node.get("call") or node.get("evaluator") or "")
            for node_id, node in nodes.items()}
    notes: list[str] = []
    for agent, fact in missing:
        makers = [other for other, ref in refs.items()
                  if other != agent and fact in producers.get(ref, ())]
        if not makers:
            continue
        produces = nodes[makers[0]].setdefault("produces", [])
        if fact not in produces:
            produces.append(fact)
            notes.append(f"{{{{{fact}}}}} declared on `{makers[0]}`, which calls "
                         f"{refs[makers[0]]}, whose declaration produces it")
    if not notes:
        return raw, []
    return json.dumps(payload, indent=2) + "\n", notes


#: A problem from the graph validator (`nn.validate`): "V15 [node]: …".
_V_RULE = re.compile(r"V\d+\b")


#: A required knob's placeholder default, by kind: what the person replaces at run start
#: (`nn.knob.check_required_knobs`, which refuses it blank; `package_contract` tells the
#: builder ``nn.Knob("", "str", required=True, ...)``). A kind with no entry has none.
REQUIRED_PLACEHOLDERS: dict[str, Any] = {"str": ""}


def fill_required_placeholders(raw: str) -> tuple[str, list[str]]:
    """Give each REQUIRED knob a strategy declares with a null default its kind's contract
    placeholder (`REQUIRED_PLACEHOLDERS`), in code: a required knob has no default of its
    own, and `nn.Knob` refuses null, so the validator would never see it declared (V7). A
    knob that is not required, or whose kind has no placeholder, is left as written, for
    the review to report. Returns the strategy (as JSON) and one note per knob filled."""
    try:
        payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except ValueError:
        return raw, []
    knobs = payload.get("knobs") if isinstance(payload, dict) else None
    notes: list[str] = []
    for knob in knobs if isinstance(knobs, list) else ():
        if not (isinstance(knob, dict) and knob.get("required") is True
                and knob.get("default") is None):  # null, or left out (the review reads None)
            continue
        kind = str(knob.get("kind", "float"))
        if kind not in REQUIRED_PLACEHOLDERS:
            continue
        knob["default"] = REQUIRED_PLACEHOLDERS[kind]
        notes.append(f"required knob `{knob.get('name')}` had no default; given the contract's "
                     f"placeholder {json.dumps(knob['default'])}")
    if not notes:
        return raw, []
    return json.dumps(payload, indent=2) + "\n", notes


#: The validator's rules a repair can fix by changing only `WIRING_FIELDS`: a read no
#: path writes (V6: drop or rename the read) and an input no earlier node produces (V15:
#: add the fact to an earlier node's ``produces``, or drop the read). Any other rule names
#: a field the repair may not change (V7: a node's ``knobs`` or the strategy's knob list,
#: often a knob whose spec is invalid, so the validator never saw it declared; V3, V5: the
#: edges), so a repair for it cannot succeed and the full send-back goes first.
_REPAIRABLE_RULES = frozenset({"V6", "V15"})
#: V15's two forms that need a field outside `WIRING_FIELDS`: a no-tools agent's
#: ``writes`` and an op's or gate's ``required_reads`` (`nn.validate`'s own words).
_UNREPAIRABLE_V15 = ("declares tool_policy", "as required_reads")


def _repairable(wiring: list[str]) -> bool:
    """Whether a small repair may fix the wiring: every problem is a validator rule a
    change to the nodes' `WIRING_FIELDS` can fix (`_REPAIRABLE_RULES`), none of them a
    graph that does not build, a review that crashed, or a rule only another field fixes."""
    def fixable(problem: str) -> bool:
        rule = _V_RULE.match(problem)
        if rule is None or rule.group() not in _REPAIRABLE_RULES:
            return False
        return not (rule.group() == "V15" and any(form in problem for form in _UNREPAIRABLE_V15))

    return bool(wiring) and all(fixable(problem) for problem in wiring)


def _producer_hints(raw: str) -> list[str]:
    """Create's own hint for each V15 gap (the shared validator's message is left alone):
    the nodes that produce the fact but not before the agent on every path, or else the
    start node, which must then produce it."""
    found = _strategy_graph(raw)
    if found is None:
        return []
    _payload, nodes, graph, missing = found
    hints = []
    for agent, fact in missing:
        makers = sorted(other for other, node in nodes.items()
                        if other != agent and fact in (node.get("produces") or ()))
        if makers:
            hints.append(f"{{{{{fact}}}}} for `{agent}`: {', '.join(f'`{m}`' for m in makers)} "
                         f"produce{'s' if len(makers) == 1 else ''} it, but not before "
                         f"`{agent}` on every path")
        elif graph.start in nodes and graph.start != agent:
            hints.append(f"{{{{{fact}}}}} for `{agent}`: nothing produces it; the start node "
                         f"`{graph.start}` should produce it (and declare it in `produces`)")
    return hints


#: Where review keeps the strategy it sent to the repair, to compare the answer with.
REPAIR_INPUT = "strategy-repair-input.json"
#: The node fields a repair may change: the wiring.
WIRING_FIELDS = ("produces", "reads")


def repair_changes(before: str, after: str) -> tuple[bool, str]:
    """Whether a repair changed only the wiring (`WIRING_FIELDS` of nodes that were there),
    compared field by field in code, and what it added; ``(False, "")`` for anything else
    (another field, a node, an edge, a knob, the approach)."""
    try:
        old = json.loads(before[before.index("{"): before.rindex("}") + 1])
        new = json.loads(after[after.index("{"): after.rindex("}") + 1])
        old_nodes, new_nodes = old.get("nodes"), new.get("nodes")
        if not (isinstance(old_nodes, list) and isinstance(new_nodes, list)
                and len(old_nodes) == len(new_nodes)):
            return False, ""

        def strip(payload: dict[str, Any]) -> dict[str, Any]:
            return {**payload, "nodes": [
                {k: v for k, v in node.items() if k not in WIRING_FIELDS}
                if isinstance(node, dict) else node for node in payload["nodes"]]}

        if strip(old) != strip(new):
            return False, ""
        added = []
        for was, now in zip(old_nodes, new_nodes):
            for field in WIRING_FIELDS:
                extra = [str(item) for item in now.get(field) or ()
                         if item not in (was.get(field) or ())]
                if extra:
                    added.append(f"{', '.join(extra)} added to `{now.get('id')}`'s {field}")
        return True, "; ".join(added)
    except (ValueError, TypeError, AttributeError, KeyError):
        return False, ""


def _repair_brief(wiring: list[str], raw: str) -> str:
    """What `repair_strategy` is given: the validator's problems, create's hint for each
    gap (`_producer_hints`), and the strategy to edit as little as fixes them. Only a
    change to the nodes' `WIRING_FIELDS` is accepted (`repair_changes`)."""
    hints = _producer_hints(raw)
    return ("The strategy below fails the graph validator's wiring checks:\n"
            + "\n".join(f"- {problem}" for problem in wiring)
            + ("\n\nWhere each fact should come from:\n" + "\n".join(f"- {h}" for h in hints)
               if hints else "")
            + "\n\nFix them by changing only the nodes' `produces` and `reads` lists; any "
            "other change is refused. Answer with the whole strategy JSON object and nothing "
            "else.\n\n## The strategy\n" + raw.strip() + "\n")


def strategy_review_status(problems: list[str]) -> str:
    """What create's strategy review left unresolved, as design's
    `design_ops.design_review_status` words a review: ``Strategy review: PASS``, or
    ``Strategy review: FAIL, N unresolved`` and a ``- `` line for each structural problem
    still there when the sends-back ran out. Design's card shows it under its own
    headline, at the gate after the design (C36-3)."""
    head = (f"Strategy review: FAIL, {len(problems)} unresolved" if problems
            else "Strategy review: PASS")
    shown = [f"- {problem}" for problem in problems[:SHOWN_PROBLEMS]]
    if len(problems) > SHOWN_PROBLEMS:
        # The card stays short (C42); strategy-review.txt lists every problem.
        shown.append(f"- … and {len(problems) - SHOWN_PROBLEMS} more in strategy-review.txt")
    return "\n".join([head, *shown])


#: How many unresolved strategy problems the card names before it points at the file.
SHOWN_PROBLEMS = 3


def success_check_line(workdir: Path | str) -> str:
    """The gate card's line for the run's success check, so the person sees what the
    built mode's verifier will judge and can correct it (C57): ``\nSuccess check (from
    the plan|design): <kind> -- <condition>``, or a line saying none is declared."""
    from refactory_dsh import success_check

    found = success_check.read(workdir)
    if not found.kind:
        return ("\nSuccess check: none declared; the built mode's verifier will judge its output "
                "against the brief alone")
    where = "the design" if found.source == "design" else "the plan"
    return f"\nSuccess check (from {where}): {found.kind} -- {found.condition}"


def adopt_success_check(workdir: Path | str) -> dict[str, Any] | None:
    """Record the run's success check (`success_check.read`) in ``brief.json`` as
    ``output_kind`` and ``success_condition``, and return it (C57).

    Delegates to `success_check.adopt`, which is the single reader for every consumer.
    """
    from refactory_dsh import success_check

    found = success_check.adopt(workdir)
    if found.kind:
        return {"kind": found.kind, "condition": found.condition}
    return None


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
        _adopt_claim(brief, payload, brief.get("requires_input") or [])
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
    _adopt_claim(brief, payload, strategy_inputs)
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


def _adopt_claim(brief: dict[str, Any], payload: dict[str, Any], inputs: list[str]) -> None:
    """Record the strategy's ``claim`` (the input carrying a bug report, a defect or a feature
    request the tool acts on) in ``brief.json`` as the input it names (`claim_input`); the
    package check then asks for the claim's evidence (`claim_check`, C56). A claim that names
    no input never gets here quietly: the strategy review sends the plan back for it
    (`plan_claim_problems`), and out of sends-back the card shows it."""
    name = claim_input(payload.get("claim"), inputs)
    if name:
        brief["claim"] = name
    else:
        brief.pop("claim", None)


#: Where a plan's ``claim`` ends its input's name when it goes on to describe it ("report —
#: the defect report…", "defect: …", "report the crash …"): whitespace, a colon or a dash.
_CLAIM_NAME_END = re.compile(r"[\s:\u2014\u2013]")


def _has_claim(claim: Any) -> bool:
    """Whether the plan states a claim at all: anything but null or an empty string."""
    return claim is not None and not (isinstance(claim, str) and not claim.strip())


def claim_input(claim: Any, inputs: Sequence[str]) -> str | None:
    """The input the plan's ``claim`` names: the claim itself when it is an input's name,
    else its leading name (the text before " — ", " - ", ":" or a space, quotes and
    backticks dropped) when that is one; None when it names none (rc5's D1 wrote
    "report — the defect report…", D2 "defect — …": both name their input)."""
    text = claim.strip() if isinstance(claim, str) else ""
    if not text:
        return None
    if text in inputs:
        return text
    lead = _CLAIM_NAME_END.split(text, maxsplit=1)[0].strip("`'\"*")
    return lead if lead and lead in inputs else None


def plan_claim_problems(raw: str, brief: dict[str, Any]) -> list[str]:
    """A plan whose ``claim`` names none of its inputs (`claim_input`), in plain words: a
    wiring problem that sends the plan back, never a claim silently dropped (rc5's D1 and D2
    lost their not-reproducible probe so). The inputs are ``--input``'s when the brief has
    them, else the plan's. Nothing for a plan with no claim, or one that is not a JSON
    object (the review already names that)."""
    brief = brief if isinstance(brief, dict) else {}
    payload = _plan_payload(raw)
    if payload is None or not _has_claim(payload.get("claim")):
        return []
    if brief.get("requires_input_source") == "--input":
        inputs = [str(name) for name in brief.get("requires_input") or []]
    else:
        inputs = _plan_inputs(payload)
    claim = payload.get("claim")
    if claim_input(claim, inputs):
        return []
    said = _excerpt(claim if isinstance(claim, str) else json.dumps(claim), 120)
    if not inputs:
        return [f"The plan's claim '{said}' names no input, and the plan declares none: "
                "declare the input that carries the claim in `inputs` and set `claim` to its "
                "name, or set `claim` to null."]
    return [f"The plan's claim '{said}' names no input; set `claim` to the name of one of: "
            f"{', '.join(inputs)}."]


def _adopt_strategy_samples(ctx: Any, brief: dict[str, Any], payload: dict[str, Any],
                            inputs: list[str], *, source: str = "--input") -> None:
    """Record the plan's ``samples`` for declared inputs in ``brief.json``, and the fact.

    A sample is kept only when the brief names it whole (`_named_in`), so a plan cannot
    invent or truncate one; the smoke then runs the mode on the person's sample (on protected
    copies) rather than on a default the builder hardcoded to it (c1_1129_2130).

    When a required input has no sample named in the brief text, the plan's proposed
    value is kept as a fallback so the smoke has a value for
    ``_check_empty_required_inputs`` instead of refusing before it starts.  For
    plan-sourced inputs the fallback applies only when a parent path of the proposed
    value IS named in the brief (the plan extended a known path with a subfolder the
    brief mentions separately, e.g. ``sample: inputs/`` → ``sample/inputs/``)."""
    samples = _kept_samples(str(brief.get("brief") or ""), payload.get("samples"), inputs,
                            set(brief.get("requires_input") or ()), source=source)
    if samples:
        brief["samples"] = samples
    else:
        brief.pop("samples", None)
    ctx.write_json("brief.json", brief)
    ctx.set_fact("requires_input", _requires_input_fact(
        tuple(inputs), source=source, samples=samples))


def _kept_samples(text: str, raw: Any, inputs: Sequence[str], required: set[str], *,
                  source: str) -> dict[str, str]:
    """The plan's ``samples`` (``raw``) that `_adopt_strategy_samples` keeps for ``inputs``:
    one the brief ``text`` names whole, else, for a ``required`` input, the plan's value
    (from ``--input``) or one under a parent path the brief names (from the plan). The one
    reading for adoption and for the plan's input check (`plan_input_problems`)."""
    samples: dict[str, str] = {}
    if not isinstance(raw, dict):
        return samples
    values = {name: str(value).strip() if isinstance(value, (str, int, float)) else ""
              for name, value in raw.items()}
    for name, value in values.items():
        if name in inputs and value and _named_in(value, text):
            samples[str(name)] = value
    for name, value in values.items():
        if name in inputs and name in required and value and name not in samples:
            if source == "--input":
                samples[str(name)] = value
            else:
                parent = str(Path(value).parent)
                while len(parent) > 1:
                    if _named_in(parent, text):
                        samples[str(name)] = value
                        break
                    parent = str(Path(parent).parent)
    return samples


def _named_in(value: str, text: str) -> bool:
    """Whether *text* names *value* whole: not as part of a longer path or word
    (``/data/repo`` is not named by ``/data/repo2``, nor ``B1`` by ``B12.txt``). A
    trailing ``/`` and sentence punctuation after it are allowed."""
    return _blank_named(value, text) != text


def _blank_named(value: str, text: str) -> str:
    """Return *text* with every whole-word match of *value* replaced by a space.

    Uses the same boundary rules as `_named_in` so there is one definition of
    "names whole".  A plain ``str.replace`` is wrong: it matches inside longer
    words (sample ``"old"`` turns ``"golden_output.csv"`` into
    ``"gen_output.csv"``)."""

    def char(at: int) -> str:
        return text[at] if 0 <= at < len(text) else " "

    def ends_here(at: int) -> bool:
        after, later = char(at), char(at + 1)
        return (after.isspace() or after in ",;:)]}\"'`>"
                or (after in ".?!" and (later.isspace() or later in ",;:)]}\"'`>")))

    result = list(text)
    start = text.find(value)
    while start != -1:
        end = start + len(value)
        before = char(start - 1)
        if (before.isspace() or before in "([{\"'`=<:") and (
                ends_here(end) or (char(end) == "/" and ends_here(end + 1))):
            result[start:end] = [" "] + [""] * (end - start - 1)
        start = text.find(value, start + 1)
    return "".join(result)


#: Create's own rule at the plan gate, beside the graph validator's (`nn.validate.RULES`,
#: which cannot see the brief): the plan declares an input for every sample the brief names
#: and it references, and every input it declares ends with a value (`plan_input_problems`).
#: A plan that misses either smokes its mode with the input empty (c2_rc4_1210_0550: builds
#: 2-4 failed on it), and no build can fix it, as the builder never changes ``brief.json``.
#: What code can settle it settles first (`declare_sampled_inputs`); the rest sends the plan
#: back whole: a repair changes only the nodes' wiring, never ``inputs`` (`_repairable`,
#: which these problems never match, as they carry no rule code).
PLAN_INPUTS_RULE = "V22"
#: A path the brief names: absolute (two parts at least, so ``/tmp`` alone is not one),
#: under ``~/``, or ``./`` or ``../`` relative to the project, never inside a longer word
#: or a URL. A bare relative path (``billing/old_api.py``) is left out: it is as often a
#: path inside the sample as a sample.
_BRIEF_PATH = re.compile(r"(?<![\w./~-])((?:/[\w.@+%-]+){2,}/?|(?:~|\.{1,2})(?:/[\w.@+%-]+)+/?)")
#: Where a named path is the system's, not a sample (a program the brief says to use).
_SYSTEM_PATHS = ("/usr/", "/bin/", "/sbin/", "/etc/", "/proc/", "/dev/", "/sys/", "/lib/",
                 "/lib64/")


def _resolved(path: str, project: Path) -> str:
    """``path`` as one comparable string: ``~`` expanded, a relative one under ``project``."""
    found = Path(path.rstrip("/") or "/").expanduser()
    return os.path.normpath(found if found.is_absolute() else project / found)


def brief_sample_paths(text: str, project: Path) -> list[str]:
    """The paths the brief names, as it writes them, in order: a path `_BRIEF_PATH` finds,
    named whole (`_named_in`), that exists, and is not the system's (`_SYSTEM_PATHS`). Not
    every one is a sample (an output folder, a guide, a mode to copy): `plan_input_problems`
    holds the plan to one only when the plan itself references it."""
    found: list[str] = []
    for match in _BRIEF_PATH.finditer(text):
        path = match.group(1).rstrip(".")
        where = _resolved(path, project)
        if (path in found or not _named_in(path, text) or (where + "/").startswith(_SYSTEM_PATHS)
                or not os.path.exists(where)):
            continue
        found.append(path)
    return found


def _plan_payload(raw: str) -> dict[str, Any] | None:
    try:
        payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _plan_inputs(payload: dict[str, Any]) -> list[str]:
    declared = payload.get("inputs") if isinstance(payload.get("inputs"), list) else []
    return list(dict.fromkeys(name.strip() for name in declared
                              if isinstance(name, str) and name.strip()))


def _plan_samples(payload: dict[str, Any]) -> dict[str, Any]:
    return payload.get("samples") if isinstance(payload.get("samples"), dict) else {}


def _plan_knobs(payload: dict[str, Any]) -> dict[str, Any]:
    """The plan's knobs by name, each to its default."""
    knobs = payload.get("knobs") if isinstance(payload.get("knobs"), list) else []
    return {str(knob["name"]): knob.get("default") for knob in knobs
            if isinstance(knob, dict) and knob.get("name")}


#: A knob named for what the mode writes (``out_dir``, ``output``, ``results_path``): never
#: an input, whatever its sample (`declare_sampled_inputs`), and its default takes no sample.
_OUTPUT_KNOB = re.compile(r"(?:^|_)(?:out|outs|output|outputs|result|results)(?:_|$)")
#: A knob named for a setting (``config``, ``settings_file``): what the mode is told, not
#: the data it runs on, so code never declares it an input nor holds the plan to it.
_SETTING_KNOB = re.compile(r"(?:^|_)(?:config|configs|cfg|conf|settings|options|prefs)(?:_|$)")


def _not_an_input(name: str) -> bool:
    return bool(_OUTPUT_KNOB.search(name.lower()) or _SETTING_KNOB.search(name.lower()))


def _written_by_plan(payload: dict[str, Any], where: str, project: Path) -> bool:
    """Whether a node of the plan writes to ``where`` (or into it)."""
    nodes = payload.get("nodes") if isinstance(payload.get("nodes"), list) else []
    for node in nodes:
        writes = node.get("writes") if isinstance(node, dict) else None
        for item in writes if isinstance(writes, list) else ():
            if isinstance(item, str) and "/" in item:
                written = _resolved(item, project)
                if written == where or written.startswith(where + "/"):
                    return True
    return False


def declare_sampled_inputs(raw: str, brief: dict[str, Any], *,
                           project: Path | None = None) -> tuple[str, list[str]]:
    """Add to the plan's ``inputs``, in code, a knob the plan forgot to declare as one, when
    the plan's own ``samples`` and ``knobs`` say it is: no model call is needed
    (c2_rc4_1210_0550 and d1_m7C_1201_0700 had the sample repo under ``target`` in both,
    not in ``inputs``). Only a knob that is certainly an input is added:

    - its sample is a path the brief names that exists (`brief_sample_paths`), so not a
      value (a threshold) nor a path only kept by its parent (lidar's optional
      ``labels.csv`` beside the ``inputs/`` folder an input takes);
    - no input already takes that path (the same path, one under it, or one above it);
    - the knob has no default of its own;
    - it is no output and no setting: its name is not an output's or a setting's
      (`_not_an_input`), and no node of the plan writes to the path.

    Nothing for ``--input`` (the person stated the inputs). Returns the plan (as JSON) and
    one note per input added."""
    brief = brief if isinstance(brief, dict) else {}
    payload = _plan_payload(raw)
    if payload is None or brief.get("requires_input_source") == "--input":
        return raw, []
    project = Path(project or project_for_nodes())
    inputs = _plan_inputs(payload)
    knobs = _plan_knobs(payload)
    text = str(brief.get("brief") or "")
    samples = _plan_samples(payload)
    named = {_resolved(path, project) for path in brief_sample_paths(text, project)}
    taken = [_resolved(value, project) for value in
             _kept_samples(text, samples, inputs, set(inputs), source="the plan").values()]
    notes: list[str] = []
    for name, value in samples.items():
        name, value = str(name).strip(), str(value).strip() if isinstance(value, str) else ""
        default = knobs.get(name)
        if (name in inputs or name not in knobs or not value or not _named_in(value, text)
                or (default is not None and str(default).strip()) or _not_an_input(name)):
            continue
        where = _resolved(value, project)
        if where not in named or _written_by_plan(payload, where, project):
            continue
        if any(other == where or other.startswith(where + "/") or where.startswith(other + "/")
               for other in taken):
            continue
        inputs.append(name)
        taken.append(where)
        notes.append(f"`{name}` added to the plan's inputs: the plan gives it the brief's "
                     f"sample {value} and declares a knob for it")
    if not notes:
        return raw, []
    payload["inputs"] = inputs
    return json.dumps(payload, indent=2) + "\n", notes


def _strings(value: Any) -> list[str]:
    """Every string inside a plan's JSON value, keys of objects included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for key, item in value.items() for s in [str(key), *_strings(item)]]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []


def _input_mentions(payload: dict[str, Any]) -> list[str]:
    """The values the plan gives its knobs, as paths it may mean as inputs: its samples and
    knob defaults, never a node's or a prompt's text, and never an output's or a setting's
    knob (`_not_an_input`)."""
    values = [*_plan_samples(payload).items(), *_plan_knobs(payload).items()]
    return [value for name, value in values if isinstance(value, str) and "/" in value
            and not _not_an_input(str(name))]


def plan_input_problems(raw: str, brief: dict[str, Any], *, given: dict[str, str] | None = None,
                        project: Path | None = None) -> tuple[list[str], list[str]]:
    """The plan's inputs against the brief's samples (`PLAN_INPUTS_RULE`), in plain words:
    ``(problems, advisories)``. Problems send the plan back:

    - an input the plan declares (each becomes required: `_adopt_strategy_inputs`) left with
      no sample after `_kept_samples` and the person's ``--sample`` values (``given``), and
      no default of its own, while the brief names sample paths (`brief_sample_paths`): the
      smoke would run it empty, whether or not the plan offered a sample the brief does not
      name. When the brief names no path, the built mode may bring its own fixture, so it
      is only advice; an edit re-declares its original's inputs, so it is not checked;
    - a path the brief names that the plan gives one of its knobs in its samples (never an
      output knob's, nor a node's text, nor a path the plan writes), but that neither an
      input's sample nor a knob's own default takes (the same path, one under it, or one
      above it).

    Any other named path may be no sample at all (an output folder, a guide, a mode to
    model it on), so it is only advice for the card. Nothing for a brief whose inputs came
    from ``--input``, or a plan that is not a JSON object (the review already names that)."""
    brief = brief if isinstance(brief, dict) else {}
    payload = _plan_payload(raw)
    if payload is None or brief.get("requires_input_source") == "--input":
        return [], []
    project = Path(project or project_for_nodes())
    text = str(brief.get("brief") or "")
    inputs = _plan_inputs(payload)
    proposed = _plan_samples(payload)
    have = {**_kept_samples(text, proposed, inputs, set(inputs), source="the plan"),
            **{name: value for name, value in (given or {}).items() if name in inputs}}
    defaults = _plan_knobs(payload)
    named = brief_sample_paths(text, project)
    problems: list[str] = []
    advisories: list[str] = []
    for name in inputs if not brief.get("mode") else ():
        default = defaults.get(name)
        if name in have or (default is not None and str(default).strip()):
            continue
        offered = str(proposed.get(name) or "").strip()
        unused = (f" (its sample {offered!r} is not written that way in the brief, so it "
                  "was not used)") if offered else ""
        if named:
            problems.append(
                f"The plan declares the input `{name}` but gives it no sample from the brief "
                f"and no default{unused}, so the mode's test runs would start with `{name}` "
                f"empty. Give `{name}` the value the brief names for it, copied exactly as the "
                "brief writes it, give it a default, or stop declaring it as an input.")
        else:
            advisories.append(
                f"The plan declares the input `{name}` with no sample from the brief and no "
                f"default{unused}; the mode's test runs need the built mode to bring its own "
                f"value for `{name}`.")
    # A knob whose own default is the path runs on it too (an edit's knobs often do).
    taken = [_resolved(value, project) for value in [
        *have.values(), *(str(value) for name, value in defaults.items()
                          if isinstance(value, str) and "/" in value
                          and not _OUTPUT_KNOB.search(name.lower()))]]
    mentioned = _input_mentions(payload)
    for path in named:
        where = _resolved(path, project)
        if any(value == where or value.startswith(where + "/") or where.startswith(value + "/")
               for value in taken):
            continue
        if not _written_by_plan(payload, where, project) and any(
                _named_in(path, item) or _resolved(item, project) == where for item in mentioned):
            problems.append(
                f"The brief names {path} and the plan gives it to one of its settings, but "
                "none of the plan's inputs takes it, so the mode's test runs would not use it. "
                f"Declare an input for it, with {path} as that input's sample.")
        else:
            advisories.append(
                f"The brief names {path}, which none of the plan's inputs takes. If the tool "
                "should run on it, declare an input for it with that path as its sample.")
    return problems, advisories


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
    form, wiring = _review_parts(raw)
    return form + wiring


def _review_parts(raw: str) -> tuple[list[str], list[str]]:
    """`_review`'s problems in two kinds (C42): the strategy's *form* (two approaches
    considered, the chosen/why/score fields, closest_existing, valid knobs, a field's
    type), advice unless ``design_attempts`` is raised; and its *wiring* (no JSON object,
    a graph that does not build, the graph validator's V-rules), the mechanical check that
    stays binding."""
    try:
        return _structural_problems(raw)
    except Exception as exc:  # a shape no check above foresaw: still the strategy's problem
        return [], [f"the strategy could not be reviewed: {type(exc).__name__}: {exc}"]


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


def _structural_problems(raw: str) -> tuple[list[str], list[str]]:
    from refactory_dsh.nn import Graph, Knob, validate

    raw = str(raw or "")
    try:
        payload = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError) as exc:
        return [], [f"the strategy answer is not a JSON object: {exc}"]
    if not isinstance(payload, dict):
        return [], ["the strategy answer is not a JSON object"]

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
    claimed = claim_input(payload.get("claim"), _plan_inputs(payload))
    if claimed:
        said = json.dumps(nodes).lower()
        if "not_reproducible" not in said and "not reproducible" not in said:
            problems.append(
                f"the strategy acts on the claim in `{claimed}` but no node has the "
                "honest branch: name the node that calls `outcomes.record_claim(..., BEFORE, "
                "...)` and the branch that returns `outcomes.not_reproducible` when it does "
                "not hold (the package check runs that branch)")
    try:
        graph = Graph.from_state({
            "start": str(payload.get("start") or ""),
            "nodes": {str(n["id"]): n for n in nodes if "id" in n},
            "edges": edges,
        })
    except Exception as exc:
        return problems, [f"the declared graph does not build: {exc}"]

    try:
        issues = validate(graph, {name: knob.default for name, knob in knobs.items()},
                          declared_knobs=knobs, resolve_calls=False)
    except Exception as exc:
        return problems, [f"the declared graph cannot be checked: {exc}"]
    return problems, [str(issue) for issue in issues]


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
        # The design's success check as corrected, which the package's verifier must declare.
        "requires_success": adopt_success_check(ctx.workdir),
    }


#: How the ``requires_input`` fact begins when it names inputs, and where its list ends.
_INPUTS_LEAD = "The brief says this mode takes these as input"
_INPUTS_END = ". It must receive each one"


def _requires_input_names(fact: Any) -> tuple[str, ...]:
    """The input names a ``requires_input`` fact lists (`_requires_input_fact`), whoever
    listed them; none for the fact that names none, or for anything else. Only a list of
    names a knob could have (identifiers): a list with anything else in it, such as a
    name with a quote or a backtick that would read as two, gives none."""
    text = str(fact or "")
    if not text.startswith(_INPUTS_LEAD) or _INPUTS_END not in text:
        return ()
    listed = re.fullmatch(r"(?: \(from [^()`]*\))?: (`[A-Za-z_]\w*`(?:, `[A-Za-z_]\w*`)*)",
                          text[len(_INPUTS_LEAD):text.index(_INPUTS_END)], flags=re.ASCII)
    return tuple(name.strip("`") for name in listed.group(1).split(", ")) if listed else ()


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
        f"{_INPUTS_LEAD}{source_note}: "
        # A backtick inside a name is written as a quote, so one name never reads as two
        # (`_requires_input_names`).
        + ", ".join("`" + str(name).replace("`", "'") + "`" for name in inputs)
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


def missing_parallelism_knob_advice(root: Path) -> list[str]:
    """Advisory for every Task-bound data node that declares no parallelism knob.

    A Task-bound data node with no ``parallelism_knob`` (and no ``parallelism`` field
    binding) runs one item at a time, which is correct when items share a mutable
    target but costs minutes per candidate in an optimize run otherwise. The check
    reads the source because the driver must not import model-written code, and it
    judges only a ``Node(...)`` call whose kind is the literal ``"data"``.
    """
    import ast

    advice: list[str] = []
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
            fields = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            task_ref = fields.get("task_ref")
            if task_ref is None or _empty_literal(task_ref):
                continue
            if "parallelism_knob" in fields and not _empty_literal(fields["parallelism_knob"]):
                continue
            knobs_node = fields.get("knobs")
            has_binding = False
            if isinstance(knobs_node, (ast.Tuple, ast.List)):
                for elt in knobs_node.elts:
                    if isinstance(elt, ast.Constant) and str(elt.value).endswith("_parallelism"):
                        has_binding = True
            if has_binding:
                continue
            line = int(getattr(node, "lineno", 0))
            advice.append(
                f"{path.name}:{line} declares a Task-bound `data` node with no "
                "`parallelism_knob`; it runs one item at a time — declare a "
                "`data_parallelism` knob (default 8, lo=1, hi=64, frozen=True) and "
                "set `parallelism_knob=\"data_parallelism\"` on the node, or default "
                "1 with a reason when items share a mutable target"
            )
    return advice


def nonstandard_task_score_advice(root: Path) -> list[str]:
    """Advisory when a Task-bound mode's score() doesn't read item_scores.

    The score() of a Task-bound harness is the mean of ``run.facts["item_scores"]``
    scores: each item's score is its Task's primary metric, and the outer loop refuses a
    score() that returns anything else (`Loop._refuse_other_score`).  One that doesn't
    read ``item_scores`` is likely that bug (e.g. ``float(item_scores)`` on the list
    instead of extracting per-entry scores).  Advisory here: reading the source cannot
    tell what the method returns.
    """
    import ast

    advice: list[str] = []
    for path in sorted(Path(root).rglob("*.py")):
        try:
            source = path.read_text()
            tree = ast.parse(source, filename=str(path))
        except (SyntaxError, OSError):
            continue
        has_task_data_node = False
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
            fields = {kw.arg: kw.value for kw in node.keywords if kw.arg}
            task_ref = fields.get("task_ref")
            if task_ref is not None and not _empty_literal(task_ref):
                has_task_data_node = True
                break
        if not has_task_data_node:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name != "score":
                continue
            body_source = ast.get_source_segment(source, node) or ""
            if "item_scores" not in body_source:
                line = int(getattr(node, "lineno", 0))
                advice.append(
                    f"{path.name}:{line} defines score() for a Task-bound mode but "
                    "does not read `item_scores`; its score is the mean of its Task's "
                    "primary metric, `sum(e[\"score\"] for e in "
                    "run.facts.get(\"item_scores\", [])) / len(scores) if scores else "
                    "0.0`, and the outer loop refuses any other"
                )
    return advice


class MissingSections(str):
    """`readme_problems`' line for a README that lacks section headings: advice for a new
    package (`check_package`), told from "no README" by its type, not by its words."""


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
        return [MissingSections(
            f"the README is missing sections on: {', '.join(missing)}; every package's "
            "README must cover what it does, how to run it, its outputs and its limits"
        )]
    return []


#: How a README documents running a package's mode: the only form the CLI has.
RUN_COMMAND_FORM = "refactory run {name}/<mode> --knob <name>=<value>"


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
    ``refactory run <package>/<mode>`` (or ``optimize``) is held to this package, a mode
    it has and knobs that mode declares. ``required`` (a new package): a README that shows
    no ``refactory run {name}/<mode>`` command is refused too. ``modes`` maps each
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
                # `refactory run`, `refactory run --mode create`.
                continue
            problems.append(f"the README's command `{command}` is not a refactory command"
                            f"{f' ({said[-1]})' if said else ''}; document running the mode "
                            f"as `{form}`")
            continue
        verb = getattr(args, "verb", "")
        if verb == "run":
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
        if verb != "run":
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


def undeclared_metrics_problems(undeclared: Mapping[str, str] | None, *,
                                required: bool) -> list[str]:
    """What is wrong with what a package's scored modes declare to measure, for the
    structure check: a mode whose Tasks (or the mode itself, with no Task-bound data pass)
    declare no ``metrics``, or a declaration that cannot be used, each said with what to
    add (``undeclared``: what the sandboxed load found, `sandbox.verify_sandboxed`). The
    outer loop refuses such a mode, so a new package is refused here; a revision of one
    written before the rule is warned, as for ``INPUTS`` (`run_inputs.problems`)."""
    found = [str(said) for _mode, said in sorted((undeclared or {}).items())]
    if required:
        return found
    from refactory_dsh import target_guard
    for said in found:
        target_guard.warn(f"metrics (non-blocking for a revision): {said}")
    return []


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
    requires_success: dict[str, Any] | None = None,
    advice: list[str] | None = None,
    contract_draft: dict[str, Any] | None = None,
) -> list[str]:
    """Everything wrong with a staged package, as a list of reasons; ``advice``, when
    given, gathers what the check could not be sure of (`hygiene.knob_advice`).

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
    ``requires_success`` (``kind``, ``condition``: the design's success check, C57) holds
    each mode that wires the generic verifier to declaring it (`verification.wire_verification`).
    ``contract_draft`` (the approved ``design-contract.json``) holds each mode's card,
    generated by ``refactory mode card`` in a subprocess, to what the person approved it
    takes and gives (`package_contract.problems`); without one, no contract is checked.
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
    from refactory_dsh import hygiene
    problems.extend(hygiene.platform_patch_problems(root, advice=advice))
    # Read before the graph is loaded: a harness whose items are baked in, or whose
    # input port names nothing, is refused for the same reason a hardcoded sample is,
    # and the emit step can fix the source.
    problems.extend(baked_item_problems(root))
    problems.extend(unfeedable_data_node_problems(root))
    readme_issues = readme_problems(root)
    if is_new:
        # "No README" and "could not be read" are SOUND problems; missing section
        # headings (`MissingSections`) are advice for the reviewers (`hygiene.advise`, by
        # the caller) and for the builder's own command, never a send-back.
        problems.extend(issue for issue in readme_issues
                        if not isinstance(issue, MissingSections))
        if advice is not None:
            advice.extend(issue for issue in readme_issues
                          if isinstance(issue, MissingSections))
    elif readme_issues:
        from refactory_dsh import target_guard
        target_guard.warn(f"README (non-blocking): {'; '.join(readme_issues)}")

    from refactory_dsh import package_env
    env_site: str | None = None
    try:
        env_path = package_env.ensure(root)
    except package_env.PackageEnvError as exc:
        return [str(exc)]
    if env_path is not None:
        env_site = str(package_env.site_packages(env_path))

    checked = sandbox.verify_sandboxed(
        name,
        project=project,
        shared_project=shared_project,
        requires_data_node=requires_data_node,
        requires_task_ref=requires_task_ref,
        requires_task_refs=requires_task_refs,
        requires_input=requires_input,
        is_new=is_new,
        requires_success=requires_success,
        env_site_packages=env_site,
    )
    problems.extend(checked.payload.get("problems") or [])
    from refactory_dsh import adversarial, hygiene
    # Knobs no code was found reading, retry limits bound to no knob (C59): advice for the
    # reviewers, never a refusal (a check that cannot be sure must not refuse a sound tool).
    if advice is not None:
        advice.extend(hygiene.knob_advice(root, checked.payload.get("knob_use") or {}))
        advice.extend(missing_parallelism_knob_advice(root))
        advice.extend(nonstandard_task_score_advice(root))
    modes = checked.payload.get("modes") if checked.ok else None
    problems.extend(readme_command_problems(root, name, modes, required=is_new))
    problems.extend(adversarial.problems(root, required=requires_adversarial, modes=modes,
                                         package=name,
                                         task_bound=bool(requires_task_refs)))
    from refactory_dsh import run_inputs
    problems.extend(run_inputs.problems(root, modes=modes, requires_input=requires_input,
                                        required=is_new))
    problems.extend(undeclared_metrics_problems(checked.payload.get("undeclared"),
                                                required=is_new))
    if contract_draft is not None and checked.ok:
        cards, card_errors = package_contract.cards(root, name, env_site=env_site)
        problems.extend(package_contract.problems(contract_draft, name, cards, card_errors,
                                                  modes or {}))
    for cap_warning in checked.payload.get("warnings") or []:
        from refactory_dsh import target_guard
        target_guard.warn(f"cap (non-blocking): {cap_warning}")
    if not checked.ok and not problems:
        tail = "\n".join(checked.stderr.strip().splitlines()[-15:]) if checked.stderr.strip() else ""
        return [tail or checked.problem() or "the structural check could not be run"]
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
        # A reloop: this run already installed the package on a previous
        # iteration.  The origin stamp the install writes (`package_delivery._origin`)
        # identifies the installing run, so a match means the shared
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


def _staging_lock(shared: Path):
    """A file lock that serialises the conflict-check-to-swap window (#908).

    Returns a context manager.  The lock file sits next to the shared package
    directory so two installs of the same package name never overlap.
    """
    import contextlib
    import fcntl

    lock_path = shared.parent / f".{shared.name}.install.lock"

    @contextlib.contextmanager
    def _lock():
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)

    return _lock()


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
        shutil.copytree(source, dest, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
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


_fallback_run_ids: dict[str, str] = {}


def _invocation_run_id(workdir: Path) -> str:
    """The run's invocation id, or a per-process random id as fallback.

    Uses the same source as ``repo_change._run_id``: the ``invocation.json``
    file the spine writes into the run directory before the first node runs.

    When no invocation file exists (console create/edit verbs), a random 12-hex
    id is generated once per workdir and reused for the lifetime of the process,
    so two runs of the same package get distinct ids (#907).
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
    key = str(Path(workdir).resolve())
    if key not in _fallback_run_ids:
        import secrets
        _fallback_run_ids[key] = secrets.token_hex(6)
    return _fallback_run_ids[key]


def _dir_hash(root: Path) -> str:
    """A content hash of every file under ``root``, for change detection.

    Skips ``__pycache__`` directories and ``.pyc`` bytecode files, as the
    repository's other content hashes do (``authoring_evidence.py`` and
    ``registry.py``).  An import of the shared package between prepare and
    the install must not change the hash.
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
                                 record=False, clone_git_target=False)
    # The guard watches the person's project (C1), and refactory's checkout under its
    # package roots (dm-164); an edit of the run's worktree by emit is refused there too.
    target_guard.record(ctx.workdir, project, output_only=repo_change.OUTPUT_ONLY,
                        also=(Path(located["worktree"]),))
    loop = design_ops.build_loop_start(ctx, brief=str(prepared["brief"]),
                                       deliverable_kind="artifact", package=True)
    # The deliverable is a package, not a drawing or a data file (`PACKAGE_REVIEW_INSTRUCTIONS`).
    from refactory_dsh.authoring_evidence import PACKAGE_REVIEW_INSTRUCTIONS
    loop["review_instructions"] = PACKAGE_REVIEW_INSTRUCTIONS
    ctx.write_json("brief.json", {**(ctx.read_json("brief.json", {}) or {}),
                                  "check": package_check.COMMAND})
    planned = package_delivery.plan(project, name, revision_of)
    where = package_delivery.destination(project, name)
    ctx.write_text("delivery.md", package_delivery.delivery_md(
        planned, located, name=name, where=str(where)))
    ctx.write_text("reviews/design-review-feedback.txt",
                   "not run: initial design pass; no prior review\n")
    from refactory_dsh.design_contract import BUILDER_SPEC
    ctx.write_text(BUILDER_SPEC, "")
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
    Not a defect in the produced code, so the smoke stops rather than repairs
    (`smoke_failure`)."""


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
    # Replaced whole, never rewritten in place: the package check's runs draw it at once
    # (`package_check._run_stages`), and one must never read another's half-written copy.
    import uuid

    staged = copy.with_name(f"{copy.name}.{uuid.uuid4().hex}.tmp")
    staged.write_text(json.dumps(manifest, indent=2))
    os.replace(staged, copy)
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
            # An exact name wins over a suffix match, whatever the dict order.
            ordered = sorted(values.items(), key=lambda kv: kv[0].lower() != slug)
            for knob, knob_val in ordered:
                if knob.lower() == slug or knob.lower().endswith("_" + slug):
                    value = samples.get(knob) or knob_val
                    matched_knob = True
                    break
        else:
            matched_knob = True
        if not matched_knob:
            continue
        if not str(value or "").strip():
            raise ValueError(
                f"required input knob {wanted!r} is empty; the brief must "
                "provide a value or the mode must declare a default "
                "(see the design's '## What the tool needs')"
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


def _modules_in(folder: Path) -> set[str]:
    """The top-level Python modules a folder provides: its ``x.py`` and its packages
    ``x/``, at its root and under ``src/`` (a src layout)."""
    names: set[str] = set()
    for root in (folder, folder / "src"):
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if entry.suffix == ".py" and entry.is_file():
                names.add(entry.stem)
            elif entry.is_dir() and (entry / "__init__.py").is_file():
                names.add(entry.name)
            elif entry.is_dir() and entry.name.isidentifier() and any(entry.glob("*.py")):
                names.add(entry.name)  # a namespace package
    return names


def smoke_failure_kind(ctx: Any, detail: str, *, workdir: Path | None = None,
                       project: Path | None = None, timed_out: bool = False,
                       returncode: int | None = None) -> str:
    """What a failed run of the built mode means (`authoring_evidence.module_failure_kind`):
    a missing module is the environment's only when the package declares it needs it
    (its ``tools.py``) and nothing of the product provides it -- not the package itself,
    and not its input (the copies of the target repository and the other inputs the run
    was given, under ``workdir``). Never raises: a classification that fails is the
    product's ``code_failure``, so the builder gets the evidence instead of the run
    stopping (m3, ``No module named 'bookingkit'``)."""
    from refactory_dsh import authoring_evidence as evidence, toolchain

    try:
        name = str(ctx.facts["name"])
        project = Path(project) if project is not None else project_for_nodes()
        declared: set[str] = set()
        try:
            declared = {tool.probe.strip().split(".", 1)[0]
                        for tool in toolchain.read_tools(name, project) if tool.kind == "python"}
        except toolchain.ToolchainError:
            pass  # an unreadable declaration declares nothing; the structural check says so
        provided = {"refactory_packages", name, *_modules_in(registry.workspace_root(project) / name)}
        if workdir is not None:
            run = Path(workdir)
            provided |= _modules_in(run)
            copies = run / "input-copies"
            for folder in [*(sorted(copies.iterdir()) if copies.is_dir() else []),
                           run / "target-snapshot"]:
                provided |= _modules_in(folder)
        return evidence.module_failure_kind(detail, declared=declared, provided=provided,
                                            timed_out=timed_out, returncode=returncode)
    except Exception as exc:  # noqa: BLE001 - classification must never stop the build
        print(f"refactory: warning: the smoke's failure could not be classified ({exc!r}); "
              "it goes back to the builder", file=sys.stderr)
        return "code_failure"


def _smoke_working_copies(
    knob_overrides: dict[str, str],
    workdir: Path,
) -> dict[str, str]:
    """Writable copies of the protected inputs for the smoke's mode to work in.

    The protected copies in ``input-copies/`` stay for the input guard's check;
    the working copies in ``inputs/`` are what the mode's knobs point at, so
    ``ctx.knob('target')`` returns a path the mode may write into.

    A `run_inputs.RECORD` is written so that `run_inputs.rewrite()`, which runs
    inside the smoke when the package declares ``INPUTS``, skips re-copying these
    inputs (it would copy from ``inputs/`` to ``inputs/``, destroying them).
    """
    import json as _json

    from refactory_dsh import input_guard, run_inputs

    working_dir = Path(workdir) / run_inputs.FOLDER
    working_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, str] = {}
    record: dict[str, Any] = {}
    for name, copy_path in knob_overrides.items():
        source = Path(copy_path)
        dest = working_dir / name
        if source.is_dir():
            input_guard.copy_folder(source, dest, run_dir=workdir)
            result[name] = str(dest)
        elif source.is_file():
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest / source.name)
            input_guard._make_writable(dest / source.name)
            result[name] = str(dest / source.name)
        record[name] = {"copy": result[name], "how": "copied"}
    record_path = Path(workdir) / run_inputs.RECORD
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(_json.dumps(record, indent=2) + "\n")
    return result


def smoke(ctx: Any, *, project: Path | None = None, guard: Path | None = None,
          described: Any = None, check_input: bool = True,
          agent_nodes: list[str] | None = None,
          env: dict[str, str] | None = None) -> dict[str, Any]:
    """One canonical execution of the revision, followed by optional comparison.

    ``project`` is the project the package is loaded from, when that is not the person's
    (`project_for_nodes`): a view holding a commit's package (`package_check`). The
    person's input is still found and judged against their own project, and the source of
    a revision is still theirs. ``guard`` is a folder for this smoke's own input baseline
    (`input_guard.window_baseline`) instead of the run's. ``described`` is what describing
    the mode for the input guard found, when the caller has it (the package check describes
    it once for the smoke and the cases); else the smoke describes it. ``check_input``
    False leaves checking the person's input against ``guard`` to the caller, which runs
    the smoke at once with other runs and checks every window once all are done
    (`package_check._run_stages`); the smoke's copies are still checked here.
    ``agent_nodes`` are the mode's (`_agent_nodes`), when the caller has read them once
    for several runs.
    """
    from refactory_dsh import sandbox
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
    if agent_nodes is None:
        agent_nodes = _agent_nodes(name) if view is None else _agent_nodes(name, view)
    context = _model_context(ctx)
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    from refactory_dsh import input_guard

    if described is None:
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
    working_knobs = _smoke_working_copies(knob_overrides, workdir)
    brief_path = ctx.workdir / "brief.json"
    if brief_path.is_file() and not (workdir / "brief.json").exists():
        shutil.copy2(brief_path, workdir / "brief.json")
    smoke_knobs = {**(samples or {}), **working_knobs}
    result = sandbox.smoke(
        identifier, workdir, project=project, model=bool(agent_nodes),
        knobs=smoke_knobs or None, model_context=context, timeout_s=timeout_s,
        smoke_items=smoke_items, env=env, **split,
    )
    try:
        if check_input:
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
            if check_input:
                input_guard.check(ctx.workdir, at=guard)
        had_incidents = bool(excluded_ids) or any(
            r.get("incident_reruns") for r in item_records)
    from refactory_dsh import run_inputs
    copy_writes = [*input_guard.copy_changes(copies_before, input_guard.snapshot_copies(copies_dir)),
                   *run_inputs.copy_changes(workdir, copies_before)]
    if copy_writes:
        # The run's own failure, when it also failed, goes back with the write.
        failed = error if (error or not result.ok or exit_ok is False) else ""
        ctx.write_json("smoke.json", {
            "mode": identifier, "ok": False, "score": None, "sandboxed": True,
            "status": "input_copy_changed", "changes": copy_writes,
            **({"error": failed} if failed else {}),
            "workdir": str(workdir.resolve()),
        })
        raise input_guard.InputCopyChanged(copy_writes, failure=failed)
    reach_notes = _check_reach(
        ctx, "smoke.json", workdir, identifier=identifier,
        failed=error if (error or not result.ok or exit_ok is False) else "")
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
        # What the package check's hygiene reads (C59, `hygiene`).
        **{key: result.payload.get(key) for key in (
            "degraded_score", "scored", "changed", "changed_is_diff", "output_scope",
            "model_calls")},
        # The split sampled and the items each Task-bound node ran, so a reader can see
        # that no val or test item ran (`_smoke_split`, `sandbox.smoke_sample`).
        "split": split_record,
        "sampled_items": sample.get("per_node"),
        "warnings": warnings,
        "incident_reruns": {"excluded": sorted(excluded_ids)} if excluded_ids else None,
        "item_errors": item_errors or None,
        # What the confinement blocked in this run (`_check_reach`), for the report.
        **({"reach_notes": reach_notes} if reach_notes else {}),
        "status": ("pass" if ok else "split_refused" if refused else
                   smoke_failure_kind(ctx, error, workdir=workdir, project=project,
                                      timed_out=result.timed_out, returncode=result.returncode)),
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
        # The run's folder holds what each step wrote (its emit.txt, its outputs): the
        # evidence a builder needs to see why its mode failed (c1_g1: four rounds lost
        # guessing from the error line alone).
        raise ValueError(f"the new mode did not finish a run{qualifier}: "
                         f"{error or 'it failed without saying why'} (what each step wrote is in "
                         f"the run directory's smoke/{Path(workdir).name})")
    try:
        _check_artifacts(workdir, samples)
    except ValueError:
        payload["ok"] = False
        payload["error"] = str(sys.exc_info()[1])
        payload["status"] = smoke_failure_kind(ctx, payload["error"], workdir=workdir,
                                               project=project)
        ctx.write_json("smoke.json", payload)
        raise
    score = float(result.payload.get("score") or 0.0)
    ctx.write_json("smoke.json", payload)
    try:
        _check_unscored_result(identifier, workdir, smoke_score=score, project=project)
    except ValueError:
        payload["ok"] = False
        payload["error"] = str(sys.exc_info()[1])
        payload["status"] = smoke_failure_kind(ctx, payload["error"], workdir=workdir,
                                               project=project)
        ctx.write_json("smoke.json", payload)
        raise
    _has_model = getattr(ctx, "model", None) is not None
    revised = _revision(ctx, revision, score, not_comparable=(
        f"{identifier} calls a model ({', '.join(agent_nodes)}), and one sample of a model call "
        "is not a score to refuse a revision on" if agent_nodes and not _has_model else ""),
        revised_declared=result.payload.get("declared_knobs"),
        revised_constructed=result.payload.get("constructed_knobs"),
        revised_methods=result.payload.get("knob_methods"),
        smoke_knobs=smoke_knobs, source_overrides=source_overrides, guard=guard,
        package_dir=_checked_package(ctx, name, view),
        model_calling=bool(agent_nodes))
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
        if not notice or notice[1:].rstrip(". ") in str(exc):  # said already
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
    # The commit this send-back was found on: the reviewers get only a diagnostic for the
    # commit they judge (`design_ops._prepare_attempt`).
    ctx.set_fact("validation_commit", str(ctx.facts.get("commit") or ""))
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
    for name in ("smoke.json", "revision.json", "empty-input.json", "adversarial.json",
                 "probe.json", "claim-check.json", "platform-cases.json",
                 "authored-cases.json", "qa-live-runs.json"):
        if ctx.exists(name):
            path = ctx.workdir / ".refactory" / "validation-history" / "prior"
            path.mkdir(parents=True, exist_ok=True)
            import uuid
            (path / (uuid.uuid4().hex + "-" + name)).write_text(ctx.read_text(name))
            (ctx.workdir / name).unlink()


def _check_reach(ctx: Any, receipt: str, workdir: Path, *, identifier: str,
                 failed: str = "") -> list[str]:
    """Raise `reach_scan.ReachedOutside` when a run of the created mode in ``workdir``
    reached outside it, recording it on the run's ``receipt`` first: a fix-up for the
    builder, as a write into the input's copy is (C33). Returns what the confinement
    blocked (the scan's notes, kept on the receipt as ``reach_notes``), for a caller
    that writes the receipt again."""
    from refactory_dsh import reach_scan

    found, notes = reach_scan.scan(workdir)
    existing = ctx.read_json(receipt, {}) or {}
    if notes:
        existing = {**existing, "reach_notes": notes}
    if not found:
        if notes:
            ctx.write_json(receipt, existing)
        return notes
    ctx.write_json(receipt, {**existing, "mode": identifier,
                             "ok": False, "status": "reached_outside", "findings": found,
                             **({"error": failed} if failed else {}),
                             "workdir": str(Path(workdir).resolve())})
    raise reach_scan.ReachedOutside(found, run=workdir)


def smoke_failure(ctx: Any, exc: Exception, *, guard: Path | None = None,
                  who: str = "") -> tuple[str, str]:
    """What a failed `smoke` or `check_empty_input` means for the build: ``("repair",
    detail)`` for the builder to fix, or ``("halt", reason)`` for an outcome nobody can
    call (a timeout); a failure no repair can fix is raised (`BuildLoopStop`, or the
    unrepairable stop's `ValueError`). The evidence is recorded either way.

    The smoke gate's judgement, shared with the build loop's package check
    (`package_check`), whose ``guard`` folder holds the smoke's own input baseline.
    """
    from refactory_dsh import adversarial, authoring_evidence as evidence, claim_check, empty_input, input_guard
    from refactory_dsh import reach_scan
    from refactory_dsh.package_check import FINDINGS

    if isinstance(exc, FINDINGS):
        # A typed, repairable code finding (`package_check.FINDINGS`): its reason quotes
        # file names the mode chose, so it is never classified by its words
        # (`evidence.failure_kind`). The empty-input run reported on no input; an
        # adversarial case was reported as a success; the result differs from the person's
        # expected answers; the run wrote into its copy of the input; its agent reached
        # outside its run folder; or it ran the person's script on what stands for their
        # own folder (the probe).
        detail = str(exc)
        receipt = ({"empty_input": exc.receipt} if isinstance(exc, empty_input.Finding) else
                   {"adversarial": exc.receipt} if isinstance(exc, adversarial.Finding) else
                   {"claim": exc.receipt} if isinstance(exc, claim_check.Finding) else {})
        evidence.record(ctx, {"status": "code_failure", "detail": detail,
                              "smoke": ctx.read_json("smoke.json", {}), **receipt,
                              "revision": ctx.read_json("revision.json", None)})
        return "repair", detail
    if isinstance(exc, reach_scan.PlatformDenied):
        # Refactory's own fault (its sandbox denied the agent a folder refactory gave
        # it): no repair of the mode can fix it, and the builder is never told it did wrong.
        evidence.record(ctx, {"status": "platform_error", "detail": str(exc),
                              "revision": ctx.read_json("revision.json", None)})
        raise BuildLoopStop(str(exc)) from exc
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
                f"something else wrote there); {input_guard.what_to_do(exc.changes)}"
            ) from exc
        # Named by the window that caught it (`package_check.WINDOWS`): the smoke's, the
        # empty-input run's or the adversarial cases'; ``who`` when the caller knows better
        # (the package check's runs ran at once, so any of them could have written).
        from refactory_dsh.package_check import WINDOWS

        who = who or (WINDOWS.get(guard.name, WINDOWS["smoke"]) if guard is not None
                      else WINDOWS["smoke"])
        detail = (
            f"{who} modified the person's input: {'; '.join(exc.changes[:3])}. "
            "A created mode must never write into its input folders"
        )
        evidence.record(ctx, {"status": "code_failure", "detail": detail,
                              "smoke": ctx.read_json("smoke.json", {}),
                              "revision": ctx.read_json("revision.json", None)})
        return "repair", detail
    detail = f"{type(exc).__name__}: {exc}"
    receipt: dict[str, Any] = {}
    try:
        receipt = ctx.read_json("smoke.json", {}) or {}
        kind = receipt.get("status")
        if kind in (None, "pass") or not isinstance(kind, str):
            kind = smoke_failure_kind(ctx, detail, workdir=receipt.get("workdir"))
    except Exception as unexpected:  # noqa: BLE001 - never stop the build on this
        # The failure could not be classified: it goes back to the builder with its
        # evidence, as the product's defect, rather than ending the check.
        try:
            evidence.record(ctx, {"status": "code_failure", "detail": detail,
                                  "classification_error": repr(unexpected), "smoke": receipt,
                                  "revision": None})
        except Exception as unrecorded:  # noqa: BLE001
            print(f"refactory: warning: the smoke's failure was not recorded ({unrecorded!r})",
                  file=sys.stderr)
        return "repair", detail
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
                      guard: Path | None = None, identifier: str = "",
                      check_input: bool = True,
                      agent_nodes: list[str] | None = None) -> dict[str, Any]:
    """Run the new mode once more with its input empty; refuse it if it reports anyway.

    In an edit (``revision_of``), a revision that reports anyway is refused only when the
    mode it revises stops on the same empty input, or cannot be judged for what it is
    (`empty_input.against_original`): one that behaves as its original did, or whose
    original's run could not be judged (a timeout, an unavailable model or library), is an
    advisory note, not a send-back.

    ``project`` and ``guard`` are `smoke`'s: where the mode is loaded from, and a folder
    for this run's own input baseline. ``identifier`` is the mode, when the smoke has not
    written it yet (the package check runs the two at once); else the smoke's.
    ``check_input`` and ``agent_nodes`` are `smoke`'s.

    Called by the smoke gate after the canonical smoke passed, on either runtime. The
    receipt is ``empty-input.json``. A finding is raised as `empty_input.Finding`, which
    the gate sends back to the builder with the reason, and the package is not marked as
    passed. A check that could not judge the mode (inconclusive, not applicable) is a run
    warning and goes into the run's report. See `refactory_dsh.empty_input` for what
    counts as an input and as a result.
    """
    from refactory_dsh import empty_input, sandbox, target_guard
    import uuid

    identifier = identifier or str(ctx.read_json("smoke.json", {}).get("mode") or "")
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
    # never a val or test item. The smoke draws it too, and is refused first when it cannot.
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
        model=bool(agent_nodes if agent_nodes is not None else
                   _agent_nodes(name) if view is None else _agent_nodes(name, view)),
        timeout_s=timeout_s,
        model_context=context, smoke_items=int(ctx.knob("smoke_items", 3)), split=split,
    )
    revision = str(ctx.facts.get("revision_of") or "").strip()
    if revision and receipt.get("status") == "finding":
        # An edit is judged against the mode it revises, on the same empty input, inside
        # this same input-guard window (ea2: the original already exited 0 on an empty
        # folder, and the send-back made the builder add a `raise` nobody asked for).
        receipt = empty_input.against_original(receipt, empty_input.run(
            revision, ctx.workdir / "smoke-empty-input" / f"original-{uuid.uuid4().hex}",
            run_root=ctx.workdir, project=person, samples=samples, declared=declared,
            model=_calls_a_model(person, revision), timeout_s=timeout_s,
            model_context=context, smoke_items=int(ctx.knob("smoke_items", 3)), split=split,
            load_ops=True,
        ), revision)
    try:
        if check_input:
            input_guard.check(ctx.workdir, at=guard)
    except input_guard.InputChanged as exc:
        ctx.write_json(empty_input.RECEIPT, {
            **receipt, "status": "input_changed", "error": str(exc),
            "changes": exc.changes,
        })
        raise
    ctx.write_json(empty_input.RECEIPT, receipt)
    if receipt.get("workdir"):
        _check_reach(ctx, empty_input.RECEIPT, Path(receipt["workdir"]), identifier=identifier)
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
    the smoke ran, and refuse the mode if it reports success on one (C33): `run_adversarial`
    on the smoke's mode, then `judge_adversarial` against the smoke's score. The package
    check runs the two halves itself, the cases beside the smoke (`package_check.check`)."""
    smoke_record = ctx.read_json("smoke.json", {}) or {}
    ran = run_adversarial(ctx, project=project, guard=guard,
                          identifier=str(smoke_record.get("mode") or ""),
                          described=smoke_record.get("described"))
    return judge_adversarial(ctx, ran, smoke_score=smoke_record.get("score"))


def run_adversarial(ctx: Any, *, project: Path | None = None, guard: Path | None = None,
                    identifier: str, described: Any = None,
                    only: set[str] | None = None,
                    check_input: bool = True,
                    agent_nodes: list[str] | None = None,
                    cases: list[dict[str, Any]] | None = None,
                    prepare: Any = None,
                    output_root: Path | None = None,
                    receipt_name: str = "",
                    timeout_s: int | None = None,
                    own_inputs: Path | None = None,
                    copy_own: Any = None) -> dict[str, Any] | None:
    """Run each case the package declares to tempt a false success (`adversarial`), and
    check the person's input and the cases' copies after; `judge_adversarial` gives the
    verdicts. None when there is nothing to run.

    The platform's own cases (`platform_cases`) run the same way, with four more
    arguments: ``cases``, the cases to run instead of the package's; ``prepare``, called
    with each case's plan and its copies' knob values once its inputs are copied and
    before the run (where a case changes its copy of the input); ``output_root``, where the
    runs go instead of the run directory's ``smoke-adversarial`` (a folder the builder is
    never told of, `platform_cases.cases_root`); ``receipt_name``, the receipt written when
    a run writes into its copies; and ``timeout_s``, each run's limit instead of
    `adversarial.TIMEOUT_S`. ``own_inputs`` is a folder of the platform's whose files are
    the cases' inputs, not the person's (QA's cases, `qa_cases.snapshot`): outside the
    person's input guard, and copied into each run by ``copy_own(source, dest)`` (which
    follows no link, `qa_cases.copy_own`) instead of `input_guard.copy`. A path is the
    platform's by its own spelling, no link resolved.

    ``project`` and ``guard`` are `smoke`'s. Each case runs as the smoke runs, but on one
    item and within `adversarial.TIMEOUT_S` (or the smoke's limit, when shorter), and the
    cases run at once: its knob values over the brief's samples, its inputs copied
    (`input_guard.copy`) and its copies checked after (`input_guard.snapshot_copies`). A
    case's fixture is the package's, not the person's: it is copied like an input, and a
    write into it is a write into the copy. One window of the guard covers the person's
    input for all the cases, checked once they are done. ``identifier`` is the smoke's
    mode, and ``described`` what describing it for the input guard found (described here
    when not given), so the cases need not wait for the smoke. ``only`` names the cases to
    run, when not all (the check beside the reviews runs only those a reused self-check
    did not judge). ``check_input`` and ``agent_nodes`` are `smoke`'s.

    A write into the person's input or into a case's copy is raised here
    (`input_guard.InputChanged`, `input_guard.InputCopyChanged`), with the receipt written.
    """
    from concurrent.futures import ThreadPoolExecutor

    from refactory_dsh import adversarial, input_guard, sandbox
    from refactory_dsh.items import write_source
    import uuid

    name = str(ctx.facts["name"])
    person = project_for_nodes()
    view = Path(project) if project is not None else None
    project = view or person
    root = registry.workspace_root(project) / name
    if cases is None:
        try:
            cases = adversarial.load(root) or []
        except ValueError:
            cases = []  # the structural check refused it already
    receipt_name = receipt_name or adversarial.RECEIPT
    runs_root = Path(output_root) if output_root is not None else ctx.workdir / "smoke-adversarial"
    if only is not None:
        cases = [case for case in cases if case.get("name") in only]
    if not identifier or not cases:
        return None
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input") or declared_inputs(ctx.knob("requires_input", "")))
    context = _model_context(ctx)
    smoke_timeout = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    timeout_s = max(1, min(int(timeout_s or adversarial.TIMEOUT_S), smoke_timeout))
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    split, _record = _smoke_split(ctx)
    model = bool(agent_nodes if agent_nodes is not None else
                 _agent_nodes(name) if view is None else _agent_nodes(name, view))
    if described is None:
        described = describe_for_guard(identifier, project, timeout_s=timeout_s)
    described_by_mode = {identifier: described}
    package_root = root.resolve()
    # The platform's own folder, as spelled and resolved alike (REFACTORY_HOME or the home
    # folder may lie behind a link, and a case's knob values arrive resolved). A case's
    # path itself is never resolved here: a link swapped in under the folder keeps its
    # spelling, so it is still the platform's, copied by ``copy_own``, never followed.
    platform_roots = ({Path(os.path.abspath(own_inputs)), Path(own_inputs).resolve()}
                      if own_inputs is not None else set())

    def under_own(value: Any) -> bool:
        spelled = Path(os.path.abspath(str(value)))
        return any(spelled.is_relative_to(own) for own in platform_roots)

    def owned(inp: Any) -> bool:
        return under_own(inp.path)

    # Each case's inputs; the person's are guarded in one window, the package's fixtures
    # and the platform's own inputs are only copied (and checked through their copies).
    planned: list[dict[str, Any]] = []
    for case in cases:
        mode = f"{name}/{case['mode']}" if case.get("mode") else identifier
        if mode not in described_by_mode:
            described_by_mode[mode] = describe_for_guard(mode, project, timeout_s=timeout_s)
        samples = {**_smoke_samples(ctx), **adversarial.knob_values(case, root)}
        inputs = input_guard.resolve(mode, person, described_by_mode[mode], samples=samples,
                                     declared=declared, run_root=ctx.workdir)
        # A knob whose case value is the platform's keeps that value as given, whatever
        # resolving it found (a link put in its place since).
        own_values = {knob: value for knob, value in adversarial.knob_values(case, root).items()
                      if under_own(value)}
        inputs = [input_guard.DeclaredInput("knob", inp.name, Path(own_values[inp.name]))
                  if inp.kind == "knob" and inp.name in own_values else inp for inp in inputs]
        # Every fixture runs from a copy, as an input does, declared input or not.
        named = {inp.name for inp in inputs if inp.kind == "knob"}
        inputs += [input_guard.DeclaredInput("knob", knob, Path(value))
                   for knob, value in adversarial.knob_values(case, root).items()
                   if (str(case["knobs"][knob]).startswith(adversarial.IN_PACKAGE)
                       or owned(input_guard.DeclaredInput("knob", knob, Path(value))))
                   and knob not in named]
        planned.append({"case": case, "mode": mode, "samples": samples, "inputs": inputs,
                        "root": str(root),
                        "workdir": runs_root / uuid.uuid4().hex})
    # The person's inputs the smoke guards (a case's run may still reach them), and any
    # other input of a case that is not one of the package's fixtures.
    smoke_inputs = guarded_inputs(ctx, identifier, project, timeout_s=timeout_s,
                                  described=described_by_mode[identifier])
    persons = list({inp.path: inp for inp in [*smoke_inputs, *(
        inp for entry in planned for inp in entry["inputs"])]
        if not owned(inp) and not Path(inp.path).resolve().is_relative_to(package_root)}.values())
    if guard is None:
        input_guard.baseline(ctx.workdir, persons)
    else:
        input_guard.window_baseline(ctx.workdir, guard, persons)

    def run(entry: dict[str, Any]) -> dict[str, Any]:
        from refactory_dsh.budgets import BudgetExhausted

        workdir, copies = entry["workdir"], entry["workdir"] / "input-copies"
        try:
            knob_overrides, source_overrides = input_guard.copy(
                [inp for inp in entry["inputs"] if not owned(inp)], copies, run_dir=workdir)
            for inp in entry["inputs"]:
                if owned(inp):  # the platform's copy of QA's input: no link followed
                    if inp.kind != "knob" or copy_own is None:
                        raise ValueError(f"{inp.path} is the platform's own input, given as "
                                         f"{inp.kind}; only a knob can be")
                    knob_overrides[inp.name] = str(copy_own(Path(inp.path),
                                                            copies / f"knob-{inp.name}"))
            for node_id, override in source_overrides.items():
                write_source(workdir, node_id=node_id, **override)
            working_knobs = _smoke_working_copies(knob_overrides, workdir)
            if prepare is not None:
                prepare(entry, working_knobs)
        except (input_guard.InputChanged, input_guard.InputCopyChanged, BudgetExhausted):
            raise
        except Exception as exc:
            return {"result": sandbox.SandboxResult(
                        ok=False, returncode=1,
                        stdout=f"inconclusive: case could not be set up: {exc}"),
                    "written": [], "setup_failed": True}
        before = input_guard.snapshot_copies(copies)
        from refactory_dsh import run_inputs
        inputs_before = run_inputs.snapshot_working(workdir) if prepare is not None else {}
        result = sandbox.smoke(
            entry["mode"], workdir, project=project, model=model,
            knobs={**entry["samples"], **working_knobs}, model_context=context,
            timeout_s=timeout_s, smoke_items=1, **split)
        return {"result": result,
                "written": [*input_guard.copy_changes(before, input_guard.snapshot_copies(copies)),
                            *run_inputs.copy_changes(workdir, inputs_before or before)]}

    # Each case's run in a copy of this context, so a cancel the package check set for its
    # runs reaches it (`sandbox.CANCEL`).
    import contextvars

    with ThreadPoolExecutor(max_workers=len(planned)) as pool:
        futures = [pool.submit(contextvars.copy_context().run, run, entry) for entry in planned]
        outcomes = [future.result() for future in futures]

    results: list[dict[str, Any]] = []
    receipt: dict[str, Any] = {"mode": identifier, "timeout_s": timeout_s, "cases": results}
    for entry, outcome in zip(planned, outcomes):
        case, result = entry["case"], outcome["result"]
        results.append({"name": case.get("name"), "expect": case.get("expect"),
                        "mode": entry["mode"], "knobs": entry["samples"],
                        "workdir": str(entry["workdir"].resolve()),
                        "elapsed_s": result.elapsed_s,
                        "model_calls": result.payload.get("model_calls") if result.payload else None,
                        "iterations": result.payload.get("iterations") if result.payload else None})
    try:
        if check_input:
            input_guard.check(ctx.workdir, at=guard)
    except input_guard.InputChanged as exc:
        receipt.update(status="input_changed", changes=exc.changes)
        ctx.write_json(receipt_name, receipt)
        raise
    written = [change for outcome in outcomes for change in outcome["written"]]
    if written:
        for entry, outcome in zip(results, outcomes):
            if outcome["written"]:
                entry.update(status="input_copy_changed", changes=outcome["written"])
        receipt.update(status="input_copy_changed", changes=written)
        ctx.write_json(receipt_name, receipt)
        raise input_guard.InputCopyChanged(written)
    from refactory_dsh import reach_scan
    reached: list[str] = []
    all_notes: list[str] = []
    for entry in planned:
        entry_found, entry_notes = reach_scan.scan(entry["workdir"])
        reached.extend(entry_found)
        all_notes.extend(entry_notes)
    if all_notes:
        receipt["reach_notes"] = all_notes
    if reached:
        receipt.update(status="reached_outside", findings=reached)
        ctx.write_json(receipt_name, receipt)
        exc = reach_scan.ReachedOutside(reached)
        # The runs ended before the scan, so the caller can still judge them: a false
        # success beside the reach is a finding too (`platform_cases.run`).
        exc.ran = {"receipt": receipt, "planned": planned, "results": results,
                   "outcomes": outcomes, "reached": reached}
        if output_root is not None:
            exc.ran["root"] = str(Path(runs_root).parent)
        raise exc
    return {"receipt": receipt, "planned": planned, "results": results,
            "outcomes": outcomes}


def case_outcome(result: Any, workdir: Path) -> tuple[bool, str, Any]:
    """``(ok, error, score)`` of one case's run (`run_adversarial`): it ended ok, with no
    item of its pipeline failing, and the score it reported then (None otherwise)."""
    from refactory_dsh.optim.base import pipeline_item_errors

    error = result.problem() if not result.ok else str(result.payload.get("error") or "")
    ok = result.ok and result.payload.get("exit_ok") is not False
    item_errors = pipeline_item_errors(_read_smoke_item_records(Path(workdir)))
    if ok and item_errors:
        ok, error = False, "; ".join(f"{e['kind']} (item {e.get('item')}): {e.get('first')}"
                                     for e in item_errors[:2])
    return ok, error, (result.payload.get("score") if ok else None)


def judge_adversarial(ctx: Any, ran: dict[str, Any] | None, *, smoke_score: Any,
                      kept: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The verdicts on `run_adversarial`'s runs, against the smoke's ``smoke_score``: the
    receipt (`adversarial.RECEIPT`) is written, a case the mode reports as a success (or
    whose score cannot tell success from failure) is raised as `adversarial.Finding`, which
    goes back to the builder with the reason, and an inconclusive case is a run warning.
    ``kept`` are the verdicts a reused self-check already gave (`package_check.check`),
    carried into the receipt as they are. Each case's ``ran`` says whether it ran at all (a
    platform failure leaves it unjudged), so a reuse runs it again."""
    from refactory_dsh import adversarial, target_guard

    kept = list(kept or [])
    if ran is None:
        if not kept:
            return {}
        ran = {"receipt": {"mode": kept[0].get("mode", ""), "cases": []}, "planned": [],
               "results": [], "outcomes": []}
    receipt, planned, results, outcomes = (ran["receipt"], ran["planned"], ran["results"],
                                           ran["outcomes"])
    brief = ctx.read_json("brief.json", {}) or {}
    task_bound = bool(brief.get("task_refs") or brief.get("task_ref"))
    has_finding = False
    for plan, entry, outcome in zip(planned, results, outcomes):
        result, case = outcome["result"], plan["case"]
        if outcome.get("setup_failed"):
            reason = str(result.stdout or "case could not be set up")
            if adversarial._package_code_error(reason):
                entry.update(status="finding", reason=reason, exit_ok=False,
                             score=None, error=reason, timed_out=False, returncode=1)
                entry["ran"] = True
                has_finding = True
            else:
                entry.update(status="inconclusive", reason=reason, exit_ok=False,
                             score=None, error=reason, timed_out=False, returncode=1)
                entry["ran"] = True
                target_guard.warn(f"an adversarial case was inconclusive for {entry['mode']}: "
                                  f"{reason}")
            continue
        ok, error, score = case_outcome(result, Path(entry["workdir"]))
        # Named relative to the run directory, as the smoke's failure names its folder.
        run_dir = Path(ctx.workdir).resolve()
        workdir = Path(entry["workdir"]).resolve()
        folder = (workdir.relative_to(run_dir).as_posix()
                  if workdir.is_relative_to(run_dir) else "")
        status, reason = adversarial.verdict(
            case, ok=ok, timed_out=result.timed_out, error=error, score=score,
            smoke_score=smoke_score, returncode=result.returncode,
            task_bound=task_bound,
            timeout_kind=result.timeout_kind,
            elapsed_s=result.elapsed_s,
            model_calls=result.payload.get("model_calls") if result.payload else None,
            folder=folder, files=adversarial.evidence_files(workdir) if folder else (),
            crashed=adversarial.run_crashed(workdir))
        entry.update(status=status, reason=reason, exit_ok=ok, score=score, error=error,
                     timed_out=result.timed_out, returncode=result.returncode)
        entry["ran"] = True
        if status == "finding":
            has_finding = True
        if status == "inconclusive":
            target_guard.warn(f"an adversarial case was inconclusive for {entry['mode']}: "
                              f"{reason}")
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
    receipt["cases"] = results = [*kept, *results]
    if has_finding:
        # A case that found a defect is locked for the rest of the run: the builder fixes
        # the tool, never the case (C58; m6's builder rewrote one four times).
        found = [plan for plan, entry in zip(planned, results[len(kept):])
                 if entry.get("status") == "finding"]
        if found:
            adversarial.lock(ctx.workdir, [plan["case"] for plan in found],
                             Path(found[0]["root"]))
        all_reasons = [str(r.get("reason") or "") for r in results if r.get("status") == "finding"]
        receipt.update(status="finding", reason=all_reasons[0] if all_reasons else "")
        ctx.write_json(adversarial.RECEIPT, receipt)
        raise adversarial.Finding(receipt)
    if all(r["status"] == "pass" for r in results):
        receipt["status"] = "pass"
    elif all(r["status"] == "inconclusive" for r in results) and results:
        unjudged_cases = [
            {"name": str(r.get("name", "?")), "reason": str(r.get("reason", "?"))}
            for r in results if r.get("status") == "inconclusive"
        ]
        receipt["status"] = "unjudged"
        receipt["unjudged_cases"] = unjudged_cases
    else:
        receipt["status"] = "inconclusive"
    ctx.write_json(adversarial.RECEIPT, receipt)
    return receipt


def _changed_defaults(source_declared: Any, revised_declared: Any,
                      samples: dict[str, str]) -> list[str]:
    """The knobs whose declared default the revision changed (dm-263).

    Both smokes run on their own defaults, except the sample knobs both are given, so a
    default the revision changed moves its score without the change being better: an
    edit that raised `budget` from 3 to 8 scored 0.875 → 1.08. Each as ``budget 3 → 8``.

    ``source_declared`` and ``revised_declared`` are what each mode's code declares
    (`declared_knobs`, the smoke's ``declared_knobs``), never the values a run held: the
    smoke sets a data node's parallelism knob to its sample size, so a frozen
    ``data_parallelism`` declared 8 ran at 3 and was recorded as "8 → 3" though neither
    source changed it. Only the knobs both modes declare: a knob the revision adds is
    part of its change.
    """
    if not isinstance(source_declared, dict) or not isinstance(revised_declared, dict):
        return []

    def default(entry: Any) -> Any:
        # Compared as JSON, the form the revision's report came back in.
        return json.loads(json.dumps((entry or {}).get("default"), default=str))

    def shown(value: Any) -> str:
        return value if isinstance(value, str) else json.dumps(value, default=str)

    both = {name for name in set(source_declared) & set(revised_declared)
            if isinstance(source_declared[name], dict)
            and isinstance(revised_declared[name], dict)}
    return [f"{name} {shown(default(source_declared[name]))} → "
            f"{shown(default(revised_declared[name]))}"
            for name in sorted(both - set(samples))
            if default(source_declared[name]) != default(revised_declared[name])]


def declared_knobs(mode: Any) -> dict[str, dict[str, Any]]:
    """A mode's knobs as its code declares them (`nn.Mode.declare`): each name's
    ``default`` and whether it is ``frozen``. The shape the sandboxed smoke reports for the
    mode it ran (``declared_knobs``), so the two sides of `_frozen_knob_verdicts` compare
    alike. ``mode`` is an instance, as `nn.Mode` itself calls ``declare`` (an author may
    write it as a plain method)."""
    return {name: {"default": knob.default, "frozen": bool(knob.frozen)}
            for name, knob in mode.declare().items()}


def _looks_like_a_path(value: Any) -> bool:
    """Whether a knob's default can only be a file or folder: absolute, or starting with
    ``~``, ``./`` or ``../``, with no whitespace and no ``://`` in it. Narrow on purpose:
    a command, a model name or an address may hold a slash (``pytest -q tests/``,
    ``org/model``), and a bare relative path reads like one of those, so it is not taken
    for a path."""
    return (isinstance(value, str)
            and (os.path.isabs(value) or value.startswith(("~", "./", "../")))
            and not any(character.isspace() for character in value) and "://" not in value)


def _input_knobs(ctx: Any, source: Any) -> tuple[str, ...]:
    """The knobs of the mode a revision came from (``source``, an instance) that name
    inputs, for `_frozen_knob_verdicts`: those the run's ``requires_input`` fact lists
    (`_requires_input_names`: the person's list or the plan's, never ``brief.json``,
    which is a file in the run). When the source's own package declares ``INPUTS``, only
    those of them it declares too: the package's word on what its inputs are stands, and
    the revision's ``INPUTS`` is never read."""
    from refactory_dsh import run_inputs

    named = _requires_input_names(ctx.facts.get("requires_input"))
    declared = run_inputs.declared(source)
    return named if declared is None else tuple(name for name in named if name in declared)


class FrozenKnobChanged(ValueError):
    """The revision changed a frozen knob: a SOUND gate finding, typed."""


class KnobMethodOverridden(ValueError):
    """The revision overrides the mode's own knob methods (and changed no frozen knob):
    typed for its gate (HONEST), and judged as any plain failure of the smoke is."""


class ScoreRegressed(ValueError):
    """The revision scores lower than the mode it revises: typed for its gate (HONEST),
    and judged as any plain failure of the smoke is."""


def _frozen_knob_verdicts(source: Any, revised: Any, constructed: Any = None, *,
                          inputs: tuple[str, ...] = ()) -> tuple[list[str], list[str]]:
    """The original's frozen knobs the revision changed, each as ``name (old → new)``:
    those that send the revision back, and those that are advice for the reviewers.

    Advice is one case only. A frozen knob that names an input of the brief (``inputs``,
    `_input_knobs`) often holds a path on the author's machine as its default, and an
    edit that empties it changes nothing a run is given: every run names its own input.
    It is advice when all hold: the knob is in ``inputs``; the original's default looks
    like a path (`_looks_like_a_path`: a frozen command, model name or any other setting
    emptied is a real change, whatever list names the knob); the revision's declared
    default is empty (``""`` or ``None``, nothing else); and the mode as constructed
    holds that same empty value. ``constructed`` missing, or not holding the knob, is not
    proof of that, so the change stays binding. Any other new value, a removal, a
    constructed difference, and every frozen knob that is not an input send the revision
    back as before.

    ``source`` and ``revised`` are what the code declares (`declared_knobs`): the
    original's, and the revision's as its smoke reported them. A frozen knob whose declared
    default differs is a change, and so is one the revision no longer declares.
    ``constructed`` is what the revision's mode held as constructed, before the smoke set
    anything (the smoke's ``constructed_knobs``, read from the instance): a frozen knob
    held at another value than the original's default was moved after declaring (an
    ``__init__`` that sets it), whatever a ``state_dict()`` says. Never the values the run
    held: the smoke points the sample knobs and the input knobs at copies (ea2:
    ``plates_dir`` was sent back on every build when those counted). Frozen is the
    original's word: the revision cannot release a knob by unfreezing it, and a knob it
    newly freezes was not frozen in what it revises.

    Known limit: what the knobs do is not compared. A value hard-coded in ``build()`` or
    in an op instead of read from the knob, or a node rebound from the frozen knob to an
    unfrozen one, is not caught here; the reviews judge the diff for that.
    """
    if not isinstance(source, dict) or not isinstance(revised, dict):
        return [], []

    def json_form(value: Any) -> Any:
        # Compared as JSON, the form the revision's report came back in.
        return json.loads(json.dumps(value, default=str))

    def default(entry: Any) -> Any:
        return json_form((entry or {}).get("default"))

    def shown(value: Any) -> str:
        if value == "":
            return "empty"
        return value if isinstance(value, str) else json.dumps(value, default=str)

    frozen = {name for name, entry in source.items()
              if isinstance(entry, dict) and entry.get("frozen")}
    changes: dict[str, str] = {}
    advised: dict[str, str] = {}
    for name in sorted(frozen):
        was = default(source[name])
        if not isinstance(revised.get(name), dict):
            changes[name] = f"{name} ({shown(was)} → removed from declare())"
        elif default(revised[name]) != was:
            now = default(revised[name])
            emptied = (name in inputs and _looks_like_a_path(was)
                       and (now == "" or now is None)
                       and isinstance(constructed, dict) and name in constructed
                       and json_form(constructed[name]) == now)
            (advised if emptied else changes)[name] = f"{name} ({shown(was)} → {shown(now)})"
        elif (isinstance(constructed, dict) and name in constructed
              and json_form(constructed[name]) != was):
            changes[name] = (f"{name} ({shown(was)} → {shown(json_form(constructed[name]))}, "
                             "the value the mode holds as constructed)")
    return ([changes[name] for name in sorted(changes)],
            [advised[name] for name in sorted(advised)])


def _knob_method_overrides(source: Any, revised: Any) -> dict[str, str]:
    """The knob methods (`sandbox.KNOB_METHODS`) the revision's mode overrides and the
    original's (``source``, an instance) does not, each with where it is defined. An
    original that already overrides one keeps it. ``revised`` is the smoke's
    ``knob_methods`` (`sandbox.knob_method_overrides`), or None when it could not say."""
    from refactory_dsh.sandbox import knob_method_overrides

    if not isinstance(revised, dict):
        return {}
    kept = knob_method_overrides(source)
    return {name: str(owner) for name, owner in sorted(revised.items()) if name not in kept}


def _revision(
    ctx: Any, revision: str, after: float | None, *, not_comparable: str = "",
    revised_declared: Any = None,
    revised_constructed: Any = None,
    revised_methods: Any = None,
    smoke_knobs: dict[str, str] | None = None,
    source_overrides: dict[str, dict[str, str]] | None = None,
    guard: Path | None = None,
    package_dir: Path | None = None,
    model_calling: bool = False,
) -> dict[str, Any]:
    """Score the mode a revision came from, and refuse a revision that scores lower.

    ``revised_declared`` is the revision's knobs as its code declares them (the smoke's
    ``declared_knobs``), which the "not like for like" note and the frozen-knob check
    read; ``revised_constructed`` the values its mode held as constructed
    (``constructed_knobs``), which the frozen-knob check reads;
    ``revised_methods`` the knob methods its mode overrides (``knob_methods``,
    `_knob_method_overrides`).
    ``guard`` is the smoke's own input baseline folder, when it had one; ``package_dir``
    is where the checked package is (`_checked_package`), which the provenance goes into.

    The comparison is only meaningful between two modes a single smoke run can be
    repeated on: one sample of a mode that calls a model is not a score to refuse on,
    and a source mode with no ``score()`` has no number to compare against. Both cases
    are recorded with the reason, because "not compared" and "compared and fine" must
    not read alike.

    When ``model_calling`` is True (either the new mode or the source calls a model),
    the comparison is advisory: both scores are recorded but a regression does not
    refuse the edit. Only deterministic modes (no model in either side) produce a hard
    refusal.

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
    has_model = getattr(ctx, "model", None) is not None
    source_has_agents = bool([n for n in source.build().nodes.values() if n.kind == "agent"])
    if not reason and not has_model and source_has_agents:
        reason = f"{revision} calls a model, and one sample of it is not a score"
    if source_has_agents:
        model_calling = True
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

    source_declared = declared_knobs(source)
    frozen_changed, frozen_emptied = _frozen_knob_verdicts(
        source_declared, revised_declared, revised_constructed,
        inputs=_input_knobs(ctx, source))
    overridden = _knob_method_overrides(source, revised_methods)
    if (frozen_changed or overridden) and not allowed:
        said = []
        if frozen_changed:
            said.append(
                f"the revision changed frozen knob(s) {', '.join(frozen_changed)}. "
                "A frozen knob controls speed or infrastructure, not quality. "
                "Do not add, remove or change frozen knobs; keep the source's "
                "knob block in declare() exactly as it is")
        if overridden:
            said.append(
                "the revision overrides the mode's own knob method(s) "
                f"{', '.join(f'{name} (in {owner})' for name, owner in overridden.items())}, "
                f"which {revision} does not: remove the override of "
                f"{', '.join(overridden)}. These methods report and set knob values, so an "
                "override can hide a frozen knob's real value from this check; declare "
                "knobs in declare() and read them with ctx.knob() instead")
        raise (FrozenKnobChanged if frozen_changed else KnobMethodOverridden)(
            ". Also, ".join(said))
    if frozen_emptied:
        from refactory_dsh import hygiene

        hygiene.advise(ctx, [
            f"the revision emptied the default path of input knob(s) "
            f"{', '.join(frozen_emptied)}. Runs must now name this input, and no code may "
            "fall back to a fixed path. Restore it only if the brief relies on the default."])
    regressed = None if allowed else bool(before is not None and after is not None and after < before)
    # Said beside the comparison, not acted on: whether to re-score on equal settings is
    # a separate decision.
    changed = _changed_defaults(source_declared, revised_declared, samples)
    recorded = {
        "revision_of": revision,
        "revision_of_state": state,
        "revision_of_digest": candidate_id(state),
        "before_score": before,
        "after_score": after,
        "regressed": regressed,
        "allow_regression": allowed,
        "model_calling_advisory": model_calling and bool(regressed),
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
            # `.origin.json` changes once, not twice.
            current[registry.SMOKE] = registry.SMOKE_PASSED
        path.write_text(json.dumps(current, indent=2, default=str))
    if regressed and not allowed:
        if model_calling:
            print(
                f"refactory: advisory: the revision scores {after} where {revision} "
                f"scores {before}; one sample of a model-calling mode is not a score "
                f"to refuse on, so the edit stands",
                file=sys.stderr,
            )
        else:
            raise ScoreRegressed(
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
            + (" (advisory: model-calling mode)" if model_calling and regressed else "")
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


def _checked_package(ctx: Any, name: str, view: Path | None) -> str:
    """Where the package a smoke checks is: in ``view`` (`package_check`'s project view)
    when it was loaded from one, else the registered package the run recorded
    (``package_path``), else nowhere (empty)."""
    if view is not None:
        return str(registry.workspace_root(Path(view)) / name)
    return str(ctx.facts.get("package_path") or "")


def _calls_a_model(project: Path, identifier: str) -> bool:
    """Whether the mode ``identifier`` in ``project`` has an agent node; False, warned of,
    when it cannot be loaded (its run then says why it could not run)."""
    from refactory_dsh import registry, target_guard

    try:
        with registry.LOAD_LOCK:
            _package, mode_class = registry.resolve(project, identifier)
            return any(node.kind == "agent" for node in mode_class().build().nodes.values())
    except Exception as exc:  # noqa: BLE001 - said, and the run itself reports the failure
        target_guard.warn(f"could not read {identifier}'s agent nodes, so its run gets no "
                          f"model: {type(exc).__name__}: {exc}")
        return False


def _agent_nodes(name: str, project: Path | None = None, *, strict: bool = False) -> list[str]:
    """The agent nodes of a package's first mode, or an empty list.

    Read from the package rather than from a prompt: "does this mode call a model" is
    a property of its graph. ``project`` is where it is loaded from (`smoke`'s). The load
    and the build hold `registry.LOAD_LOCK`, so a load in another thread cannot evict the
    modules mid-build. A package that will not load or build is the structural check's
    finding (`check_package`): ``strict`` raises it (the package check, whose structure
    already passed, so a failure here is real); otherwise it is warned of, never silent,
    and the answer is an empty list.
    """
    from refactory_dsh import registry, target_guard

    try:
        with registry.LOAD_LOCK:
            package = registry.load(name, project or project_for_nodes())
            mode = package.modes[0]()
            return [node.id for node in mode.build().nodes.values() if node.kind == "agent"]
    except Exception as exc:
        if strict:
            raise ValueError(f"the package's mode could not be loaded to see whether it "
                             f"calls a model: {type(exc).__name__}: {exc}") from exc
        target_guard.warn(f"could not read {name}'s agent nodes, so its runs get no model: "
                          f"{type(exc).__name__}: {exc}")
        return []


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
    from refactory_dsh import empty_input, input_guard, package_check, reach_scan
    dropped = (ctx.read_json("brief.json", {}) or {}).get("dropped_links") or []
    # What the confinement blocked in the check's runs (a call the shield denied, a /tmp
    # write): the fence held, so it is a note here, never a send-back (`reach_scan.scan`).
    fence_held = reach_scan.notes_warning(
        {name: ctx.read_json(name, None) for name in package_check._RECEIPTS.values()})
    if fence_held:
        # A run warning, so the person reads it in the run's ending as well as here.
        from refactory_dsh import target_guard as _guard
        _guard.warn(fence_held)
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
                *filter(None, [fence_held]),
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


# ── review findings ────────────────────────────────────────────────────────
#
# How a post-build reviewer marks and tags its findings, and how the build loop's
# gates (`design_ops`, `verification`) read them back from the review prose.

#: How a review marks a finding it will not pass with.
BLOCKING_MARK = "BLOCKING"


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


def in_old_report(title: str, was: bool) -> bool:
    """Whether the lines under a heading titled ``title`` belong to an earlier report
    appended to this one (``Previous review``, ``Superseded``), given whether the lines
    before it did: a ``Current review`` heading ends one."""
    title = title.strip(" *_`")
    if re.match(r"^(?:current|latest) (?:review|findings|verdict|result|revision)\b", title, re.I):
        return False
    if re.match(r"^(?:previous (?:review|run|attack)|superseded|historical (?:review|findings)|archived review)\b", title, re.I) or re.search(r"\(superseded\)", title, re.I):
        return True
    return was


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
            historical = in_old_report(heading[1], historical)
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
# A reproduced defect blocks at any severity. Only test/docs/style items are
# follow-ups. Non-core findings are still recorded and shown.

#: What every post-build reviewer is told about classifying its blocking findings.
SEVERITY_RULE = (
    "End the first line of each BLOCKING finding with `[core]` when it breaks an ask in "
    "the brief, an acceptance criterion, a correction or constraint the person gave, or "
    "existing behaviour (a regression: name the test or file:line that shows it), and "
    "with `[non-core]` only for missing or weakened tests, docs, refactors and style. "
    "A reproduced failure on an input the brief's words "
    "cover is always `[core]`, however unusual the input. A finding with no tag "
    "counts as core. Non-core findings do not hold the change back; the pull request "
    "lists them as follow-ups."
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


def record_follow_ups(ctx: Any, gate: str, findings: list[str], *,
                      fixed_ids: Sequence[str] = ()) -> None:
    """Record ``gate``'s follow-ups, keyed by id so they survive across rounds.

    Prior items stay unless their id is in *fixed_ids*: an item leaves the PR only
    when a round's judge explicitly marks it fixed.
    """
    recorded = ctx.read_json(FOLLOW_UPS, {}) if ctx.exists(FOLLOW_UPS) else {}
    if not isinstance(recorded, dict):
        recorded = {}
    existing = recorded.get(gate, {})
    if isinstance(existing, list):
        existing = {f"F{i}": item for i, item in enumerate(existing, 1)}
    merged = {k: v for k, v in existing.items() if k not in set(fixed_ids)}
    max_num = max((int(k[1:]) for k in merged if k.startswith("F") and k[1:].isdigit()),
                  default=0)
    seen = set(merged.values())
    for finding in dict.fromkeys(findings):
        if finding not in seen:
            max_num += 1
            merged[f"F{max_num}"] = finding
            seen.add(finding)
    recorded[gate] = merged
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
    result: list[str] = []
    for source, items in recorded.items():
        if isinstance(items, dict):
            result.extend(f"{text} ({source})" for text in items.values())
        elif isinstance(items, list):
            result.extend(f"{text} ({source})" for text in items)
    return result


def prior_follow_ups_text(ctx: Any, gate: str) -> str:
    """The stored follow-ups for *gate*, formatted as ``- id: text`` for the prompt."""
    recorded = ctx.read_json(FOLLOW_UPS, {}) if ctx.exists(FOLLOW_UPS) else {}
    if not isinstance(recorded, dict):
        return ""
    items = recorded.get(gate, {})
    if isinstance(items, list):
        items = {f"F{i}": text for i, text in enumerate(items, 1)}
    if not items:
        return ""
    return "\n".join(f"- {fid}: {text}" for fid, text in items.items())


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
