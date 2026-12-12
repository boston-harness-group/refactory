"""The documents the reviews read are the ones the builder was handed.

The reviewers and the judge read ``design.md``, ``brief.json`` and ``strategy.json`` from
the run directory after the builder's turn. Three questions, each answered by a test:

1. **Can the builder change them?** Where DSH confines it (the default route), neither its
   commands nor its own write tool reach them: DSH's file tools are fenced to the
   builder's clone by the same policy as its shell. Three cases are not fenced: a builder
   the person let run with full access (``REFACTORY_WORKSPACE_SANDBOX=unconfined``), a
   backend that brings its own sandbox, and a run directory under the platform's
   temporary area, which DSH's policy leaves writable to file tools.
2. **Is a change noticed?** The run keeps a digest of each document in its facts when the
   builder is first handed them (`design_ops._hand_off`). After a builder's turn a
   document that differs is a run warning and a finding (``H1``...) the judge must account
   for, on each runtime. Nothing is put back: the reviews read the document as it is.
3. **Is the person's own correction left alone?** Corrections rewrite ``design.md`` between
   rounds, at the approval and after it. That step's own delivery receipt says how it left
   the design, so a correction, however late, is never reported as a change.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

import test_runtime_equivalence as eq
from refactory_dsh import design_ops, judges, nn, repo_change, success_check, workers, workspace
from refactory_dsh.design_ops import (AS_CORRECTED, CORRECTIONS_PICKED, HANDED, handed_changes,
                                      pick_gate_corrections)
from refactory_dsh.paths import REPO_ROOT
from refactory_dsh.steering import Ledger
from tests_support import DESIGN_DOC_ANSWER

HERE = Path(__file__).resolve().parent
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None or not (REPO_ROOT / "node_modules" / ".pnpm").is_dir(),
                                reason="needs Node and the installed workspace (pnpm install)")
ROUTE = {"worker_backend": "dsh", "permission_mode": "skip"}


# ── 1. can the builder change them? ───────────────────────────────────────────

#: DSH's own sandboxed file system (`@deepseek-ai/dsh-fs-sandbox`, what its ``write`` and
#: ``edit`` tools mutate through), asked to write each path under the given policy.
FS_PROBE = r"""
import { readdirSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const [root, requestPath] = process.argv.slice(2)
const request = JSON.parse(readFileSync(requestPath, 'utf8'))
const store = join(root, 'node_modules/.pnpm')
const folder = readdirSync(store).find(name => name.startsWith('@deepseek-ai+dsh-fs-sandbox@'))
const lib = join(store, folder, 'node_modules/@deepseek-ai/dsh-fs-sandbox/lib/index.js')
const { Context, Service } = createRequire(lib)('@deepseek-ai/cordis')
const { SandboxedFileSystem } = await import(pathToFileURL(lib).href)
const policy = request.policy
const ctx = new Context()
class Policy extends Service {
  defaultMode = policy.mode
  constructor(c) { super(c, 'sandboxPolicy') }
  resolve() { return policy }
}
await ctx.plugin(Policy)
const fs = new SandboxedFileSystem(ctx, SandboxedFileSystem.Config({ cwd: policy.workspaceRoot }))
const results = {}
for (const path of request.paths) {
  try {
    await fs.writeText(await fs.resolve(path), request.content)
    results[path] = 'written'
  } catch (error) {
    results[path] = `${error.code ?? error.name}: ${error.message}`
  }
}
console.log(JSON.stringify(results))
"""
APPROVED, CHANGED = "as the person approved it\n", "as the builder would rather have it\n"


def _policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return next(row["config"] for row in rows if row["id"] == "sandbox-policy")


def _a_run(base: Path) -> tuple[Path, Path]:
    """A run directory with the three documents, and the builder's clone inside it, where
    `workspace` keeps a node's workspace."""
    run = base / "run"
    clone = run / workspace.ROOT / "emit" / "clone"
    clone.mkdir(parents=True)
    for name in HANDED:
        (run / name).write_text(APPROVED)
    return run, clone


@pytest.fixture
def outside_temp():
    """A folder outside the platform's temporary area, which DSH's ``workspace-write``
    policy leaves writable (``/tmp`` and ``os.tmpdir()``): pytest's own is inside it."""
    for parent in (Path("/var/tmp"), Path("/dev/shm")):
        temp = Path(tempfile.gettempdir()).resolve()
        if parent.is_dir() and not parent.resolve().is_relative_to(temp) \
                and not parent.resolve().is_relative_to("/tmp"):
            try:
                made = Path(tempfile.mkdtemp(prefix="refactory-approved-design-", dir=parent))
            except OSError:
                continue
            try:
                yield made
            finally:
                shutil.rmtree(made, ignore_errors=True)
            return
    pytest.skip("needs a writable folder outside the temporary area")


def _write_tool(tmp_path: Path, policy: dict[str, Any], paths: list[Path]) -> dict[str, str]:
    probe = tmp_path / "fs_probe.mjs"
    probe.write_text(FS_PROBE)
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"policy": policy, "paths": [str(path) for path in paths],
                                   "content": CHANGED}))
    done = subprocess.run([str(NODE), str(probe), str(REPO_ROOT), str(request)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@needs_node
def test_a_confined_builders_own_write_tool_cannot_change_the_run_documents(tmp_path, outside_temp):
    """The policy row refactory writes for a workspace node it can confine is DSH's
    ``workspace-write`` rooted at the clone (`workers.permission_patch`). Through DSH's own
    sandboxed file system, which its ``write`` and ``edit`` tools go through, a write to
    each of the run's documents is refused, and one inside the clone lands."""
    run, clone = _a_run(outside_temp)
    policy = _policy(workers.permission_patch(ROUTE, workspace_root=clone))
    assert policy == {"mode": "workspace-write", "workspaceRoot": str(clone)}
    wrote = _write_tool(tmp_path, policy, [*(run / name for name in HANDED), clone / "ops.py"])
    for name in HANDED:
        assert wrote[str(run / name)].startswith("FS_SANDBOX_DENIED"), wrote
        assert (run / name).read_text() == APPROVED
    assert wrote[str(clone / "ops.py")] == "written" and (clone / "ops.py").read_text() == CHANGED


@needs_node
def test_a_confined_builders_commands_cannot_change_them_either(tmp_path, outside_temp):
    """The same policy through DSH's local sandbox provider (its own runner chain:
    bubblewrap, else Landlock), as a builder's shell command is confined: a redirect into
    each document fails and leaves it as it was; one inside the clone lands."""
    if not workspace.confinement(ROUTE)[0]:
        pytest.skip("needs bubblewrap or DSH's Landlock launcher")
    run, clone = _a_run(outside_temp)
    commands = [f"printf changed > {run / name}" for name in HANDED] + ["printf changed > ops.py"]
    request = tmp_path / "request.json"
    request.write_text(json.dumps({"run": str(clone), "commands": commands, "env": {}}))
    done = subprocess.run([str(NODE), str(HERE / "run_fence_test.mjs"), str(REPO_ROOT),
                           str(request), "provider"], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    results = json.loads(done.stdout.strip().splitlines()[-1])["results"]
    for name, result in zip(HANDED, results):
        assert result["status"] != 0, result
        assert (run / name).read_text() == APPROVED
    assert results[-1]["status"] == 0 and (clone / "ops.py").read_text() == "changed"


@needs_node
def test_where_the_builder_is_not_fenced_from_them(tmp_path, outside_temp, monkeypatch):
    """The cases the detection below is for. A builder the person let run with full
    access gets no fence at all; a backend with its own sandbox is not refactory's to
    confine; and DSH's ``workspace-write`` leaves the temporary area writable to its file
    tools, so a run directory kept there is within the confined builder's reach."""
    run, clone = _a_run(outside_temp)
    # Full access: what a workspace node gets where nothing confines it and the person
    # opted in, since `workspace.prepare` otherwise refuses to run it.
    assert workspace.confinement({"worker_backend": "codex"})[0] == ""
    monkeypatch.setenv(*workspace.UNCONFINED_OPT_IN)
    assert workspace.confinement(ROUTE)[0] == ""
    open_policy = {**_policy(workers.permission_patch(ROUTE)), "workspaceRoot": str(clone)}
    assert open_policy["mode"] == "danger-full-access"
    wrote = _write_tool(tmp_path, open_policy, [run / "design.md"])
    assert wrote[str(run / "design.md")] == "written" and (run / "design.md").read_text() == CHANGED
    # Confined, with the run under the temporary area (as pytest's own folders usually are).
    in_temp = Path(tempfile.mkdtemp(prefix="refactory-approved-design-"))
    try:
        temp_run, temp_clone = _a_run(in_temp)
        fenced = _policy(workers.permission_patch(ROUTE, workspace_root=temp_clone))
        assert fenced["mode"] == "workspace-write"
        wrote = _write_tool(tmp_path, fenced, [temp_run / "design.md"])
        assert wrote[str(temp_run / "design.md")] == "written", wrote
    finally:
        shutil.rmtree(in_temp, ignore_errors=True)


# ── 2. a change is noticed: the record, the warning and the finding ───────────

BRIEF = {"name": "tool", "brief": "Change tool.py to VERSION 2.", "check": "true"}


def _handed(tmp_path: Path, *corrections: str, plan: dict[str, Any] | None = None) -> nn.RunContext:
    """A run at the approval, its documents written, and the builder handed them
    (`pick_gate_corrections`, the step every round's builder is reached through)."""
    run = tmp_path / "run"
    run.mkdir()
    (run / "design.md").write_text(DESIGN_DOC_ANSWER)
    (run / "brief.json").write_text(json.dumps(BRIEF, indent=2) + "\n")
    (run / "strategy.json").write_text(json.dumps(plan or {"strategy": "one plan"}) + "\n")
    (run / "delivery.md").write_text("delivery\n")
    ledger = Ledger.seed(run, BRIEF["brief"])
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    entry = ledger.verdict("gate_strategy", "proceed")
    for text in corrections:
        ledger.note("correction", text)
    ledger.take_verdict("gate_strategy", entry["scope"], ["proceed", "reloop"])
    ctx = nn.RunContext(run)
    assert pick_gate_corrections(ctx) == ("proceed" if corrections else "skip")
    return ctx


def _change(run: Path, name: str) -> None:
    if name == "brief.json":
        (run / name).write_text(json.dumps({**BRIEF, "brief": "Leave tool.py as it is."}))
    else:
        (run / name).write_text((run / name).read_text() + "\nThe builder's own addition.\n")


def _materialise(ctx: nn.RunContext, monkeypatch, capsys) -> str:
    """What `design_materialise` warns, with the emission itself stubbed out."""
    monkeypatch.setattr(repo_change, "materialise", lambda ctx: {})
    capsys.readouterr()
    design_ops.design_materialise(ctx)
    return capsys.readouterr().err


def test_the_hand_off_is_recorded_in_the_runs_facts_and_nothing_is_said_while_they_stand(
        tmp_path, monkeypatch, capsys):
    ctx = _handed(tmp_path)
    handed = json.loads(ctx.facts[CORRECTIONS_PICKED])["handed"]
    assert sorted(handed) == sorted(HANDED) and all(len(value) == 64 for value in handed.values())
    # In the facts, not in a file beside the documents.
    beside = [path.name for path in Path(ctx.workdir).iterdir() if path.is_file()
              and any(value in path.read_text(errors="replace") for value in handed.values())]
    assert beside == []
    assert handed_changes(ctx) == []
    assert "run warning" not in _materialise(ctx, monkeypatch, capsys)
    assert not [item for item in design_ops.design_findings(ctx) if item["id"].startswith("H")]


@pytest.mark.parametrize("name", HANDED)
def test_a_document_changed_during_the_builders_turn_is_a_warning_and_a_finding_to_account_for(
        tmp_path, monkeypatch, capsys, name):
    """Mutations: make `handed_changes` return nothing → the finding and the warning go;
    drop the warning from `design_materialise` → the warning goes. Each fails here."""
    ctx = _handed(tmp_path)
    _change(Path(ctx.workdir), name)
    changed = (Path(ctx.workdir) / name).read_text()
    assert handed_changes(ctx) == [name]
    # The run says so when the builder's turn ends ...
    warned = _materialise(ctx, monkeypatch, capsys)
    assert ("refactory: run warning: changed in the run directory while the builder worked, "
            f"with no step of the run changing it: {name}.") in warned
    # ... and the round has a finding for it, whatever a review wrote ...
    [finding] = [item for item in design_ops.design_findings(ctx) if item["id"].startswith("H")]
    assert finding["id"] == "H1" and finding["text"].startswith(f"BLOCKING: {name}: ")
    assert [item["id"] for item in design_ops._round_findings(ctx)] == ["H1"]
    # ... which a judge's silence does not pass, and a reading alone does not set aside.
    silent = judges.parse(json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [],
                                      "dismissed": []}), judges.OVERWATCH_VERDICTS)
    assert [item["id"] for item in design_ops._unaccounted(ctx, silent)] == ["H1"]
    read = judges.parse(json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [], "dismissed": [
        {"source": "run", "finding_id": "H1", "finding": name, "why": "looks fine"}]}),
        judges.OVERWATCH_VERDICTS)
    assert [item["id"] for item in design_ops._unaccounted(ctx, read)] == ["H1"]
    checked = judges.parse(json.dumps({"verdict": "pass", "must_fix": [], "follow_ups": [], "dismissed": [
        {"source": "run", "finding_id": "H1", "finding": name, "why": "the same asks",
         "rerun": "compared it with the brief the person gave: no ask differs"}]}),
        judges.OVERWATCH_VERDICTS)
    assert design_ops._unaccounted(ctx, checked) == []
    # Nothing is put back: the document stays as the reviews read it.
    assert (Path(ctx.workdir) / name).read_text() == changed


def test_a_change_stays_reported_in_later_rounds(tmp_path):
    """A send-back goes through `pick_gate_corrections` again: it keeps the first record,
    so a changed document is not taken as the new baseline."""
    ctx = _handed(tmp_path)
    _change(Path(ctx.workdir), "design.md")
    assert pick_gate_corrections(ctx) == "skip"
    assert handed_changes(ctx) == ["design.md"]


def test_the_runs_own_rewrite_of_the_brief_is_not_a_change(tmp_path):
    """The run derives the brief's success fields from the design (else the plan) and
    writes the brief again while it builds and checks (`success_check.adopt`, in the
    success author's start and in every package check). That is the run's own step: the
    brief is compared as data, without those fields. An ask that differs still is a change."""
    ctx = _handed(tmp_path, plan={"strategy": "one plan",
                                  "output": {"kind": "report", "success": "it counts"}})
    run = Path(ctx.workdir)
    before = (run / "brief.json").read_text()
    assert success_check.adopt(run).kind == "report"
    adopted = json.loads((run / "brief.json").read_text())
    assert (run / "brief.json").read_text() != before
    # Exactly the fields the comparison leaves out: one more would be reported as a change.
    assert set(adopted) - set(BRIEF) == set(design_ops._DERIVED_BRIEF_FIELDS)
    assert handed_changes(ctx) == []
    (run / "brief.json").write_text(json.dumps({**adopted, "brief": "Leave tool.py as it is."}))
    assert handed_changes(ctx) == ["brief.json"]


def test_a_design_approved_again_is_handed_again(tmp_path):
    ctx = _handed(tmp_path)
    run = Path(ctx.workdir)
    first = json.loads(ctx.facts[CORRECTIONS_PICKED])
    (run / "design.md").write_text(DESIGN_DOC_ANSWER + "\nRedone at the person's word.\n")
    ledger = Ledger(run)
    ledger.visit("gate_strategy", ["design.md", "delivery.md"])
    entry = ledger.verdict("gate_strategy", "proceed")
    ledger.take_verdict("gate_strategy", entry["scope"], ["proceed", "reloop"])
    assert pick_gate_corrections(ctx) == "skip"
    second = json.loads(ctx.facts[CORRECTIONS_PICKED])
    assert second["approval"] != first["approval"]
    assert second["handed"]["design.md"] != first["handed"]["design.md"]
    assert handed_changes(ctx) == []


# ── 3. the person's corrections are left alone ────────────────────────────────

def _delivered(run: Path, text: str) -> None:
    """``apply_corrections`` rewrote design.md and delivered it: its receipt says how."""
    from refactory_dsh import agent_delivery

    (run / "design.md").write_text(text)
    folder = run / agent_delivery.ROOT / f"apply-{time.monotonic_ns()}"
    folder.mkdir(parents=True)
    (folder / "receipt.json").write_text(json.dumps({
        "node": AS_CORRECTED, "started": time.time(),
        "artifacts": {"design.md": agent_delivery._fingerprint(run, "design.md")}}))


def test_a_correction_at_the_approval_and_one_given_late_are_not_changes(tmp_path):
    """The design is as ``apply_corrections`` delivers it, each time it does: at the
    approval, and for a correction the person gives after the builder was first handed
    the design. A change after either is still one.

    Mutation: stop `_hand_off` marking design.md as corrected → the person's own
    correction is reported as a change, and this fails."""
    ctx = _handed(tmp_path, "use websockets")
    run = Path(ctx.workdir)
    assert json.loads(ctx.facts[CORRECTIONS_PICKED])["handed"]["design.md"] == AS_CORRECTED
    _delivered(run, DESIGN_DOC_ANSWER + "\n## Corrections at approval\n\n- use websockets\n")
    assert handed_changes(ctx) == []
    assert pick_gate_corrections(ctx) == "skip" and handed_changes(ctx) == []
    Ledger(run).note("correction", "log every reconnect")
    assert pick_gate_corrections(ctx) == "proceed"
    _delivered(run, (run / "design.md").read_text() + "- log every reconnect\n")
    assert handed_changes(ctx) == []
    _change(run, "design.md")
    assert handed_changes(ctx) == ["design.md"]


def test_a_late_correction_to_a_design_approved_without_one_is_not_a_change(tmp_path):
    ctx = _handed(tmp_path)
    run = Path(ctx.workdir)
    assert json.loads(ctx.facts[CORRECTIONS_PICKED])["handed"]["design.md"] != AS_CORRECTED
    Ledger(run).note("correction", "log every reconnect")
    assert pick_gate_corrections(ctx) == "proceed"
    _delivered(run, DESIGN_DOC_ANSWER + "\n## Corrections at approval\n\n- log every reconnect\n")
    assert handed_changes(ctx) == []
    # The brief and the plan keep the record they had: corrections rewrite the design only.
    _change(run, "strategy.json")
    assert handed_changes(ctx) == ["strategy.json"]


# ── on each runtime's real entry point ────────────────────────────────────────

LATE = "Also give tool.py a DOC constant."
CORRECTED_ONCE = eq.SCRIPT["apply_corrections"][0]
CORRECTED_TWICE = CORRECTED_ONCE.replace("with a NAME constant", "with a NAME and a DOC constant")
assert CORRECTED_TWICE != CORRECTED_ONCE
PIN = "import tool\n\n\ndef test_pin():\n    assert tool.VERSION == 2\n    assert tool.NAME == 'tool'\n"
#: The builder rewrites the approved design and the brief in the run directory during its
#: turn, as one with full access could.
REWRITTEN_DESIGN = CORRECTED_ONCE + "\nThe NAME constant is optional.\n"
REWRITTEN_BRIEF = json.dumps({"name": eq.NAME, "brief": "Change tool.py to any VERSION.",
                              "check": eq.CHECK})
SCRIPTS: dict[str, dict[str, list[Any]]] = {
    # The person corrects the design at the approval and again while the reviews run: the
    # second build is of the design as corrected twice.
    "corrected": {
        "apply_corrections": [CORRECTED_ONCE, CORRECTED_TWICE],
        "emit": [*eq.SCRIPT["emit"],
                 eq._files({"tool.py": "VERSION = 2\nNAME = 'tool'\nDOC = 'a tool'\n"})],
        "qa_director": [{**eq.SCRIPT["qa_director"][0], "hold_s": 20},
                        eq.SCRIPT["qa_director"][0]],
    },
    # Filled in per world (`_script`): the builder's first turn also writes the two
    # documents in the run directory, by their absolute paths.
    "rewritten": {},
}
RUNTIMES = ("walker", "spine")
#: No repair round: a judge that leaves a finding unaccounted for ends the run in a draft.
ONE_ROUND = ["--knob", "fix_rounds=0"]


def _script(scenario: str, run: Path) -> dict[str, list[Any]]:
    if scenario != "rewritten":
        return {**eq.SCRIPT, **SCRIPTS[scenario]}
    rewrite = {str(run / "design.md"): REWRITTEN_DESIGN, str(run / "brief.json"): REWRITTEN_BRIEF}
    return {**eq.SCRIPT, "emit": [{"text": eq.SCRIPT["emit"][0], "files": rewrite},
                                  eq.SCRIPT["emit"][1]]}


def _reviewing(world: eq.World) -> bool:
    log = world.dsh / "calls.jsonl"
    return log.exists() and '"node": "qa_director"' in log.read_text()


def _drive(world: eq.World, runtime: str, scenario: str) -> None:
    """The run through its runtime's own entry point; in ``corrected`` the person gives
    the late correction once the first build's reviews have started."""
    flags = ["--name", eq.NAME, "--check", eq.CHECK, "--target", str(world.base / "app"),
             "--workdir", str(world.run), "--omit-steering",
             *(ONE_ROUND if scenario == "rewritten" else [])]
    if runtime == "walker":
        first = world.call([eq.PYTHON, "-m", "refactory_dsh.design", "--brief", eq.BRIEF, *flags])
        assert first.returncode == 2 and "gate_strategy" in first.stderr, first.stderr[-3000:]
        eq._steer(world)
        argv = [eq.PYTHON, "-m", "refactory_dsh.design", "--resume", str(world.run)]
    else:
        argv = [eq.REFACTORY, "run", eq.BRIEF, "--headless", *flags]
    started = subprocess.Popen(argv, env=world.env, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True)
    try:
        if scenario == "corrected":
            deadline = time.monotonic() + 600
            while not _reviewing(world):
                assert started.poll() is None and time.monotonic() < deadline, "no review started"
                time.sleep(0.3)
            said = world.call([eq.PYTHON, "-m", "refactory_dsh.console", "steer", "--run",
                               str(world.run), "--kind", "correction", "--note", LATE])
            assert said.returncode == 0, said.stderr[-3000:]
        out, err = started.communicate(timeout=1200)
    finally:
        if started.poll() is None:
            started.kill()
    with (world.base / "commands.log").open("a") as log:
        log.write(f"$ {' '.join(argv)}\nexit {started.returncode}\n{out[-4000:]}\n{err[-8000:]}\n")
    assert started.returncode == eq._finished_exit(world.run), err[-5000:]


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory, _real_gh_shim: tuple[Path, Path]
           ) -> dict[tuple[str, str], eq.World]:
    if eq.NODE is None or not Path(eq.REFACTORY).exists() or not (
            REPO_ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists():
        pytest.skip("the spine owner needs Node, the installed workspace and the venv")
    root = tmp_path_factory.mktemp("approved-design")
    card = [{"selected": "proceed", "custom": eq.CORRECTION}]
    made = {}
    for scenario in SCRIPTS:
        for runtime in RUNTIMES:
            world = eq._world(root / f"{scenario}-{runtime}", _real_gh_shim[0],
                              card if runtime == "spine" else [])
            (world.dsh / "scenario.json").write_text(json.dumps(_script(scenario, world.run)))
            made[scenario, runtime] = world
    with ThreadPoolExecutor(max_workers=len(made)) as pool:
        futures = {key: pool.submit(_drive, world, key[1], key[0]) for key, world in made.items()}
    failures = []
    for key, future in futures.items():
        try:
            future.result()
        except BaseException as error:  # noqa: BLE001 - every run's failure is reported
            log = made[key].base / "commands.log"
            failures.append(f"{key}: {error}\n{log.read_text()[-6000:] if log.exists() else ''}")
    if failures:
        pytest.fail("\n\n".join(failures), pytrace=False)
    return made


def _facts(world: eq.World, runtime: str) -> dict[str, Any]:
    if runtime == "walker":
        return json.loads((world.run / ".refactory/progress.json").read_text())["facts"]
    return json.loads((world.run / "facts.json").read_text())


def _calls(world: eq.World, node: str) -> list[dict[str, Any]]:
    return [call for call in map(json.loads, (world.dsh / "calls.jsonl").read_text().splitlines())
            if call["node"] == node]


def _warnings(world: eq.World) -> str:
    from refactory_dsh import interactive

    return interactive.run_warnings(world.run)


def _pull(world: eq.World) -> dict[str, Any]:
    return json.loads((world.github / f"{eq.SLUG}.pulls.json").read_text())[-1]


@pytest.mark.slow
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_corrections_at_the_approval_and_late_reach_the_builder_and_are_no_change(worlds, runtime):
    """On each runtime: the design is corrected at the approval and again after the first
    build; both builds, their reviews and the judge go through with no warning and no
    finding about the documents, and the pull request is opened ready."""
    world = worlds["corrected", runtime]
    applied = _calls(world, "apply_corrections")
    assert len(applied) == 2 and LATE in applied[1]["prompt"] and LATE not in applied[0]["prompt"]
    builds = _calls(world, "emit")
    assert builds[-1]["available_design"] == CORRECTED_TWICE
    assert (world.run / "design.md").read_text() == CORRECTED_TWICE
    assert "with no step of the run changing it" not in _warnings(world), _warnings(world)
    judged = _calls(world, "overwatch")
    assert judged and not any("H1" in call["prompt"] for call in judged)
    found = json.loads((world.run / design_ops.FINDINGS_FILE).read_text())
    assert not [item for item in found if item["id"].startswith("H")], found
    facts = _facts(world, runtime)
    assert json.loads(facts[CORRECTIONS_PICKED])["handed"]["design.md"] == AS_CORRECTED
    ctx = nn.RunContext(world.run, facts=facts)
    assert handed_changes(ctx) == []
    assert _pull(world)["draft"] is False
    # The record is live on this very run: a change now would be one.
    kept = (world.run / "design.md").read_text()
    try:
        (world.run / "design.md").write_text(kept + "\nA change no step made.\n")
        assert handed_changes(ctx) == ["design.md"]
    finally:
        (world.run / "design.md").write_text(kept)


@pytest.mark.slow
@pytest.mark.parametrize("runtime", RUNTIMES)
def test_a_builder_that_rewrites_the_design_and_the_brief_is_reported_and_held(worlds, runtime):
    """On each runtime: the builder rewrites design.md and brief.json in the run directory
    during its turn. The run warns; the round's findings name both, and the judge is asked
    to account for them; its verdict does not, so it is asked again and then the change is
    held back: a draft pull request that lists them. The reviewers were shown the
    documents as rewritten, and nothing was put back.

    Mutation: make `handed_changes` return nothing → no warning, no finding, and the
    change passes: this fails."""
    world = worlds["rewritten", runtime]
    warned = _warnings(world)
    assert "with no step of the run changing it: design.md, brief.json." in warned, warned
    found = {item["id"]: item["text"] for item in
             json.loads((world.run / design_ops.FINDINGS_FILE).read_text())}
    assert found["H1"].startswith("BLOCKING: design.md: ") and \
        found["H2"].startswith("BLOCKING: brief.json: "), found
    judged = _calls(world, "overwatch")
    assert len(judged) == 2, [call["visit"] for call in judged]
    assert "left findings unaccounted for" in judged[1]["prompt"]
    assert "- H1: BLOCKING: design.md" in judged[1]["prompt"]
    assert "- H2: BLOCKING: brief.json" in judged[1]["prompt"]
    gate = (world.run / "reviews/overwatch-gate.txt").read_text()
    assert "design.md: this document changed after the builder was handed it" in gate, gate
    pull = _pull(world)
    assert pull["draft"] is True
    assert "this document changed after the builder was handed it" in pull["body"], pull["body"][-3000:]
    # Detected and reported, not restored.
    assert (world.run / "design.md").read_text() == REWRITTEN_DESIGN
