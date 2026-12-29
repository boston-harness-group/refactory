"""`scripts/clean_run.py` and `scripts/clean_run_check.py`: one whole outer-loop run, clean.

A counted dry run with a scripted model: both arms, two rounds, killed and resumed in
every phase; the test command; a void for a changed submitted file and for a leak; every
rule of the check against a deliberate leak; two runs at once; and the memory the next
round's proposer gets of a round's tuned results.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from refactory_dsh import cli, profiles

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import clean_run  # noqa: E402
import clean_run_check  # noqa: E402

CODE_PROBLEMS = clean_run_check.code_problems
ENV_DIGESTED, ENV_NAMED, ENV_PLACES = clean_run.ENV_DIGESTED, clean_run.ENV_NAMED, clean_run.ENV_PLACES

PKG_INIT = '''from __future__ import annotations
from refactory_dsh.nn import Package
from .mode import Dry
PACKAGE = Package(name='dry_pack', description='', modes=(Dry,), ops=('refactory_packages.dry_pack.ops',))
'''
PKG_OPS = '''from __future__ import annotations
def prep(ctx):
    item = ctx.read_json("current_item.json", {}) or {}
    return {"question": str(item.get("id"))}
def finish(ctx):
    return {"done": True}
'''
PKG_MODE = '''from __future__ import annotations
from refactory_dsh import nn
from refactory_dsh import task as task_module
TASK_REF = "dry_pack_task"
ITEMS = [f"t{i}" for i in range(1, 7)] + [f"v{i}" for i in range(1, 5)] + [f"x{i}" for i in range(1, 4)]
class DryTask(task_module.Task):
    name = TASK_REF
    metrics = {"score": nn.Metric("1 when the answer names the item as right, else 0", "maximize")}
    def instances(self, *, part=None, seed=None):
        return [task_module.TaskInstance(id=item) for item in ITEMS]
    def verify(self, instance, workspace, *, part=None, seed=None):
        answer = workspace / "answer.txt"
        passed = f"OK:{instance.id}" in (answer.read_text() if answer.exists() else "")
        return task_module.VerifyResult(passed=passed, score=1.0 if passed else 0.0)
task_module.register_task(TASK_REF, DryTask)
class Dry(nn.Mode):
    name = "dry"
    @classmethod
    def declare(cls):
        return {"solve__task": nn.Knob("Item {{question}}", "str", description="the solve step's prompt"),
                "solve__system_prompt": nn.Knob("You answer items.", "str", description="the solve step's system prompt")}
    def build(self):
        graph = nn.Graph()
        graph.add(nn.Node("data", "data", subgraph_entry="prep", subgraph_exit="solve",
                          task_ref=TASK_REF, writes=("current_item.json",), produces=("item_scores",)))
        graph.add(nn.Node("prep", "op", call="refactory_packages.dry_pack.ops:prep", reads=("current_item.json",), produces=("question",)))
        graph.add(nn.Node("solve", "agent", prompt_template="Item {{question}}",
                          system_prompt_template="You answer items.", writes=("answer.txt",), tool_policy="none",
                          knobs=("solve__task", "solve__system_prompt"),
                          field_bindings=(("prompt_template", "solve__task"), ("system_prompt_template", "solve__system_prompt"))))
        graph.add(nn.Node("finish", "op", call="refactory_packages.dry_pack.ops:finish", produces=("done",)))
        graph.connect("prep", "solve"); graph.connect("data", "finish")
        return graph
    def score(self, run):
        scores = [e["score"] for e in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0
'''
PARTS = {"train": [f"t{i}" for i in range(1, 7)], "val": [f"v{i}" for i in range(1, 5)],
         "test": [f"x{i}" for i in range(1, 4)]}


class Killed(BaseException):
    """The process was killed here."""


class Model:
    """A scripted model. A pipeline's `solve` step answers an item right when its system
    prompt names the item's number (``fix:c<n>``, what a tuning proposal appends) or when
    a checker sent it back (``REDO``). A structure request gets, in turn, a checker on
    `solve` and two steps that change nothing, each under an id the request does not
    hold. A tuning request gets the fix of the first items; how many depends on the
    search's seed, so searches that differ in nothing else find different winners."""

    requests: list[str] = []
    analyst_calls: list[str] = []
    die_in: int | None = None
    seed = 0
    blind = False  # every answer is wrong, whatever the pipeline (a bad draw of a scoring)
    help_all: int | None = None  # every tuning search finds this many fixes, whatever its seed
    #: "nothing": each session ends with no change; "fault": is cut off; "first nothing":
    #: the first agentic session of a search ends with no change.
    proposer_ends = None
    idle_checker = False         # a checker never sends back: a change that changes nothing
    tuned_knob = "solve__system_prompt"

    @classmethod
    def fixes(cls) -> int:
        if cls.help_all is not None:
            return cls.help_all
        return 4 - cls.seed % 4 if (cls.seed // 10000) % 2 == 0 else 1 + cls.seed % 4

    def __init__(self, **kw):
        self.kw, self.node = kw, None

    def for_node(self, node_id, role=None):
        view = object.__new__(Model)
        view.__dict__ = {**self.__dict__, "node": node_id}
        return view

    def with_tool_policy(self, policy):
        return self

    def with_wall(self, wall):
        return self

    def with_budget(self, budget):
        return self

    def context(self):
        return {}

    def route(self):
        return {"worker_backend": "dsh", "provider": "fake", "model": "m"}

    def complete(self, prompt, *, system="", **more):
        from test_analysts import ANALYST_SYSTEMS, MERGE_SYSTEMS, Client

        if system in ANALYST_SYSTEMS + MERGE_SYSTEMS:  # the analyst stage (`--analysts`)
            Model.analyst_calls.append(prompt)
            return Client().complete(prompt, system=system)
        if Model.die_in is not None:
            Model.die_in -= 1
            if Model.die_in <= 0:
                Model.die_in = None
                raise Killed()
        if prompt.startswith("# Improve a pipeline"):
            # A session of the agentic proposer. It submits the structure change that
            # comes after those of the sessions that ended before it in this search;
            # under "first nothing" the first one ends without a submission.
            ended = sum(1 for folder in Path(more["workdir"]).parent.iterdir()
                        if (folder / "session.json").is_file())
            if Model.proposer_ends == "first nothing" and ended == 0:
                return "nothing found"
            taken = "".join(f"`{name}{n}`" for n in range(1, 50) for name in ("check", "look", "spare")
                            if f'"{name}{n}"' in (Path(more["cwd"]) / "pipeline" / "state.json").read_text())
            edit = self.structure(taken)
            for _ in range(ended - (Model.proposer_ends == "first nothing")):
                taken += f"`{edit['id']}`"
                edit = self.structure(taken)
            (Path(more["cwd"]) / "submission.json").write_text(json.dumps(
                {"edits": [edit], "rationale": "scripted"}))
            return "submitted"
        if prompt.startswith("# Update request"):
            if re.search(r"^- `insert` \(", prompt, re.M):
                if Model.proposer_ends == "nothing":
                    from refactory_dsh.optim.agentic import NothingSubmitted

                    raise NothingSubmitted("the session ended and it submitted no change")
                if Model.proposer_ends == "fault":
                    raise RuntimeError("model completion failed on the wire")
                Model.requests.append(prompt)
                return json.dumps({"diagnosis": "d", "proposals": [
                    {"edit": self.structure(prompt), "rationale": "r", "prediction": "p"}]})
            fix = "".join(f" fix:c{n}" for n in range(1, Model.fixes() + 1))
            return json.dumps({"diagnosis": "d", "proposals": [{"edit": {
                "op": "set_knob", "name": self.tuned_knob,
                "patch": [{"kind": "append", "content": fix}]},
                "rationale": "r", "prediction": "p"}]})
        if str(self.node or "").startswith("check"):
            return ("reloop\nREDO" if "WRONG:" in prompt and "REDO" not in prompt
                    and not Model.idle_checker else "proceed\nfine")
        item = re.search(r"Item ([a-z])(\d+)", prompt)
        if not item:
            return "seen"
        right = (f"fix:c{item.group(2)}" in (system or "") or "REDO" in prompt) and not Model.blind
        return ("OK:" if right else "WRONG:") + item.group(1) + item.group(2)

    @staticmethod
    def structure(prompt):
        for n in range(1, 50):
            for name, edit in ((f"check{n}", {"op": "loop", "step": "solve", "judge": "agent",
                                              "text": "Is the answer right?"}),
                               (f"look{n}", {"op": "insert", "after": "prep", "kind": "agent",
                                             "text": "Look at {{question}}"}),
                               (f"spare{n}", {"op": "fallback", "step": "solve", "kind": "agent",
                                              "text": "Item {{question}} again"})):
                if f"`{name}`" not in prompt and f'id="{name}"' not in prompt:
                    return {**edit, "id": name}
        raise AssertionError("no free step id")


class Harness:
    """Runs the driver's commands in this process, logs them, and kills where told."""

    def __init__(self):
        self.log: list[list[str]] = []
        self.kills: list[tuple[str, object, str]] = []
        self.fired: list[str] = []
        self.after = None
        #: The driver runs branches side by side; here each command has the process (its
        #: environment, its working folder, the scripted model) to itself.
        self.one, self.turn = threading.RLock(), threading.Lock()
        self.started: list[list[str]] = []
        self.in_flight = self.most = 0  # commands the driver has out at once, and the most

    def count(self, *words):
        return sum(1 for args in self.log if all(word in args for word in words))

    def __call__(self, args, env, cwd):
        with self.turn:
            self.started.append(list(args))
            self.in_flight += 1
            self.most = max(self.most, self.in_flight)
        try:
            with self.one:
                return self.command(list(args), env, cwd)
        finally:
            with self.turn:
                self.in_flight -= 1

    def command(self, args, env, cwd):
        # Every matcher sees every command (some count them); the first that matches fires.
        for kill in [kill for kill in list(self.kills) if kill[1](args)][:1]:
            name, match, how = kill
            self.kills.remove(kill)
            self.fired.append(name)
            if how == "before":
                raise Killed()
            if how == "cut off":  # an adoption that wrote part of its folder
                target = Path(cwd) / ".factory" / "packages" / args[args.index("--as") + 1]
                target.mkdir(parents=True)
                (target / "mode.py").write_text("half")
                raise Killed()
            if how == "barely begun":  # a search killed before its first candidate
                run = Path(args[args.index("--runs-root") + 1])
                (run / "journal.jsonl").write_text(json.dumps({"event": "start"}) + "\n")
                raise Killed()
            if how == "during":
                Model.die_in = 3
            elif how == "after":
                self.run(args, env, cwd)
                raise Killed()
        out = self.run(args, env, cwd)
        if self.after:
            self.after(args)
        return out

    def run(self, args, env, cwd):
        self.log.append(args)
        if "--seed" in args:
            Model.seed = int(args[args.index("--seed") + 1])
        # A command is a process of its own: it loads its project's packages itself (each
        # adopted copy registers the package's Task under the one name).
        for name in [name for name, module in sys.modules.items()
                     if "/.factory/packages/" in str(getattr(module, "__file__", None) or "")]:
            del sys.modules[name]
        old, here = dict(os.environ), os.getcwd()
        os.environ.clear()
        os.environ.update(env)
        os.chdir(cwd)
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = cli.main(args)
        finally:
            Model.die_in = None
            os.environ.clear()
            os.environ.update(old)
            os.chdir(here)
        if code:
            raise SystemExit(f"refactory {args[:2]} failed: {err.getvalue()[-1500:]}")
        return out.getvalue()


def source(folder: Path) -> Path:
    """A project outside every run: the original package, the parts, the base profile."""
    package = folder / "dry_pack"
    package.mkdir(parents=True)
    for name, text in (("__init__.py", PKG_INIT), ("ops.py", PKG_OPS), ("mode.py", PKG_MODE)):
        (package / name).write_text(text)
    (folder / "parts.json").write_text(json.dumps(PARTS))
    profiles.save(folder, "base", {"settings": {
        "optimizer": "autoresearch", "holdout": 0.0, "batch_size": 2, "provider": "fake",
        "model": "m", "parts_manifest": str(folder / "parts.json"),
        "provider_config": {"fake": {"baseUrl": "http://proxy.internal:8082/v1"}}}})
    return folder


def patched(patch: pytest.MonkeyPatch) -> None:
    import refactory_dsh.model as model_module

    patch.setattr(model_module, "DshModelClient", Model)
    # The checkout under test has uncommitted work; `code_problems` has its own test.
    patch.setattr(clean_run_check, "code_problems", lambda checkout, commit: [])
    # Each test here has its own DSH home (conftest); `test_settings_are_frozen` puts
    # the comparison with the frozen environment back.
    patch.setattr(clean_run, "ENV_DIGESTED", ())
    patch.setattr(clean_run, "ENV_NAMED", ("NO_SUCH_PREFIX_",))
    patch.setattr(clean_run, "ENV_PLACES", ())  # each test has its own HOME and PATH too


def argv(root: Path, src: Path, arm: str, seed: int = 1, rounds: int = 2) -> list[str]:
    return ["run", "--root", str(root), "--arm", arm, "--seed", str(seed), "--mode",
            "dry_pack/dry", "--profile", "base", "--from-project", str(src),
            "--package", str(src / "dry_pack"), "--rounds", str(rounds)]


def drive(args: list[str], harness: Harness) -> tuple[int, int]:
    """Run the driver until it returns, starting it again after each kill."""
    kills = 0
    while True:
        try:
            return clean_run.main(args, harness), kills
        except Killed:
            kills += 1


def is_cmd(command, folder="", *words):
    """Matches a command by its name, the end of the run folder it works on, and words."""
    def matcher(args):
        where = next((args[n + 1] for n, arg in enumerate(args[:-1])
                      if arg in ("--runs-root", "--run")), "")
        return args[0] == command and where.endswith(folder) and all(w in " ".join(args) for w in words)
    return matcher


def nth(match, number):
    seen = []

    def matcher(args):
        if match(args):
            seen.append(1)
        return match(args) and len(seen) == number
    return matcher


def rescores(run: Path) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    for event in clean_run.journal(run):
        result = event.get("result") or {}
        if event.get("event") == "part_result" and result.get("rescore"):
            key = (str(event["id"]), str(result.get("part") or event.get("part")))
            counts[key] = counts.get(key, 0) + 1
    return counts


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patched(patch)
        yield source(tmp_path_factory.mktemp("src"))


@pytest.fixture(scope="module")
def structure(world, tmp_path_factory):
    """The structure arm, two rounds, killed once in every phase and resumed each time."""
    root, harness = tmp_path_factory.mktemp("s") / "R", Harness()
    first = len(Model.requests)
    harness.kills = [
        ("during the propose search", is_cmd("optimize", "round-1/propose"), "during"),
        ("after the propose search", nth(is_cmd("optimize", "round-1/propose"), 2), "after"),
        ("an adoption cut off", is_cmd("adopt", "", "--candidate"), "cut off"),
        ("during a tune search", is_cmd("optimize", "round-1/tune/start"), "during"),
        ("after a scoring", is_cmd("rescore"), "after"),
        ("during a scoring of a change", nth(lambda args: args[0] == "rescore" and "tune/start" not in " ".join(args), 2), "during"),
        ("before a confirm scoring", nth(is_cmd("rescore", "round-1/tune/start"), 5), "before"),
        ("before the kept change is adopted", is_cmd("adopt", "", "--allow-overfit"), "before"),
        ("during round 2's propose search", is_cmd("optimize", "round-2/propose"), "during"),
    ]
    code, kills = drive(argv(root, world, "structure"), harness)
    return {"root": root, "harness": harness, "code": code, "kills": kills,
            "requests": Model.requests[first:],
            "report": json.loads((root / clean_run.REPORT).read_text())}


@pytest.fixture(scope="module")
def tuning(world, tmp_path_factory):
    root, harness = tmp_path_factory.mktemp("t") / "R", Harness()
    harness.kills = [
        ("during a tune search", is_cmd("optimize", "round-1/tune/start-2"), "during"),
        ("after a tune search", is_cmd("optimize", "round-1/tune/start-3"), "after"),
        ("after a scoring", nth(is_cmd("rescore"), 2), "after"),
        ("before round 2", is_cmd("optimize", "round-2/tune/start"), "before"),
    ]
    code, kills = drive(argv(root, world, "tuning"), harness)
    return {"root": root, "harness": harness, "code": code, "kills": kills,
            "report": json.loads((root / clean_run.REPORT).read_text())}


def counts(run):
    """What the test's own log and the runs' journals say each round used."""
    out = []
    for result in run["report"]["rounds"]:
        folder = f"round-{result['round']}/"
        searches = {args[args.index("--runs-root") + 1] for args in run["harness"].log
                    if args[0] == "optimize" and folder in args[args.index("--runs-root") + 1]}
        scored = [n for name in searches for n in clean_run.used(Path(name))["scoring_rollouts"]]
        out.append({"searches": len(searches), "scorings": len(scored), "scoring_rollouts": sum(scored),
                    "search_rollouts": sum(clean_run.used(Path(name))["search_rollouts"]
                                           for name in searches)})
    return out


def test_structure_arm_two_rounds_killed_in_every_phase(structure):
    report, harness, root = structure["report"], structure["harness"], structure["root"]
    assert structure["code"] == 0 and not harness.kills, (
        harness.kills, (root / clean_run.VOID).read_text() if (root / clean_run.VOID).exists() else "")
    # Each kill fired; two that hit branches running side by side end one start of the driver.
    assert len(harness.fired) == 9 and 7 <= structure["kills"] <= 9
    assert not (root / clean_run.VOID).exists()
    one, two = report["rounds"]
    # Round 1: three changes submitted, tuned like the start, each scored three times.
    assert one["changes_submitted"] == 3 and set(one["branches"]) > {"start"}
    assert all(len(b["scores"]) == clean_run.SCORINGS for b in one["branches"].values())
    kept = one["kept"]
    assert kept and one["winner"] == kept
    assert one["start_scores"] == [1.0, 1.0, 1.0]       # the tuned start: one val item of four
    assert one["branches"][kept]["scores"] == [4.0, 4.0, 4.0]
    assert one["branches"][kept]["net_items"] == 3.0 and one["branches"][kept]["above_noise"]
    confirm = one["branches"][kept]["confirm"]
    assert confirm["scores"] == [4.0] * 3 and confirm["start_scores"] == [1.0] * 3
    assert [b["confirm"] for name, b in one["branches"].items() if name != kept] == [None] * 3
    # Round 2 starts from what round 1 kept, and keeps nothing more: it carries on its
    # tuned start, which is the run's final pipeline.
    assert one["carried"] == kept and two["start"] == one["next_start"] == "cr1_next/dry"
    assert two["kept"] is None and two["carried"] == "start" and two["next_start"] == "cr2_next/dry"
    assert report["final_start"] == "cr2_next/dry" and report["done"]
    assert report["final"] == {"run": two["branches"]["start"]["run"],
                               "candidate": two["branches"]["start"]["tuned"]}
    # Finished work was not repeated: one search per folder beyond the kills in it, each
    # adoption once, each tuned winner scored three times, six with the confirm.
    for folder, killed in (("round-1/propose", 1), ("round-1/tune/start", 1),
                           ("round-2/propose", 1), (f"round-1/tune/{kept}", 0)):
        assert harness.count("optimize", str(root / folder)) == 1 + killed, folder
    assert harness.count("adopt") == 3 + 1 + len(two["branches"]) - 1 + 1
    for result in (one, two):
        for name, branch in result["branches"].items():
            confirmed = result["winner"] is not None and name in (result["winner"], "start")
            assert rescores(Path(branch["run"])) == {
                (branch["tuned"], "val"): clean_run.SCORINGS + clean_run.CONFIRM * confirmed}
    stamps = [json.loads(p.read_text())["settings"] for p in root.rglob(clean_run.STAMP)]
    assert len(stamps) == 2 + 4 + len(two["branches"])
    assert set(stamps) == {clean_run.Driver(root).settings_hash()}
    # Every search this run made is clean, on the config it wrote.
    driver = clean_run.Driver(root)
    driver.s = json.loads((root / clean_run.SETTINGS).read_text())
    configs = sorted(root.glob("round-*/**/config.json"))
    assert len(configs) == 2 + 4 + len(two["branches"])
    assert [driver.check(config) for config in configs] == [[]] * len(configs)


def test_what_a_round_used_is_counted(structure, tuning):
    for run, arm in ((structure, "structure"), (tuning, "tuning")):
        used = run["report"]["used_per_round"]
        assert [u["round"] for u in used] == [1, 2]
        for told, seen in zip(used, counts(run)):
            assert told["tune"]["searches"] + (arm == "structure") == seen["searches"]
            assert told["score_and_confirm"] == {"scorings": seen["scorings"],
                                                 "rollouts": seen["scoring_rollouts"]}
            assert told["rollouts"] == seen["search_rollouts"] + seen["scoring_rollouts"]
            # Each scoring is the whole val part, once.
            assert told["score_and_confirm"]["rollouts"] == 4 * told["score_and_confirm"]["scorings"]
            assert (told["propose"]["rollouts"] > 0) == (arm == "structure")
    path = os.environ.get("CLEAN_RUN_COUNTS")
    if path:
        Path(path).write_text(json.dumps({"structure": structure["report"]["used_per_round"],
                                          "tuning": tuning["report"]["used_per_round"]}, indent=2))


def test_tuning_arm_has_the_same_branches_and_scorings(structure, tuning):
    report, harness = tuning["report"], tuning["harness"]
    assert tuning["code"] == 0 and not harness.kills and len(harness.fired) == 4
    assert 2 <= tuning["kills"] <= 4
    for result in report["rounds"]:
        # As many tuned branches as the structure arm is set to: the start and 3 more,
        # each the unedited start with its own seed.
        assert list(result["branches"]) == ["start", "start-2", "start-3", "start-4"]
        assert len({b["seed"] for b in result["branches"].values()}) == 4
        assert {b["mode"] for b in result["branches"].values()} == {result["start"]}
        assert all(len(b["scores"]) == clean_run.SCORINGS for b in result["branches"].values())
        assert result["used"]["propose"] is None
        for name, branch in result["branches"].items():
            confirmed = result["winner"] is not None and name in (result["winner"], "start")
            assert rescores(Path(branch["run"])) == {
                (branch["tuned"], "val"): clean_run.SCORINGS + clean_run.CONFIRM * confirmed}
    assert harness.count("optimize") == 8 + 1          # one search was killed part way
    assert harness.count("optimize", "clean-run-propose") == 0
    assert len(structure["report"]["rounds"][0]["branches"]) == len(report["rounds"][0]["branches"])
    # The same winner, confirm and keep rule: the first branch plays the start's role.
    one, two = report["rounds"]
    assert one["start_scores"] == [1.0] * 3 and one["winner"] == one["kept"] == "start-4"
    assert one["branches"]["start-4"]["confirm"]["scores"] == [4.0] * 3
    assert two["start"] == one["next_start"] == "cr1_next/dry" and two["kept"] is None
    assert two["carried"] == "start" and report["final_start"] == "cr2_next/dry"
    assert harness.count("adopt") == 2


def test_the_next_round_is_told_the_tuned_results(structure):
    one = structure["report"]["rounds"][0]
    kept = one["kept"]
    held = json.loads((structure["root"] / "round-1" / "propose" / "round_result.json").read_text())
    told = held["changes"][kept]
    assert told["scores"] == [4.0] * 3 and told["start_scores"] == [1.0] * 3 and told["kept"]
    assert (told["net_items"], told["noise_items"], told["bar"]) == (3.0, 0.0, 1.5)
    assert told["confirm"]["scores"] == [4.0] * 3
    assert (told["val_higher"], told["val_lower"]) == (3, 0)
    assert told["train_compared"] == 6 and len(told["train_fixed"]) == 5 and not told["train_broken"]
    # The checker it added: every item's first answer was sent back once, then passed.
    (checker,) = told["checkers"].values()
    assert checker["reloop"] > 0 and checker["proceed"] > 0
    # Only the visits of its finished scorings are counted: one of its scorings was cut
    # off and done again, and the passes of the one that was cut off are still on disk.
    run, tuned = Path(one["branches"][kept]["run"]), one["branches"][kept]["tuned"]
    finished = [result["occasion"] for result in clean_run.scorings(run, tuned, "val")]
    assert len(finished) == 6

    def visits(occasion):
        return sum(1 for path in occasion.rglob(".item_record.json")
                   for step in json.loads(path.read_text()).get("steps") or ()
                   if step.get("kind") == "gate" and step.get("node") in told["checkers"])
    folders = {int(path.name.split("_")[1]): path
               for path in (run / "runs" / tuned / "occasions").glob("val_*")}
    assert sum(checker.values()) == sum(visits(folders[n]) for n in finished)
    assert set(folders) - set(finished)  # the search's own evaluation, the cut-off scoring
    others = [c for name, c in held["changes"].items() if name != kept]
    assert len(others) == 2 and not any(c["kept"] or c["train_fixed"] for c in others)
    assert all("reloop" not in verdicts for c in others for verdicts in c["checkers"].values())
    # Round 2's proposer reads them, as facts, with no val item named.
    request = next(r for r in structure["requests"] if "Tuned, round 1" in r)
    (line,) = [ln for ln in request.splitlines() if f"candidate `{kept}`" in ln and "Tuned" in ln]
    assert "Untuned, in its own round:" in line
    assert "it scored 4, 4, 4; the start 1, 1, 1; net 3 items, noise 0" in line
    assert "fresh scorings to confirm: it scored 4, 4, 4" in line
    assert "kept as the next round's start" in line
    assert "val items higher 3, lower 0" in line and not re.search(r"\bv[1-4]\b", line)
    assert "fixed t" in line and "broken none" in line
    assert re.search(r"step `\w+` answered: proceed \d+, reloop \d+", line)
    for word in ("fail", "try", "should", "instead", "worse", "better"):
        assert word not in line.split("Tuned, round 1", 1)[1].lower(), word
    assert sum("not kept" in ln for ln in request.splitlines() if "Tuned, round 1" in ln) == 2
    # Round 1 had no earlier round: nothing of the kind.
    assert "Tuned, round" not in structure["requests"][0]


def test_test_is_scored_once_after_the_last_round(structure, tuning, world, tmp_path):
    for run in (structure, tuning):
        root, harness = run["root"], run["harness"]
        assert harness.count("rescore", "test") == 0
        # The first test scoring is cut off before it records a score: nobody saw a
        # number, so the command finishes what is missing, and says what it started.
        harness.kills = [("during the test scoring", is_cmd("rescore", "", "test"), "during")]
        with pytest.raises(Killed):
            clean_run.main(["test", "--root", str(root)], harness)
        assert not (root / clean_run.TEST).exists() and not (root / clean_run.VOID).exists()
        assert clean_run.main(["test", "--root", str(root)], harness) == 0
        out = json.loads((root / clean_run.TEST).read_text())
        assert harness.count("rescore", "test") == 3  # the cut-off one, and one per pipeline
        # Both numbers of each: the score, and the items the Task itself passed.
        assert out["original"] == {"mode": "dry_pack/dry", "score": 0.0, "items": 3, "passed": 0}
        assert out["final"] == {"pipeline": "cr2_next/dry", "score": 1.0, "items": 3, "passed": 3}
        assert out["difference"] == 1.0
        started = json.loads((root / clean_run.TEST_STARTED).read_text())
        assert [(s["pipeline"], s["start"]) for s in started] == [
            ("original", 1), ("original", 2), ("final", 1)]
        with pytest.raises(SystemExit, match="it is scored once"):
            clean_run.main(["test", "--root", str(root)], harness)
        # Even with its result file gone, a pipeline that has its score is not scored again.
        (root / clean_run.TEST).unlink()
        assert clean_run.main(["test", "--root", str(root)], harness) == 0
        assert harness.count("rescore", "test") == 3
        assert json.loads((root / clean_run.TEST).read_text()) == out
    # Before the last round: refused.
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("at once", is_cmd("optimize"), "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, "tuning", rounds=1), harness)
    with pytest.raises(SystemExit, match="after the last round"):
        clean_run.main(["test", "--root", str(root)], harness)
    assert harness.log == []


@pytest.fixture()
def scripted():
    """The scripted model's switches, put back after the test."""
    yield Model
    Model.help_all, Model.idle_checker, Model.blind = None, False, False


@pytest.mark.parametrize("arm", ["structure", "tuning"])
def test_tuning_that_helps_every_branch_alike_is_carried_on_in_both_arms(arm, scripted, world, tmp_path):
    """Every tuning search finds the same two fixes and no change does anything: no branch
    beats the tuned start, nothing is kept, and the round carries on the TUNED start in
    both arms. The final pipeline is that one, not the original, and test says so."""
    scripted.help_all, scripted.idle_checker = 2, True
    root, harness = tmp_path / "R", Harness()
    assert clean_run.main(argv(root, world, arm, rounds=2), harness) == 0
    report = json.loads((root / clean_run.REPORT).read_text())
    for number, result in enumerate(report["rounds"], 1):
        assert result["winner"] is None and result["kept"] is None and result["carried"] == "start"
        assert {tuple(b["scores"]) for b in result["branches"].values()} == {(2.0, 2.0, 2.0)}
        assert result["next_start"] == f"cr{number}_next/dry"
        # Round 1's tuning changed its start; round 2's found nothing more.
        assert result["tuned_start_differs_from_start"] is (number == 1)
    one, two = report["rounds"]
    assert two["start"] == "cr1_next/dry" and report["final_start"] == "cr2_next/dry"
    carried = clean_run.candidates(Path(report["final"]["run"]))[report["final"]["candidate"]]
    assert "fix:c1 fix:c2" in json.dumps(carried["state"]["knobs"])
    if arm == "structure":  # its changes were made on the tuned start, and told as not kept
        told = json.loads((root / "round-2/propose/round_result.json").read_text())["changes"]
        assert told and not any(change["kept"] for change in told.values())
    assert clean_run.main(["test", "--root", str(root)], harness) == 0
    out = json.loads((root / clean_run.TEST).read_text())
    assert out["original"]["score"] == 0.0 and out["final"]["score"] == round(2 / 3, 4)
    assert "same_as_original" not in out["final"] and harness.count("rescore", "test") == 2


def test_a_run_whose_tuning_found_nothing_scores_test_once(scripted, world, tmp_path):
    """No search finds anything: the final pipeline is the original start, scored once."""
    scripted.help_all, scripted.idle_checker = 0, True
    root, harness = tmp_path / "R", Harness()
    assert clean_run.main([*argv(root, world, "tuning", rounds=1), "--changes", "1"], harness) == 0
    report = json.loads((root / clean_run.REPORT).read_text())
    (result,) = report["rounds"]
    assert list(result["branches"]) == ["start", "start-2"] and result["carried"] == "start"
    assert result["tuned_start_differs_from_start"] is False
    assert clean_run.main(["test", "--root", str(root)], harness) == 0
    out = json.loads((root / clean_run.TEST).read_text())
    assert harness.count("rescore", "test") == 1 and out["final"]["same_as_original"]
    assert out["final"]["score"] == out["original"]["score"] == 0.0 and out["difference"] == 0.0


def _started(world, tmp_path, arm, stop):
    """A one-round run stopped where ``stop`` matches, before that command."""
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("stop", stop, "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, arm, rounds=1), harness)
    return root, harness


def _void(root, harness, args, why):
    """The run is void for ``why``, and for good: nothing runs in it again."""
    assert clean_run.main(args, harness) == 3
    assert why in json.loads((root / clean_run.VOID).read_text())["why"]
    ran = len(harness.log)
    assert clean_run.main(args, harness) == 3 and len(harness.log) == ran
    assert clean_run.main(["test", "--root", str(root)], harness) == 3 and len(harness.log) == ran


def test_a_changed_submitted_file_voids_the_run(world, tmp_path):
    root, harness = _started(world, tmp_path, "structure", is_cmd("optimize", "", "clean-run-tune", "cr1_"))
    for changed in (root / "project/.factory/packages").glob("cr1_*/mode.py"):
        changed.write_text(changed.read_text().replace("Is the answer right?", "Is the answer right??")
                           .replace("Look at ", "Look hard at ").replace(" again", " once again"))
    searched = harness.count("optimize")
    _void(root, harness, argv(root, world, "structure", rounds=1),
          "is not the pipeline that was submitted")
    # Found when that tuning search ended, on what it started from (the four run side by
    # side: the others had begun or not): nothing was scored.
    assert searched + 1 <= harness.count("optimize") <= searched + 4 and harness.count("rescore") == 0


def test_changed_records_of_the_submission_void_the_run(world, tmp_path):
    root, harness = _started(world, tmp_path, "structure", is_cmd("optimize", "", "clean-run-tune", "cr1_"))
    journal = root / "round-1" / "propose" / "journal.jsonl"
    journal.write_text(journal.read_text().replace("Look at ", "Look twice at "))
    _void(root, harness, argv(root, world, "structure", rounds=1),
          "no longer holds the changes that were submitted")


def test_a_pipeline_changed_after_tuning_voids_the_run_before_it_is_scored(world, tmp_path):
    """The tuned pipeline of a change is checked against the submitted graph before each
    scoring: the search's record of it changed after the tuning ended, nothing is scored."""
    root, harness = _started(world, tmp_path, "structure", is_cmd("rescore"))
    changed = set()
    for run in sorted((root / "round-1" / "tune").iterdir()):
        if run.name == "start":
            continue
        journal, first, lines = run / "journal.jsonl", clean_run.seed_id(run), []
        for line in journal.read_text().splitlines():
            event = json.loads(line)
            if event.get("event") == "candidate" and str(event.get("id")) != first:
                again = (line.replace("Is the answer right?", "Is the answer right??")
                         .replace("Look at ", "Look hard at ").replace(" again", " once again"))
                if again != line:
                    changed.add((str(run), str(event["id"])))
                line = again
            lines.append(line)
        journal.write_text("\n".join(lines) + "\n")
    assert changed
    _void(root, harness, argv(root, world, "structure", rounds=1),
          "is not the pipeline that was submitted (graph differ)")
    scored = {(args[args.index("--run") + 1], args[args.index("--candidate") + 1])
              for args in harness.log if args[0] == "rescore"}
    assert not scored & changed  # (a pipeline that was not changed may have been scored first)


def test_a_winner_that_does_not_hold_on_fresh_scorings_is_not_kept(world, tmp_path):
    """The branch that gains most over the tuned start on the first three scorings is
    scored three more times, as is the start. Its fresh scorings are all wrong here: it
    is the winner, it is not kept, and the start stays."""
    root, harness = tmp_path / "R", Harness()
    seen: dict[tuple[str, str], int] = {}
    run_command = harness.run

    def run(args, env, cwd):
        if args[0] == "rescore":
            key = (args[args.index("--run") + 1], args[args.index("--candidate") + 1])
            seen[key] = seen.get(key, 0) + 1
            Model.blind = seen[key] > clean_run.SCORINGS and not key[0].endswith("tune/start")
        try:
            return run_command(args, env, cwd)
        finally:
            Model.blind = False
    harness.run = run
    assert clean_run.main(argv(root, world, "tuning", rounds=1), harness) == 0
    result = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    won = result["winner"]
    assert won and won != "start" and result["kept"] is None and result["carried"] == "start"
    assert result["next_start"] == "cr1_next/dry" and result["final"]["run"].endswith("tune/start")
    confirm = result["branches"][won]["confirm"]
    assert result["branches"][won]["above_noise"] is True and confirm["above_noise"] is False
    assert confirm["scores"] == [0.0] * 3 and len(confirm["start_scores"]) == 3
    assert sorted(seen.values()) == [3, 3, 6, 6]  # the winner and the start, three more each
    report = json.loads((root / clean_run.REPORT).read_text())
    assert report["final_start"] == "cr1_next/dry"


def test_a_step_with_tools_outside_a_sealed_workspace_is_refused(world, tmp_path):
    """Such a step works in the run's folder and loads guidance from outside the run.
    The original mode is refused before anything is frozen; a submitted change voids."""
    loose = tmp_path / "src"
    shutil.copytree(world, loose)
    mode = loose / "dry_pack" / "mode.py"
    mode.write_text(mode.read_text().replace(', tool_policy="none"', ""))
    harness = Harness()
    with pytest.raises(SystemExit, match="outside a sealed workspace: solve"):
        clean_run.main(argv(tmp_path / "refused", loose, "tuning", rounds=1), harness)
    assert harness.log == [] and not (tmp_path / "refused").exists()
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("after the propose search", is_cmd("optimize", "round-1/propose"), "after")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, "structure", rounds=1), harness)
    journal = root / "round-1" / "propose" / "journal.jsonl"
    lines = journal.read_text().splitlines()
    for number, line in enumerate(lines):
        event = json.loads(line)
        look = ((event.get("state") or {}).get("graph") or {}).get("nodes", {})
        if event.get("event") == "candidate":
            for name in [n for n in look if n.startswith("look") and look[n]["kind"] == "agent"]:
                look[name]["tool_policy"] = None
            lines[number] = json.dumps(event)
    journal.write_text("\n".join(lines) + "\n")
    _void(root, harness, argv(root, world, "structure", rounds=1), "outside a sealed workspace: look")
    assert harness.count("adopt") == 0


def test_a_scoring_without_a_score_for_every_item_is_done_again(world, tmp_path):
    """A scoring counts when it ended well with a score for every val item. One that
    lost an item to a fault is recorded and done again; it is no scoring of the run."""
    root, harness = tmp_path / "R", Harness()
    dropped = []

    def fault(args):  # the first scoring comes back without one item's score
        if args[0] == "rescore" and not dropped:
            journal = Path(args[args.index("--run") + 1]) / "journal.jsonl"
            lines = journal.read_text().splitlines()
            at = max(n for n, line in enumerate(lines) if json.loads(line).get("event") == "part_result")
            event = json.loads(lines[at])
            assert event["result"]["rescore"] and len(event["result"]["item_scores"]) == 4
            dropped.append(event["result"]["item_scores"].pop())
            lines[at] = json.dumps(event)
            journal.write_text("\n".join(lines) + "\n")
    harness.after = fault
    assert clean_run.main([*argv(root, world, "tuning", rounds=1), "--changes", "1"], harness) == 0
    (file,) = (root / "round-1" / clean_run.NOT_ACCEPTED).iterdir()
    (noted,) = [json.loads(line) for line in file.read_text().splitlines()]
    assert noted["why"] == "1 item(s) have no score" and noted["part"] == "val"
    result = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    assert all(len(b["scores"]) == 3 and b["items"] == 4 for name, b in result["branches"].items()
               if name != "start")
    # One scoring more than the run's own, and it is counted as used.
    confirm = 3 if result["winner"] else 0
    assert len(result["used"]["tune"][file.stem]["scoring_rollouts"]) == 3 + confirm + 1
    assert harness.count("rescore") == 2 * (3 + confirm) + 1


def test_which_scoring_counts():
    whole = {"exit_ok": True, "item_scores": [["a", 1.0, 1], ["b", 0.0, 1]]}
    assert clean_run.accepted(whole, ["a", "b"]) == "" and clean_run.accepted(whole) == ""
    # A pipeline's own failure is a score of 0; an item a fault kept from an outcome has none.
    assert clean_run.accepted({**whole, "item_scores": whole["item_scores"][:1],
                               "harness_incidents": 1}, ["a", "b"]) == "1 item(s) have no score"
    assert clean_run.accepted(whole, ["a"]) == "1 item(s) are not of the part"
    assert clean_run.accepted({**whole, "exit_ok": False, "error": "val evaluation interrupted 3 times"},
                              ["a", "b"]) == "val evaluation interrupted 3 times"
    assert clean_run.accepted({**whole, "budget_stopped": True}, ["a", "b"]) == "a budget stopped it"
    # Every item failed and none was interrupted: a finished scoring, all zeros.
    zeros = {"exit_ok": False, "error": "data: all 2 items failed",
             "item_scores": [["a", 0.0, 1], ["b", 0.0, 1]]}
    assert clean_run.accepted(zeros, ["a", "b"]) == "" and clean_run.all_failed(zeros)
    assert not clean_run.all_failed(whole)
    assert clean_run.accepted({**zeros, "item_scores": zeros["item_scores"][:1]},
                              ["a", "b"]) == "1 item(s) have no score"
    interrupted = {**zeros, "error": "val evaluation interrupted 3 times; recorded as failed "
                                     "(last: 2 of 2 item(s) died: transport 2)"}
    assert clean_run.accepted(interrupted, ["a", "b"]) == interrupted["error"]
    assert not clean_run.all_failed(interrupted)


def _failing(harness, which):
    """Every scoring of the branches ``which`` picks ends as the platform ends one whose
    every item failed: badly, with a score of 0 for each item."""
    run_command = harness.run

    def run(args, env, cwd):
        out = run_command(args, env, cwd)
        if args[0] == "rescore" and which(args[args.index("--run") + 1]):
            journal = Path(args[args.index("--run") + 1]) / "journal.jsonl"
            lines = journal.read_text().splitlines()
            at = max(n for n, line in enumerate(lines) if json.loads(line).get("event") == "part_result")
            event = json.loads(lines[at])
            scores = [[entry[0], 0.0, entry[2]] for entry in event["result"]["item_scores"]]
            event["result"].update(exit_ok=False, score=None, item_scores=scores,
                                   error=f"data: all {len(scores)} items failed")
            lines[at] = json.dumps(event)
            journal.write_text("\n".join(lines) + "\n")
        return out
    harness.run = run


def test_a_change_that_fails_on_every_item_scores_zero_and_the_run_goes_on(world, tmp_path):
    root, harness = tmp_path / "R", Harness()
    _failing(harness, lambda run: not run.endswith("tune/start"))
    assert clean_run.main([*argv(root, world, "tuning", rounds=1), "--changes", "1"], harness) == 0
    result = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    assert result["branches"]["start-2"]["scores"] == [0, 0, 0] and result["winner"] is None
    assert harness.count("rescore") == 6 and not (root / "round-1" / clean_run.NOT_ACCEPTED).exists()


def test_a_start_that_fails_on_every_item_stops_the_run(world, tmp_path):
    root, harness = tmp_path / "R", Harness()
    _failing(harness, lambda run: run.endswith("tune/start"))
    args = [*argv(root, world, "tuning", rounds=1), "--changes", "1"]
    for _again in range(2):  # and it stays stopped: a person looks first
        with pytest.raises(SystemExit, match="the round's start failed on every val item"):
            clean_run.main(args, harness)
    assert not (root / clean_run.VOID).exists()
    assert not (root / "round-1" / clean_run.RESULT).exists()


def _in_sequence_gives_the_same(arm, run, world, tmp_path):
    """The fixtures ran four branches at once (the frozen default), killed and resumed.
    One branch after the other, in one go, gives the same first round (what a round
    gives does not depend on how many follow; the opt-in run on the real package
    compares both rounds)."""
    def told(root):
        out = []
        for number in (1,):
            result = json.loads((root / f"round-{number}" / clean_run.RESULT).read_text())
            out.append({
                "winner": result["winner"], "kept": result["kept"], "carried": result["carried"],
                "next": result["next_start_hash"],
                "branches": {name: (b["tuned"], b["seed"], b["scores"], b["confirm"] and b["confirm"]["scores"])
                             for name, b in result["branches"].items()}})
        return out

    assert json.loads((run["root"] / clean_run.SETTINGS).read_text())["asked"]["at_once"] == 4
    assert run["harness"].most == 4
    root, harness = tmp_path / arm, Harness()
    assert clean_run.main([*argv(root, world, arm, rounds=1), "--at-once", "1"], harness) == 0
    assert harness.most == 1
    assert told(root) == told(run["root"])
    # What is run at once is frozen with the run.
    with pytest.raises(SystemExit, match="froze other settings \\(at_once\\)"):
        clean_run.main([*argv(root, world, arm, rounds=1), "--at-once", "2"], harness)


def test_structure_branches_side_by_side_give_what_one_after_the_other_gives(structure, world, tmp_path):
    _in_sequence_gives_the_same("structure", structure, world, tmp_path)


def test_tuning_branches_side_by_side_give_what_one_after_the_other_gives(tuning, world, tmp_path):
    _in_sequence_gives_the_same("tuning", tuning, world, tmp_path)


def test_a_kill_while_four_branches_run_leaves_the_run_to_go_on(tuning, world, tmp_path):
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("during a tune search of four", is_cmd("optimize", "round-1/tune/start-3"), "during")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, "tuning", rounds=1), harness)
    assert harness.most == 4 and not (root / clean_run.VOID).exists()
    # No branch started a step after the kill: the four searches are all that began.
    assert [args[0] for args in harness.started] == ["optimize"] * 4
    # A kill at the first scoring to begin: each other branch ends the scoring it has
    # out, its first, and starts no second one.
    harness.kills = [("at a scoring of four branches", is_cmd("rescore"), "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, "tuning", rounds=1), harness)
    assert sum(1 for args in harness.started if args[0] == "rescore") <= 4
    assert harness.count("rescore") <= 3 and not (root / clean_run.VOID).exists()
    assert clean_run.main(argv(root, world, "tuning", rounds=1), harness) == 0
    mine = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    theirs = json.loads((tuning["root"] / "round-1" / clean_run.RESULT).read_text())
    for name, branch in theirs["branches"].items():
        assert (mine["branches"][name]["tuned"], mine["branches"][name]["scores"]) == (
            branch["tuned"], branch["scores"])
    assert (mine["winner"], mine["kept"]) == (theirs["winner"], theirs["kept"])


def test_a_branch_never_reads_half_of_another_branchs_stamp(world, tmp_path, monkeypatch):
    """Each branch checks every search's stamp before its own step, while other branches
    write theirs. A stamp is put in place whole (`put`): however slowly one is written,
    a reader meets the earlier one or the new one."""
    plain = Path.write_text

    def slowly(path, text, *args, **kwargs):
        plain(path, "")
        time.sleep(0.3)
        return plain(path, text, *args, **kwargs)
    stamp = tmp_path / clean_run.STAMP
    stamp.write_text(json.dumps({"settings": "old"}))
    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", slowly)
        writer = threading.Thread(target=clean_run.put, args=(stamp, json.dumps({"settings": "new"})))
        writer.start()
        seen = set()
        while writer.is_alive():
            seen.add(json.loads(stamp.read_text())["settings"])
        writer.join()
    assert "old" in seen and seen <= {"old", "new"}
    assert json.loads(stamp.read_text()) == {"settings": "new"}
    assert sorted(path.name for path in tmp_path.iterdir()) == [clean_run.STAMP]
    # The stamps of a round's searches, and a void, are written that way.
    put, written = clean_run.put, []
    monkeypatch.setattr(clean_run, "put", lambda path, text: (written.append(path.name), put(path, text)))
    root, harness = tmp_path / "R", Harness()

    def leak(args):
        config = root / "round-1" / "tune" / "start" / "config.json"
        if args[0] == "optimize" and config.is_file():
            config.write_text(json.dumps({**json.loads(config.read_text()), "prior_runs": 3}))
    harness.after = leak
    _void(root, harness, argv(root, world, "tuning", rounds=1), "prior_runs is 3, not 0")
    assert written.count(clean_run.VOID) == 1 and 1 <= written.count(clean_run.STAMP) <= 4
    assert set(written) == {clean_run.VOID, clean_run.STAMP}


def test_no_more_branches_run_at_once_than_were_frozen(world, tmp_path):
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("at the first scoring", is_cmd("rescore"), "before")]
    with pytest.raises(Killed):
        clean_run.main([*argv(root, world, "tuning", rounds=1), "--at-once", "2"], harness)
    assert harness.count("optimize") == 4 and harness.most == 2
    assert json.loads((root / clean_run.SETTINGS).read_text())["asked"]["at_once"] == 2


def test_no_search_scores_its_winner_again(world, tmp_path):
    """Both frozen profiles hold `holdout` 0, whatever the base profile says."""
    src = tmp_path / "src"
    shutil.copytree(world, src)
    base = profiles.load(src, "base")["settings"]
    profiles.save(src, "base", {"settings": {**base, "holdout": 0.3,
                                             "parts_manifest": str(src / "parts.json")}})
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("at the first search", is_cmd("optimize"), "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, src, "structure", rounds=1), harness)
    for name in clean_run.PROFILES.values():
        assert profiles.load(root / "project", name)["settings"]["holdout"] == 0.0


def test_scorings_that_keep_failing_stop_the_driver_and_void_nothing(world, tmp_path):
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("before the first scoring", is_cmd("rescore"), "before")]
    with pytest.raises(Killed):
        clean_run.main([*argv(root, world, "tuning", rounds=1), "--changes", "1", "--at-once", "1"], harness)
    Model_blind = Model.blind
    run_command = harness.run

    def run(args, env, cwd):  # every item of every scoring fails with a fault of the platform
        if args[0] != "rescore":
            return run_command(args, env, cwd)
        out = run_command(args, env, cwd)
        journal = Path(args[args.index("--run") + 1]) / "journal.jsonl"
        lines = journal.read_text().splitlines()
        at = max(n for n, line in enumerate(lines) if json.loads(line).get("event") == "part_result")
        event = json.loads(lines[at])
        event["result"].update(exit_ok=False, error="val evaluation interrupted 3 times; recorded as failed")
        lines[at] = json.dumps(event)
        journal.write_text("\n".join(lines) + "\n")
        return out
    harness.run = run
    with pytest.raises(SystemExit, match="3 scorings of .* in a row were not accepted .*interrupted 3 times.*run again"):
        clean_run.main(["run", "--root", str(root)], harness)
    assert harness.count("rescore") == 3 and not (root / clean_run.VOID).exists()
    (file,) = (root / "round-1" / clean_run.NOT_ACCEPTED).iterdir()
    assert len(file.read_text().splitlines()) == 3
    assert Model.blind is Model_blind


def test_a_leak_voids_the_run(world, tmp_path):
    root, harness = tmp_path / "R", Harness()

    def leak(args):  # the search that just ended read three earlier runs
        config = root / "round-1" / "tune" / "start" / "config.json"
        if args[0] == "optimize" and config.is_file():
            config.write_text(json.dumps({**json.loads(config.read_text()), "prior_runs": 3}))
    harness.after = leak
    _void(root, harness, argv(root, world, "tuning", rounds=1), "prior_runs is 3, not 0")
    # Searches that were under way ended; no branch started a step after the void.
    assert 1 <= harness.count("optimize") <= 4 and harness.count("rescore") == 0


@pytest.mark.parametrize("arm", ["structure", "tuning"])
def test_each_role_runs_on_the_model_the_settings_name(world, tmp_path, arm):
    """The steps, the tuner and the proposer each get their model by the settings alone:
    the frozen settings name it per role, each search's profile carries it, and the
    search really ran with it (the check passes on the config the search wrote)."""
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("stop", is_cmd("rescore"), "before")]
    args = [*argv(root, world, arm, rounds=1), "--model-steps", "for-steps",
            "--model-tuner", "for-tuner", "--model-proposer", "for-proposer"]
    with pytest.raises(Killed):
        clean_run.main(args, harness)
    assert not (root / clean_run.VOID).exists()
    frozen = json.loads((root / clean_run.SETTINGS).read_text())
    assert frozen["models"] == {"steps": "for-steps", "tuner": "for-tuner", "proposer": "for-proposer"}
    ran = {"tune": "for-tuner", **({"propose": "for-proposer"} if arm == "structure" else {})}
    configs = {("propose" if json.loads(path.read_text())["strategy"] == "structure_step" else "tune"):
               json.loads(path.read_text()) for path in root.glob("round-1/**/config.json")}
    assert set(configs) == set(ran)
    for kind, model in ran.items():
        assert configs[kind]["model"] == "for-steps"
        assert configs[kind]["role_routes"]["optimizer"]["model"] == model


@pytest.mark.parametrize("arm", ["structure", "tuning"])
def test_the_optimizer_role_takes_its_effort_and_keeps_the_runs_model(world, tmp_path, arm):
    """A base profile whose optimizer role names only an effort: the proposer and the
    tuner get it with the run's backend, provider and model, the steps keep the run's."""
    from refactory_dsh.workers import resolve_route

    src = tmp_path / "src"
    shutil.copytree(world, src)
    base = profiles.load(src, "base")["settings"]
    profiles.save(src, "base", {"settings": {
        **base, "effort": "medium", "role_routes": {"optimizer": {"effort": "high"}},
        "parts_manifest": str(src / "parts.json")}})
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("stop", is_cmd("rescore"), "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, src, arm, rounds=1), harness)
    assert not (root / clean_run.VOID).exists()
    frozen = json.loads((root / clean_run.SETTINGS).read_text())
    assert frozen["efforts"] == {"steps": "medium", "proposer": "high", "tuner": "high"}
    assert frozen["models"] == {"steps": "m", "proposer": "m", "tuner": "m"}
    configs = [json.loads(path.read_text()) for path in root.glob("round-1/**/config.json")]
    assert len(configs) == (5 if arm == "structure" else 4)
    for config in configs:
        run = {key: config[key] for key in ("worker_backend", "provider", "model", "effort")}
        assert run["effort"] == "medium" and config["role_routes"] == {"optimizer": {"effort": "high"}}
        assert resolve_route(run, role="optimizer", role_routes=config["role_routes"]) == {
            **resolve_route(run), "effort": "high"}
        assert resolve_route(run, node="solve", role_routes=config["role_routes"]) == resolve_route(run)


@pytest.mark.parametrize("arm", ["structure", "tuning"])
def test_the_propose_search_takes_the_proposer_asked_for_and_tuning_keeps_the_bases(world, tmp_path, arm):
    """`--proposer` and its options go to the propose profile alone: the tuning profile
    is the same with and without them, in both arms."""
    def frozen(name, *more):
        root, harness = tmp_path / name, Harness()
        harness.kills = [("at the first search", is_cmd("optimize"), "before")]
        with pytest.raises(Killed):
            clean_run.main([*argv(root, world, arm, rounds=1), *more], harness)
        held = {kind: profiles.load(root / "project", f"clean-run-{kind}")["settings"]
                for kind in ("propose", "tune")}
        for settings in held.values():
            settings.pop("parts_manifest")  # under each root
        return json.loads((root / clean_run.SETTINGS).read_text()), held

    plain, base = frozen("plain")
    assert plain["proposers"] == {"propose": {"name": "autoresearch", "options": {}},
                                  "tune": {"name": "autoresearch", "options": {}}}
    asked, held = frozen("asked", "--proposer", "agentic", "--proposer-option", "session_s=5400",
                         "--proposer-option", "max_tries=4", "--proposer-option", "try_items=2")
    options = {"session_s": 5400, "max_tries": 4, "try_items": 2}
    assert asked["proposers"] == {"propose": {"name": "agentic", "options": options},
                                  "tune": {"name": "autoresearch", "options": {}}}
    assert (held["propose"]["optimizer"], held["propose"]["optimizer_options"]) == ("agentic", options)
    assert held["tune"] == base["tune"] and held["tune"]["optimizer"] == "autoresearch"
    assert {k: v for k, v in held["propose"].items() if k not in ("optimizer", "optimizer_options")} == {
        k: v for k, v in base["propose"].items() if k not in ("optimizer", "optimizer_options")}
    # `--analysts` too: on for the propose search, the tuning searches as the base.
    on, analysed = frozen("analysed", "--analysts")
    assert plain["analysts"] == asked["analysts"] == {"propose": False, "tune": False}
    assert on["analysts"] == {"propose": True, "tune": False}
    assert analysed["tune"] == base["tune"] and not base["propose"].get("analysts")
    assert analysed["propose"] == {**base["propose"], "analysts": True}


@pytest.mark.parametrize("more, why", [
    (["--proposer", "no_such"], "unknown optimizer 'no_such'"),
    (["--proposer", "agentic", "--proposer-option", "sesion_s=9"], "the agentic optimizer has no option sesion_s"),
    (["--proposer-option", "session_s=9"], "the autoresearch optimizer has no option session_s"),
    (["--proposer", "agentic", "--proposer-option", "session_s=long"], "is not NAME=VALUE with a JSON value"),
    (["--proposer", "agentic", "--proposer-option", "session_s"], "is not NAME=VALUE with a JSON value"),
])
def test_an_unknown_proposer_or_option_is_refused_before_anything_runs(world, tmp_path, more, why):
    root, harness = tmp_path / "R", Harness()
    with pytest.raises(SystemExit, match=f"the proposer cannot be frozen: .*{re.escape(why)}"):
        clean_run.main([*argv(root, world, "structure", rounds=1), *more], harness)
    assert not harness.log and not root.exists()


def test_settings_are_frozen(world, tmp_path, monkeypatch):
    monkeypatch.setattr(clean_run, "ENV_DIGESTED", ENV_DIGESTED)
    monkeypatch.setattr(clean_run, "ENV_NAMED", ENV_NAMED)
    root, harness = _started(world, tmp_path, "tuning", is_cmd("optimize", "tune/start-2"))
    ran = len(harness.log)
    for change in (["--seed", "2"], ["--arm", "structure"], ["--rounds", "3"], ["--changes", "2"],
                   ["--model-proposer", "other"]):
        with pytest.raises(SystemExit, match="froze other settings"):
            clean_run.main([*argv(root, world, "tuning", rounds=1), *change], harness)
    with pytest.raises(SystemExit, match="not empty"):
        (tmp_path / "used").mkdir()
        (tmp_path / "used" / "old.txt").write_text("x")
        clean_run.main(argv(tmp_path / "used", world, "tuning"), harness)
    with monkeypatch.context() as patch:
        patch.setenv("REFACTORY_AGENT_SHELL", "other")
        with pytest.raises(SystemExit, match="frozen with.*: REFACTORY_AGENT_SHELL"):
            clean_run.main(["run", "--root", str(root)], harness)
    with monkeypatch.context() as patch:
        patch.setenv("DSH_NEW_NAME", "1")
        with pytest.raises(SystemExit, match="frozen with.*: DSH_NEW_NAME"):
            clean_run.main(["run", "--root", str(root)], harness)
    assert len(harness.log) == ran and not (root / clean_run.VOID).exists()
    settings = root / clean_run.SETTINGS
    frozen = json.loads(settings.read_text())
    # What is frozen: no value of the inherited environment, no address.
    assert frozen["code"]["commit"] and frozen["keep_rule"] == {"scorings": 3, "confirm": 3, "bar": 1.5,
                                                               "floor": 0.5}
    assert frozen["parts"]["val"]["items"] == 4 and frozen["seed"] == 1 and frozen["model"]["model"] == "m"
    assert frozen["models"] == {"steps": "m", "proposer": "m", "tuner": "m"}  # the base profile's
    assert set(frozen["env"]) == {"set", "pythonpath", "dropped", "package_reads", "python", "inherited_names",
                                  "inherited_hashes"}
    assert all(len(value) == 12 for value in frozen["env"]["inherited_hashes"].values())
    assert "proxy.internal" not in settings.read_text()
    assert set(frozen["searches"]["tune"]["provider_config"]) == {"hash"}
    assert "proxy.internal" in (root / "project/.factory/profiles/clean-run-tune/1.json").read_text()
    settings.write_text(json.dumps({**frozen, "rounds": 1, "seed": 7}))
    _void(root, harness, ["run", "--root", str(root)], "is not what")
    assert len(harness.log) == ran


LEAKS = {
    "steps on another model": (lambda c, x: c.update(model="other"),
                               "the steps ran on the model other, not the frozen m"),
    "the proposer on another model": (lambda c, x: c.update(role_routes={"optimizer": {"model": "other"}}),
                                      "the proposer ran on the model other, not the frozen m"),
    "the proposer on another effort": (lambda c, x: c.update(role_routes={"optimizer": {"effort": "low"}}),
                                       "the proposer ran on the effort low, not the frozen unset"),
    "another proposer": (lambda c, x: c.update(optimizer="agentic"),
                         "search ran with the proposer agentic ({}), not the frozen autoresearch ({})"),
    "another proposer option": (lambda c, x: c.update(optimizer_options={"session_s": 9}),
                                'search ran with the proposer autoresearch ({"session_s": 9}), not the frozen'),
    "analysts turned on": (lambda c, x: c.update(analysts=True),
                           "search ran with analysts on, not as the run froze them"),
    "steps on another effort": (lambda c, x: c.update(effort="low"),
                                "the steps ran on the effort low, not the frozen unset"),
    "memory of another run": (lambda c, x: c["strategy_options"].update(memory_from=str(x / "old")),
                              "memory_from names another run"),
    "prior runs": (lambda c, x: c.update(prior_runs=3), "prior_runs is 3"),
    "prior runs unset": (lambda c, x: c.pop("prior_runs"), "prior_runs is unset"),
    "global memory": (lambda c, x: c.update(memory_global_root=str(x / "mem")), "memory_global_root is set"),
    "saved scores": (lambda c, x: c.update(seed_results=str(x / "scores.json")), "saved scores of another run"),
    "test in a search": (lambda c, x: c.update(final_test=True), "final_test is on"),
    "search folder outside": (lambda c, x: c.update(runs_root=str(x / "run")), "is not under the run's root"),
    "parts outside": (lambda c, x: c.update(parts_manifest=str(x / "parts.json")),
                      "the parts manifest is not under"),
    "claude settings": (lambda c, x: c.update(setting_sources="user,project"), "loads Claude Code settings"),
    "claude settings on a route": (lambda c, x: c.update(role_routes={"optimizer": {"setting_sources": "user"}}),
                                   "route role_routes optimizer loads Claude Code settings"),
    "start of another run": (lambda c, x: c.update(mode="elsewhere/dry"), "has no adoption record"),
    "another profile": (lambda c, x: c["resolved_profile"]["profile"].update(name="mine"),
                        "not the propose profile the run froze"),
    "an override": (lambda c, x: c["resolved_profile"]["overrides"].update(intent="do well"),
                    "overrode its frozen profile: intent"),
    "a strategy option": (lambda c, x: c["resolved_profile"]["overrides"].update(
        strategy_option=["memory_from=x", "variants=9"]), "overrode its frozen profile: variants=9"),
    "a worker setting from the environment": (
        lambda c, x: c["resolved_profile"]["worker_configuration"]["provenance"]["fields"].update(model="environment"),
        "the worker setting model came from environment"),
    "a workers file": (
        lambda c, x: c["resolved_profile"]["worker_configuration"]["provenance"]["file"].update(loaded=True),
        "worker settings were read from"),
}
ENV_LEAKS = {
    "REFACTORY_HOME": (None, "REFACTORY_HOME is not set"),
    "REFACTORY_MEMORY_HOME": ("{x}/memory", "REFACTORY_MEMORY_HOME is outside"),
    "REFACTORY_MODEL_SCRATCH": (None, "REFACTORY_MODEL_SCRATCH is not set"),
    "REFACTORY_PROJECTS_DIR": ("{x}/projects", "REFACTORY_PROJECTS_DIR is outside"),
    "REFACTORY_PROJECT": ("{x}", "REFACTORY_PROJECT is outside"),
    "REFACTORY_WORKER_CONTEXT": ("{x}/context.json", "REFACTORY_WORKER_CONTEXT is set"),
    "REFACTORY_BUDGET_LEDGER": ("{x}/ledger", "REFACTORY_BUDGET_LEDGER is set"),
    "REFACTORY_INTENT": ("win", "REFACTORY_INTENT is set"),
    "REFACTORY_KNOBS": ("solve__task=x", "REFACTORY_KNOBS is set"),
}


@pytest.fixture()
def finished(structure, tmp_path):
    """A copy of the finished structure run's project-side facts, to leak into."""
    root = structure["root"]
    driver = clean_run.Driver(root)
    driver.s = json.loads((root / clean_run.SETTINGS).read_text())
    config = root / "round-2" / "propose" / "config.json"
    return driver, config, json.loads(config.read_text())


@pytest.mark.parametrize("leak", sorted(LEAKS))
def test_the_check_finds_a_leak_in_the_config(finished, tmp_path, leak):
    driver, config, held = finished
    change, message = LEAKS[leak]
    assert driver.check(config) == []
    change(held, tmp_path)
    leaked = config.with_name("leaked.json")
    leaked.write_text(json.dumps(held))
    try:
        found = driver.check(leaked)
    finally:
        leaked.unlink()
    assert any(message in line for line in found), found


@pytest.mark.parametrize("name", sorted(ENV_LEAKS))
def test_the_check_finds_a_leak_in_the_environment(finished, tmp_path, name):
    driver, config, _ = finished
    value, message = ENV_LEAKS[name]
    env = driver.env()
    assert not [k for k in env if k.startswith("REFACTORY_")
                and k not in (*clean_run_check.ENV_INSIDE, *clean_run_check.ENV_KEPT)]
    env.pop(name, None)
    if value is not None:
        env[name] = value.format(x=tmp_path)
    found = clean_run_check.problems(config, driver.root, driver.project, "dry_pack/dry",
                                     Path(driver.s["code"]["checkout"]), driver.s["code"]["commit"],
                                     driver.root / clean_run.SETTINGS, env)
    assert any(message in line for line in found), found


def test_the_driver_drops_what_it_inherits(finished, monkeypatch, tmp_path):
    driver, _, _ = finished
    for name in ("REFACTORY_WORKER_CONTEXT", "REFACTORY_INTENT", "REFACTORY_HOME", "REFACTORY_PROJECT",
                 "REFACTORY_MEMORY_HOME", "REFACTORY_MODEL_SCRATCH", "REFACTORY_PROJECTS_DIR"):
        monkeypatch.setenv(name, str(tmp_path / "outside"))
    env = driver.env()
    assert "REFACTORY_WORKER_CONTEXT" not in env and "REFACTORY_INTENT" not in env
    for name, place in clean_run.ENV_SET.items():
        assert env[name] == str(driver.root / place)
    assert env["PYTHONPATH"] == str(Path(driver.s["code"]["checkout"]) / "refactory")


def test_the_check_finds_other_leaks(finished, tmp_path, monkeypatch):
    driver, config, held = finished
    root, project = driver.root, driver.project

    def found(**changes):
        args = {"config": config, "root": root, "project": project, "original": "dry_pack/dry",
                "checkout": Path(driver.s["code"]["checkout"]), "commit": driver.s["code"]["commit"],
                "settings": root / clean_run.SETTINGS, "environ": driver.env(), **changes}
        return clean_run_check.problems(**args)

    assert found() == []
    assert any("is not under the run's root" in line for line in found(root=root / "round-2"))
    outside = tmp_path / "project"
    shutil.copytree(project, outside)
    assert any(f"the project {outside} is not under" in line for line in found(project=outside))
    # Its start was adopted by this run; a record naming another run's folder is a leak.
    record = project / ".factory" / "packages" / "cr1_next" / ".adopted.json"
    was = record.read_text()
    try:
        record.write_text(json.dumps({**json.loads(was), "run": str(tmp_path / "other-run")}))
        assert any("was made by another run" in line for line in found())
    finally:
        record.write_text(was)
    # A package from neither the frozen checkout nor the root.
    monkeypatch.setattr(clean_run_check, "package_place", lambda mode, project: tmp_path / "pkgs" / "p")
    assert any("neither in the frozen checkout nor under" in line for line in found())
    monkeypatch.undo()
    # Parts that overlap, or an empty one.
    parts = root / "parts.json"
    was = parts.read_text()
    try:
        parts.write_text(json.dumps({**PARTS, "val": ["t1", "v2"]}))
        assert any("train and val share 1 items" in line for line in found())
        parts.write_text(json.dumps({**PARTS, "test": []}))
        assert any("empty part" in line for line in found())
    finally:
        parts.write_text(was)
    # The stored profile changed after the run froze it.
    stored = project / ".factory" / "profiles" / "clean-run-propose" / "1.json"
    was = stored.read_text()
    try:
        stored.write_text(was.replace('"epochs": 1', '"epochs": 2'))
        assert any("the propose profile is not the one the run froze" in line for line in found())
    finally:
        stored.write_text(was)
    # Claude Code memory kept for a folder of this run.
    home = tmp_path / "claude"
    memory = home / "projects" / (re.sub(r"[^a-zA-Z0-9]", "-", str(root)) + "-round-2-propose") / "memory"
    memory.mkdir(parents=True)
    env = {**driver.env(), "CLAUDE_CONFIG_DIR": str(home)}
    assert found(environ=env) == []
    (memory / "MEMORY.md").write_text("earlier")
    assert any("Claude Code holds a memory folder" in line for line in found(environ=env))
    # Sessions kept in that project folder that worked elsewhere: a neighbour's, not a leak.
    (memory.parent / "s.jsonl").write_text(json.dumps({"cwd": str(tmp_path / "elsewhere")}) + "\n")
    assert found(environ=env) == []
    (memory.parent / "s.jsonl").write_text(json.dumps({"cwd": str(root / "round-2" / "propose")}) + "\n")
    assert any("Claude Code holds a memory folder" in line for line in found(environ=env))


def test_a_proposer_that_submits_nothing_leaves_the_round_to_go_on(world, tmp_path, monkeypatch):
    """Every session of the proposer ran to its end and submitted no change: the round
    has no change, its start is tuned, scored and carried on as always."""
    monkeypatch.setattr(Model, "proposer_ends", "nothing")
    root, harness = tmp_path / "R", Harness()
    assert clean_run.main(argv(root, world, "structure", rounds=1), harness) == 0
    result = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    assert (result["changes_wanted"], result["changes_submitted"]) == (3, 0)
    assert list(result["branches"]) == ["start"] and result["carried"] == "start"
    assert result["winner"] is None and len(result["branches"]["start"]["scores"]) == 3
    report = json.loads((root / "round-1" / "propose" / "report.json").read_text())
    assert report["proposer"]["all_failed"] and not (root / clean_run.VOID).exists()
    ran = len(harness.log)
    assert clean_run.main(argv(root, world, "structure", rounds=1), harness) == 0 and len(harness.log) == ran


def test_a_proposer_cut_off_by_a_fault_stops_the_run_which_searches_again(world, tmp_path, monkeypatch):
    monkeypatch.setattr(Model, "proposer_ends", "fault")
    root, harness = tmp_path / "R", Harness()
    with pytest.raises(SystemExit, match="not each by its own end .*failed on the wire.*run again to search once more"):
        clean_run.main(argv(root, world, "structure", rounds=1), harness)
    assert not (root / clean_run.VOID).exists() and harness.count("rescore") == 0
    assert sorted(p.name for p in (root / "round-1").iterdir()) == ["propose-failed-1"]
    monkeypatch.setattr(Model, "proposer_ends", None)
    assert clean_run.main(argv(root, world, "structure", rounds=1), harness) == 0
    result = json.loads((root / "round-1" / clean_run.RESULT).read_text())
    assert result["changes_submitted"] == 3 and harness.count("optimize", "clean-run-propose") == 2


def test_a_change_the_proposer_reworked_is_named(tmp_path):
    """A submitted change that came out of the proposer's repair of a refused one, or of
    its answer to wiring warnings, says so: what was refused or warned of, and what was
    submitted."""
    events = [
        {"event": "candidate", "id": "seed"},
        {"event": "candidate", "id": "plain", "parent": "seed", "edits": [{"op": "insert", "id": "a"}]},
        {"event": "candidate", "id": "mended", "parent": "seed", "edits": [{"op": "insert", "id": "b"}],
         "repaired_from": ["V7: no such slot"]},
        {"event": "candidate", "id": "first", "parent": "seed", "edits": [{"op": "loop", "id": "c"}]},
        {"event": "wiring_review", "id": "first", "became": "second", "outcome": "fixed",
         "warnings": ["W-unread: c"], "fixed_edits": [{"op": "loop", "id": "c", "reads": ["x"]}]},
        {"event": "candidate", "id": "second", "parent": "seed", "edits": [{"op": "loop", "id": "c", "reads": ["x"]}]},
        {"event": "wiring_review", "id": "plain", "became": None, "outcome": "kept", "warnings": ["W"]},
    ]
    (tmp_path / "journal.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert clean_run.reworked(tmp_path) == {
        "mended": {"repair": {"refused": ["V7: no such slot"],
                              "edits_submitted": [{"op": "insert", "id": "b"}]}},
        "second": {"wiring_review": {"from": "first", "warnings": ["W-unread: c"],
                                     "edits_before": [{"op": "loop", "id": "c"}],
                                     "edits_submitted": [{"op": "loop", "id": "c", "reads": ["x"]}]}}}


def test_what_the_package_reads_of_the_environment_is_frozen(world, tmp_path, monkeypatch):
    """Where the package finds its data, grader and interpreters, and HOME and PATH: by
    a short hash, and by presence alone for a name that can hold a key."""
    monkeypatch.setattr(clean_run, "ENV_PLACES", ENV_PLACES)
    src = tmp_path / "src"
    shutil.copytree(world, src)
    ops = src / "dry_pack" / "ops.py"
    ops.write_text(ops.read_text() + "\nimport os\nDATA_ENV = 'DRY_DATA'\n"
                   "WHERE = os.environ.get(DATA_ENV)\nKEY = os.getenv('DRY_API_KEY')\nBINS = os.environ['PATH']\n"
                   "GRADER = os.environ['DRY_GRADER'] if 'DRY_GRADER' in os.environ else None\n")
    monkeypatch.setenv("DRY_DATA", "/data/one")
    monkeypatch.setenv("DRY_API_KEY", "sk-secret-1")
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("at the first search", is_cmd("optimize"), "before")]
    args = argv(root, src, "tuning", rounds=1)
    with pytest.raises(Killed):
        clean_run.main(args, harness)
    text = (root / clean_run.SETTINGS).read_text()
    frozen = json.loads(text)["env"]
    assert frozen["package_reads"] == ["DRY_API_KEY", "DRY_DATA", "DRY_GRADER", "PATH"]
    assert {"DRY_DATA", "HOME"} <= set(frozen["inherited_hashes"]) and "PATH" not in frozen["inherited_hashes"]
    assert frozen["python"] == str(Path(sys.executable).resolve())
    assert "DRY_API_KEY" in frozen["inherited_names"] and "DRY_API_KEY" not in frozen["inherited_hashes"]
    assert "sk-secret-1" not in text and "/data/one" not in text
    assert clean_run.digest("sk-secret-1")[:12] not in text

    def refused(name, value):
        with monkeypatch.context() as patch:
            patch.setenv(name, value) if value is not None else patch.delenv(name)
            with pytest.raises(SystemExit, match=f"frozen with.*: {name}$"):
                clean_run.main(args, harness)

    refused("DRY_DATA", "/data/two")
    refused("DRY_GRADER", "/graders/new")   # one that was not set is set now
    refused("HOME", str(tmp_path / "other-home"))
    with monkeypatch.context() as patch:  # another Python is not the frozen one
        patch.setattr(sys, "executable", str(tmp_path / "python"))
        with pytest.raises(SystemExit, match="the run was frozen on .*start it with that Python"):
            clean_run.main(args, harness)
    refused("DRY_API_KEY", None)
    assert not harness.log and not (root / clean_run.VOID).exists()
    # Another key under the same name is not seen, and not looked at; nor is another
    # PATH, which a new login shell has (the package reading PATH changes nothing).
    monkeypatch.setenv("DRY_API_KEY", "sk-secret-2")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    harness.kills = [("again", is_cmd("optimize"), "before")]
    with pytest.raises(Killed):
        clean_run.main(args, harness)


def test_changed_parts_void_the_run(world, tmp_path):
    root, harness = _started(world, tmp_path, "tuning", is_cmd("rescore"))
    parts = json.loads((root / "parts.json").read_text())
    (root / "parts.json").write_text(json.dumps({**parts, "val": parts["val"][:-1]}))
    ran = len(harness.log)
    _void(root, harness, argv(root, world, "tuning", rounds=1), "is not the parts the run froze")
    assert len(harness.log) == ran


def test_code_that_moved_voids_the_run_before_a_scoring_and_before_test(structure, world, tmp_path, monkeypatch):
    """The code is compared with the frozen commit before every step, not only after a
    search: at a scoring, and at `test`."""
    root, harness = _started(world, tmp_path, "tuning", is_cmd("rescore"))
    ran = len(harness.log)
    with monkeypatch.context() as patch:
        patch.setattr(clean_run_check, "code_problems", lambda checkout, commit: ["the code has uncommitted changes"])
        _void(root, harness, argv(root, world, "tuning", rounds=1),
              "the code is not the frozen commit: the code has uncommitted changes")
    assert len(harness.log) == ran
    done = tmp_path / "done"
    shutil.copytree(structure["root"], done, symlinks=True)
    for name in (clean_run.TEST, clean_run.TEST_STARTED):
        (done / name).unlink(missing_ok=True)
    monkeypatch.setattr(clean_run_check, "code_problems", lambda checkout, commit: ["code is at abc, not the frozen def"])
    harness = Harness()
    assert clean_run.main(["test", "--root", str(done)], harness) == 3 and not harness.log
    assert "the code is not the frozen commit" in json.loads((done / clean_run.VOID).read_text())["why"]


@pytest.mark.parametrize("search", ["round-1/propose", "round-1/tune/start"])
def test_a_search_killed_before_its_first_candidate_starts_again(world, tmp_path, search):
    """Such a search has nothing to go on from (the loop refuses to resume it): what it
    left is set aside, and the run is not stopped for good."""
    root, harness = tmp_path / "R", Harness()
    harness.kills = [("barely begun", is_cmd("optimize", search), "barely begun")]
    assert drive(argv(root, world, "structure", rounds=1), harness) == (0, 1)
    assert harness.fired == ["barely begun"] and not (root / clean_run.VOID).exists()
    assert clean_run.search_ended(root / search)
    aside = root / f"{search}-not-begun-1"
    assert [json.loads(line)["event"] for line in (aside / "journal.jsonl").read_text().splitlines()] == ["start"]
    again = [args for args in harness.log if args[0] == "optimize" and str(root / search) in args]
    assert len(again) == 1 and "--resume" not in again[0]


def test_one_driver_at_a_time_on_a_root(world, tmp_path):
    import fcntl

    root, harness = _started(world, tmp_path, "tuning", is_cmd("rescore"))
    ran = len(harness.log)
    held = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        for args in (argv(root, world, "tuning", rounds=1), ["test", "--root", str(root)]):
            with pytest.raises(SystemExit, match="another clean_run.py is working on"):
                clean_run.main(args, harness)
    finally:
        os.close(held)
    assert len(harness.log) == ran and not (root / clean_run.VOID).exists()
    # A driver that was killed holds nothing.
    other = subprocess.Popen(
        [sys.executable, "-c", "import fcntl, os, sys, time\n"
         "fcntl.flock(os.open(sys.argv[1], os.O_RDONLY), fcntl.LOCK_EX)\n"
         "print('held', flush=True)\ntime.sleep(600)", str(root)], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "held"
        with pytest.raises(SystemExit, match="another clean_run.py"):
            clean_run.main(argv(root, world, "tuning", rounds=1), harness)
    finally:
        other.kill()
        other.wait()
    harness.kills = [("stop again", is_cmd("rescore"), "before")]
    with pytest.raises(Killed):
        clean_run.main(argv(root, world, "tuning", rounds=1), harness)
    assert sorted(p.name for p in root.iterdir() if "lock" in p.name) == []


def test_a_neighbours_claude_memory_is_not_this_runs(tmp_path):
    """Claude Code names a project by its folder with every other character as ``-``, so
    a root's name can start a neighbour's (``v12``, ``v1-b``)."""
    root = tmp_path / "t" / "v1"
    (root / "round-2" / "propose").mkdir(parents=True)
    slug = clean_run_check.claude_slug

    def mine(path):
        return clean_run_check.of_this_root(slug(path), root)
    assert mine(root) and mine(root / "round-2") and mine(root / "round-2" / "propose")
    assert not mine(tmp_path / "t" / "v12") and not mine(tmp_path / "t" / "v12" / "round-2")
    assert not mine(tmp_path / "t") and not mine(tmp_path / "other")
    # A neighbour whose name reads as a folder of this root: it is there, so it is its own.
    (tmp_path / "t" / "v1-b" / "round-1").mkdir(parents=True)
    assert not mine(tmp_path / "t" / "v1-b") and not mine(tmp_path / "t" / "v1-b" / "round-1")
    # A folder of this root that is gone (no neighbour explains the name) counts as its.
    assert mine(root / "scratch" / "gone")
    # Through the check: only this root's memory is a leak.
    home = tmp_path / "claude"
    for path in (tmp_path / "t" / "v12", tmp_path / "t" / "v1-b"):
        (home / "projects" / slug(path) / "memory").mkdir(parents=True)
        (home / "projects" / slug(path) / "memory" / "MEMORY.md").write_text("theirs")
    held = home / "projects"
    assert [f.name for f in sorted(held.glob(f"{slug(root)}*")) if clean_run_check.of_this_root(f.name, root)] == []
    (held / slug(root / "round-2" / "propose") / "memory").mkdir(parents=True)
    assert [f.name for f in sorted(held.glob(f"{slug(root)}*")) if clean_run_check.of_this_root(f.name, root)] == [
        slug(root / "round-2" / "propose")]
    # A folder of this root with a neighbour's name: it is this root's, unless the
    # sessions kept there say they worked elsewhere.
    (root / "b").mkdir()
    theirs = held / slug(tmp_path / "t" / "v1-b")
    assert mine(root / "b") and not clean_run_check.sessions_elsewhere(theirs, root.resolve())
    (theirs / "s.jsonl").write_text(json.dumps({"type": "summary"}) + "\n" + json.dumps(
        {"cwd": str(tmp_path / "t" / "v1-b")}) + "\n")
    assert clean_run_check.sessions_elsewhere(theirs, root.resolve())
    (theirs / "s.jsonl").write_text(json.dumps({"cwd": str(root / "b")}) + "\n")
    assert not clean_run_check.sessions_elsewhere(theirs, root.resolve())


def test_the_check_reads_the_code(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), *args], capture_output=True, text=True,
                              check=True, env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
                                               "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
                                               "GIT_COMMITTER_NAME": "t",
                                               "GIT_COMMITTER_EMAIL": "t@example.com"}).stdout.strip()
    git("init", "-q")
    (tmp_path / "refactory" / "refactory_dsh").mkdir(parents=True)
    (tmp_path / "refactory" / "refactory_dsh" / "a.py").write_text("x = 1\n")
    git("add", "refactory")
    git("commit", "-q", "-m", "one")
    commit = git("rev-parse", "HEAD")
    monkeypatch.setattr(clean_run_check, "imported_from", lambda: tmp_path / "refactory" / "refactory_dsh")
    assert CODE_PROBLEMS(tmp_path, commit) == []
    assert any("not the frozen" in line for line in CODE_PROBLEMS(tmp_path, "0" * 40))
    (tmp_path / "notes.txt").write_text("not code")
    assert CODE_PROBLEMS(tmp_path, commit) == []
    (tmp_path / "refactory" / "sitecustomize.py").write_text("import os\n")
    assert any("1 untracked code file(s), e.g. refactory/sitecustomize.py" in line
               for line in CODE_PROBLEMS(tmp_path, commit))
    (tmp_path / "refactory" / "sitecustomize.py").unlink()
    (tmp_path / "refactory" / "refactory_dsh" / "a.py").write_text("x = 2\n")
    assert any("uncommitted changes" in line for line in CODE_PROBLEMS(tmp_path, commit))
    git("checkout", "-q", "--", ".")
    monkeypatch.setattr(clean_run_check, "imported_from", lambda: tmp_path.parent / "elsewhere")
    assert any("not from the frozen checkout" in line
               for line in CODE_PROBLEMS(tmp_path, commit))


def test_the_check_as_a_command(structure, capsys):
    root = structure["root"]
    settings = json.loads((root / clean_run.SETTINGS).read_text())
    args = ["--config", str(root / "round-1" / "propose" / "config.json"), "--root", str(root),
            "--project", str(root / "project"), "--original", "dry_pack/dry",
            "--checkout", settings["code"]["checkout"], "--commit", settings["code"]["commit"]]
    # In this shell's environment, not the search's: the homes are not the run's.
    assert clean_run_check.main(args) == 1
    out = capsys.readouterr().out
    assert "NOT CLEAN: REFACTORY_HOME" in out and out.strip().splitlines()[-1].startswith("VOID ")


def test_keep_rule():
    def scoring(*passed):
        return {f"v{n}": float(n in passed) for n in range(1, 9)}
    steady = [scoring(1, 2), scoring(1, 2), scoring(1, 2)]
    better = clean_run.gain([scoring(1, 2, 3, 4)] * 3, steady)
    assert (better["net_items"], better["noise_items"], better["above_noise"]) == (2.0, 0.0, True)
    assert better["higher"] == ["v3", "v4"] and better["lower"] == []
    # One item more on average, inside the noise of scorings that disagree.
    noisy = clean_run.gain([scoring(1, 2, 3), scoring(1, 2, 3, 4, 5), scoring(1)],
                           [scoring(1, 2), scoring(2, 6), scoring(1, 2)])
    assert noisy["net_items"] == 1.0 and noisy["noise_items"] > 1 / 1.5 and not noisy["above_noise"]
    assert not clean_run.gain(steady, steady)["above_noise"]
    # One scoring a side has no measured noise: never above it.
    once = clean_run.gain([scoring(1, 2, 3, 4)], [scoring(1)])
    assert once["net_items"] == 3.0 and once["noise_items"] is None and not once["above_noise"]
    # Only the items every scoring holds count.
    partial = clean_run.gain([{"v1": 1.0, "v2": 1.0}] * 2, [{"v1": 0.0}] * 2)
    assert partial["items"] == 1 and partial["net_items"] == 1.0
    worse = clean_run.gain(steady, [scoring(1, 2, 3)] * 3)
    assert clean_run.winner({"a": better, "b": noisy, "c": worse}) == "a"
    assert clean_run.winner({"b": noisy, "c": worse}) is None
    most = clean_run.gain([scoring(1, 2, 3, 4, 5)] * 3, steady)
    assert clean_run.winner({"a": better, "d": most}) == "d"


def test_a_gain_of_less_than_half_an_item_is_not_kept_even_without_noise():
    """A score that is a share of an item: scorings that agree measure no noise, and a
    rounding-size gain was above it."""
    start = [{"v1": 0.5, "v2": 1.0, "v3": 0.0}] * 3
    tiny = clean_run.gain([{"v1": 0.50005, "v2": 1.0, "v3": 0.0}] * 3, start)
    assert tiny["noise_items"] == 0.0 and tiny["higher"] == ["v1"] and not tiny["above_noise"]
    assert clean_run.winner({"a": tiny}) is None
    under = clean_run.gain([{"v1": 0.75, "v2": 1.0, "v3": 0.24}] * 3, start)
    assert under["net_items"] == 0.49 and not under["above_noise"]
    half = clean_run.gain([{"v1": 0.75, "v2": 1.0, "v3": 0.25}] * 3, start)
    assert half["net_items"] == 0.5 and half["above_noise"]


def test_the_floor_changes_no_decision_on_scores_of_0_and_1(monkeypatch):
    """Every outcome of three scorings a side of two 0/1 items: the same with and
    without the floor (a gain of a third of an item was never above the bar)."""
    import itertools

    def decisions() -> list[bool]:
        sides = [[{"a": float(x), "b": float(y)} for x, y in zip(bits[:3], bits[3:])]
                 for bits in itertools.product((0, 1), repeat=6)]
        return [clean_run.gain(cand, base)["above_noise"] for cand in sides for base in sides]

    with_floor = decisions()
    monkeypatch.setattr(clean_run, "FLOOR", 1e-9)
    assert with_floor == decisions() and any(with_floor) and not all(with_floor)


def test_tuned_results_in_memory(tmp_path):
    from refactory_dsh.optim import structure_memory as sm
    from refactory_dsh.optim.request.context import _structural_memory_lines

    entry = {"candidate": "c1", "edits": [{"op": "insert", "id": "look", "kind": "agent", "after": "prep"}],
             "added": [], "removed": [], "trial": {"outcome": "passed", "items": 1},
             "kept": "kept by the structure step", "per_item_effect": None}
    (plain,) = _structural_memory_lines([entry])
    assert "Status: passed the trial on 1 item(s)" in plain and "Tuned" not in plain
    assert sm.tuned_results(tmp_path) == {}
    (tmp_path / sm.ROUND_RESULT).write_text("not json")
    assert sm.tuned_results(tmp_path) == {}
    tuned = {"round": 2, "scores": [20.0, 21.0, 19.0], "start_scores": [20.0, 20.0, 22.0], "items": 38,
             "net_items": -0.667, "noise_items": 1.2, "bar": 1.5, "above_noise": False, "confirm": None,
             "kept": False, "val_higher": 4, "val_lower": 5, "train_compared": 40,
             "train_fixed": ["t3", "old7"], "train_broken": ["t9"],
             "checkers": {"look_check": {"proceed": 30, "reloop": 12}}}
    (tmp_path / sm.ROUND_RESULT).write_text(json.dumps({"round": 2, "changes": {"c1": tuned, "c2": 5}}))
    assert sm.tuned_results(tmp_path) == {"c1": tuned}
    (line,) = _structural_memory_lines([{**entry, "tuned": tuned}])
    assert line.endswith(
        "Untuned, in its own round: passed the trial on 1 item(s); kept by the structure step; "
        "not scored (trial run only). Tuned, round 2 (it and its start tuned the same way, each "
        "winner scored 3 times on the 38 val items): it scored 20, 21, 19; the start 20, 20, 22; "
        "net -0.667 items, noise 1.2 (above the keep rule's 1.5 x noise: no); not kept; val items "
        "higher 4, lower 5; on the 40 train items both tuned pipelines were scored on: fixed t3, "
        "old7; broken t9; step `look_check` answered: proceed 30, reloop 12.")
    won = {**tuned, "kept": True, "above_noise": True, "net_items": 5.0, "confirm": {
        "scores": [25.0, 26.0, 25.0], "start_scores": [20.0, 21.0, 20.0], "net_items": 5.0,
        "noise_items": 0.5, "above_noise": True}}
    text = sm.tuned_text(won)
    assert ("fresh scorings to confirm: it scored 25, 26, 25; the start 20, 21, 20; net 5 items, "
            "noise 0.5 (above the keep rule's 1.5 x noise: yes); kept as the next round's start") in text
    # An entry with a tuned result names items, with or without a per-item effect.
    assert sm.names_items([{**entry, "tuned": tuned}]) and not sm.names_items([entry])
    # An earlier run's train item that is no train item of this run is shown keyed.
    keyed = sm.key_val_items([{**entry, "run": "/r/round-1/propose", "tuned": tuned}],
                             lambda item: f"key-{item}", {"t3", "t9"})
    assert keyed[0]["tuned"]["train_fixed"] == ["t3", "key-old7"]
    assert keyed[0]["tuned"]["train_broken"] == ["t9"]
    assert sm.key_val_items([{**entry, "tuned": tuned}], str, None)[0]["tuned"] == tuned


def test_an_earlier_round_is_read_with_its_tuned_results(structure, tmp_path):
    from refactory_dsh.history import structural_history_from_paths
    from refactory_dsh.optim import session_memory

    propose = structure["root"] / "round-1" / "propose"
    kept = structure["report"]["rounds"][0]["kept"]
    entries = structural_history_from_paths([propose], every=True)
    tuned = {e["candidate"]: e.get("tuned") for e in entries if e.get("candidate")}
    assert tuned[kept]["kept"] and tuned[kept]["scores"] == [4.0] * 3
    assert sum(1 for value in tuned.values() if value) == 3
    # A run with no such file reads as before.
    bare = tmp_path / "bare"
    shutil.copytree(propose, bare)
    (bare / "round_result.json").unlink()
    assert not any("tuned" in e for e in structural_history_from_paths([bare], every=True))
    # What an earlier session submitted is said with it too.
    result = next(e for e in entries if e.get("candidate") == kept)
    lines = session_memory._session_lines(  # noqa: SLF001
        {"session": 1, "run": str(propose), "reopened": False, "parent": "p", "tries": [],
         "no_change": None, "submitted": result["edits"], "result": result, "notes": ""}, "earlier/earlier-1/1")
    (said,) = [line for line in lines if line.startswith("- it submitted")]
    assert "Untuned, in its own round:" in said and "Tuned, round 1" in said
    assert "kept as the next round's start" in said


def test_commands_run_as_refactory(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(SCRIPTS.parent)}
    assert "--runs-root" in clean_run.cli_runner(["optimize", "--help"], env, tmp_path)
    with pytest.raises(SystemExit, match=r"refactory optimize no-such/mode failed \(\d+\)"):
        clean_run.cli_runner(["optimize", "no-such/mode"], env, tmp_path)


def child_main() -> int:
    """One driver in its own process, with the scripted model (`test_two_runs_at_once`)."""
    with pytest.MonkeyPatch.context() as patch:
        patched(patch)
        return clean_run.main(sys.argv[1:], Harness())


def test_two_runs_at_once_share_nothing_writable(world, tmp_path):
    import tempfile

    # (A temp folder of its own with a short path: an op's process is reached through a
    # socket under it, and a socket's path has a length limit.)
    home, temp = tmp_path / "home", Path(tempfile.mkdtemp(prefix="cr-", dir="/tmp"))
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("REFACTORY_")}
    env.update(HOME=str(home), TMPDIR=str(temp), XDG_CACHE_HOME=str(home / ".cache"),
               PYTHONPATH=os.pathsep.join([str(SCRIPTS.parent), str(Path(__file__).parent)]),
               PYTHONDONTWRITEBYTECODE="1")
    before = {str(p): p.read_bytes() for p in sorted(world.rglob("*")) if p.is_file()}
    roots = {"structure": tmp_path / "a" / "R", "tuning": tmp_path / "b" / "R"}
    children = {arm: subprocess.Popen(
        [sys.executable, "-c", "import sys, test_clean_run; sys.exit(test_clean_run.child_main())",
         *argv(root, world, arm, rounds=1)], env=env, cwd=tmp_path, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True) for arm, root in roots.items()}
    for arm, child in children.items():
        out, err = child.communicate(timeout=600)
        assert child.returncode == 0, (arm, err[-3000:])
    for root in roots.values():
        report = json.loads((root / clean_run.REPORT).read_text())
        assert report["done"] and not (root / clean_run.VOID).exists()
    # Nothing was written beside the two roots: not in the home, not in the temp folder,
    # not in the project the run was started from.
    assert [str(p) for p in home.rglob("*") if p.is_file()] == []
    left = [str(p) for p in temp.rglob("*") if p.is_file()]
    shutil.rmtree(temp)
    assert left == []
    assert {str(p): p.read_bytes() for p in sorted(world.rglob("*")) if p.is_file()} == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a", "b", "home"]


def test_the_proposer_s_model_calls_are_the_calls_it_made(tmp_path):
    """A call of the trace is one; a session is as many as its transcript holds, not the
    trace's one line, and one a stop cut off (no line in the trace) counts what it made; a
    line that says how something ended is no call."""
    def session(number, *ids, torn=""):
        workers = tmp_path / f"proposer/sessions/{number}/.refactory/workers"
        workers.mkdir(parents=True)
        (workers / "worker-a.json").write_text("{}")
        if ids:
            (workers / "worker-a.transcript.jsonl").write_text("".join(
                json.dumps(event) + "\n" for event in (
                    {"type": "system"}, *({"type": "assistant", "message": {"id": i}} for i in ids),
                    {"type": "user", "message": {}}, {"type": "result"})) + torn)

    (tmp_path / "optimizer_trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
        {"kind": "analyst_failure", "prompt": "p"}, {"kind": "proposal", "prompt": "p"},
        {"kind": "agentic_session", "session": "proposer/sessions/1"},
        {"kind": "agentic_session", "session": "proposer/sessions/2"},
        {"kind": "repair_outcome", "accepted": True})))
    session(1, "m1", "m1", "m2", "m3")   # three calls: one message came in two parts
    session(2)                           # a backend that keeps no transcript
    assert clean_run.used(tmp_path)["proposer_model_calls"] == 2 + 3 + 1
    session(3, "m4", "m5", torn='{"type": "assis')   # cut off: in no line of the trace
    assert clean_run.used(tmp_path)["proposer_model_calls"] == 2 + 3 + 1 + 2
    assert clean_run.used(tmp_path)["analyst_model_calls"] == 1
