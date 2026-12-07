"""Per-item records (F6): every evaluated item gets a record an optimizer can read.

Tests that the extended ``make_item_record`` produces the required shape, that
records reach the optimizer via ``ProposalContext.item_records``, and that val/test
records never leak into optimizer context.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh import nn, task as task_module
from refactory_dsh import tasks as tasks_mod
from refactory_dsh.items import make_item_record
from refactory_dsh.loop import Loop, LoopConfig
from refactory_dsh.optim import Candidate

MODE = "holdout_probe/probe"
TASK_REF = "records_counting"
NAMES = ("alpha", "beta", "gamma", "delta")


class RecordsCounting(task_module.Task):
    """Four instances with label metadata, judged on whether the pass ran."""

    name = TASK_REF

    def instances(self) -> list[task_module.TaskInstance]:
        return [
            task_module.TaskInstance(id=name, metadata={"label": name.upper(), "label_text": f"Label for {name}"})
            for name in NAMES
        ]

    def verify(self, instance, workspace):
        if instance.id == "gamma":
            return task_module.VerifyResult(passed=False, score=0.0, details="gamma always fails")
        return task_module.VerifyResult(passed=True, score=1.0, details=f"predicted {instance.id}")


task_module.register_task(TASK_REF, RecordsCounting)


# ── test_item_record_shape ─────────────────────────────────────────────────

def test_item_record_shape():
    """The extended ``make_item_record`` has all required keys including F6 fields."""
    from refactory_dsh.task import VerifyResult
    record = make_item_record(
        "item-1",
        VerifyResult(passed=True, score=1.0, details="answer"),
        exchanges=[{"node": "agent", "prompt": "hello", "response": "world"}],
        prediction="answer",
        label="correct",
        label_text="Label text",
        fail_reason=None,
        metadata={"tag": "test"},
    )
    # All required keys are present.
    for key in ("id", "passed", "score", "exchanges", "prediction", "label",
                "label_text", "fail_reason", "error_kind", "error_text", "metadata"):
        assert key in record, f"missing key: {key}"
    assert record["id"] == "item-1"
    assert record["passed"] is True
    assert record["score"] == 1.0
    assert len(record["exchanges"]) == 1
    assert record["exchanges"][0]["node"] == "agent"
    assert record["prediction"] == "answer"
    assert record["label"] == "correct"
    assert record["metadata"] == {"tag": "test"}

    # Round-trips through JSON.
    restored = json.loads(json.dumps(record))
    assert restored == record


# ── test_walker_item_records ───────────────────────────────────────────────

def _probe_graph_for_records(task_ref: str) -> nn.Graph:
    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref=task_ref, writes=("current_item.json",), produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=("current_item.json",), writes=("seen.json",), produces=("seen",),
    ))
    graph.add(nn.Node(
        "finish", "op", call="loop_ops:write_best",
        writes=("best.json",), produces=("best",),
    ))
    graph.connect("data", "finish")
    return graph


class RecordsProbe(nn.Mode):
    """A scored mode bound to the RecordsCounting Task."""

    name = "records_probe"

    def build(self) -> nn.Graph:
        return _probe_graph_for_records(TASK_REF)

    def score(self, run: nn.RunResult) -> float:
        scores = [entry["score"] for entry in run.facts.get("item_scores", [])]
        return sum(scores) / len(scores) if scores else 0.0


def test_walker_item_records(tmp_path):
    """Walker evaluator produces per-item records with F6 fields."""
    from refactory_dsh.evaluators import WalkerEvaluator

    mode = RecordsProbe()
    state = mode.state_dict()
    evaluator = WalkerEvaluator(project=Path("."), max_steps=2000)
    workdir = tmp_path / "walk"
    result = evaluator.evaluate(mode, state, workdir)

    assert result.item_records, "no item records produced"
    assert (workdir / "item_records.json").exists(), "item_records.json not written"

    written = json.loads((workdir / "item_records.json").read_text())
    assert len(written) == len(result.item_records)

    ids = {r["id"] for r in result.item_records}
    assert ids == set(NAMES), f"expected all item ids, got {ids}"

    for record in result.item_records:
        assert "exchanges" in record
        assert "prediction" in record
        assert "label" in record
        assert "label_text" in record
        assert "fail_reason" in record
        assert "error_kind" in record
        assert "error_text" in record
        assert "metadata" in record
        assert isinstance(record["exchanges"], list)

    # Gamma fails verification; it should have a fail_reason.
    gamma = next(r for r in result.item_records if r["id"] == "gamma")
    assert gamma["passed"] is False
    assert gamma["fail_reason"] is not None
    assert "gamma always fails" in gamma["fail_reason"]
    assert gamma["label"] == "GAMMA"

    # Alpha passes; no fail_reason, has prediction.
    alpha = next(r for r in result.item_records if r["id"] == "alpha")
    assert alpha["passed"] is True
    assert alpha["fail_reason"] is None
    assert alpha["label"] == "ALPHA"


# ── test_records_reach_optimizer_train_only ─────────────────────────────────

def _patch_mode(mode_class):
    import contextlib
    import refactory_dsh.registry as registry

    class FakePackage:
        name = "fake"
        description = ""
        def mode(self, name):
            return mode_class

    @contextlib.contextmanager
    def patched():
        original = registry.resolve
        registry.resolve = lambda project, identifier: (FakePackage(), mode_class)
        try:
            yield
        finally:
            registry.resolve = original

    return patched()


def test_records_reach_optimizer_train_only(tmp_path):
    """Train records reach the optimizer via ProposalContext.item_records."""
    with _patch_mode(RecordsProbe):
        loop = Loop(
            MODE, LoopConfig(
                epochs=1, batch_size=1, optimizer="random", seed=1,
                runs_root=tmp_path / "run",
            ),
            project=Path("."),
        )
        loop.init()
        loop.forward()
        ctx = loop._context()

    assert ctx.item_records, "item_records should be non-empty for the parent candidate"
    for record in ctx.item_records:
        assert "exchanges" in record
        assert "prediction" in record
        assert "label" in record
        assert "fail_reason" in record


# ── test_val_test_records_never_reach_optimizer ────────────────────────────

def test_val_test_records_never_reach_optimizer(tmp_path):
    """Val and test records never appear in ProposalContext.item_records.

    The optimizer's ``item_records`` come from the loop's private train
    records storage.  Candidate no longer has a ``parts`` attribute, so
    ``candidate.parts["val"]`` is an AttributeError — the stronger invariant.
    """
    import json as _json

    with _patch_mode(RecordsProbe):
        # Write a manifest so a held-out evaluation can find items. No val part: the run
        # selects on train, so the train leader (the seed) is the context's parent.
        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text(_json.dumps({
            "train": list(NAMES[:2]),
            "test": list(NAMES[2:]),
        }))
        loop = Loop(
            MODE, LoopConfig(
                epochs=1, batch_size=1, optimizer="random", seed=1,
                runs_root=tmp_path / "run",
                parts_manifest=str(manifest_path),
            ),
            project=Path("."),
        )
        loop.init()
        loop.forward()

        # Evaluate the seed on test.
        seed = loop.population[0]
        loop._evaluate_part(seed, "test", None, None)

        ctx = loop._context()

    # Train records should be present.
    assert ctx.item_records, "item_records should contain train records"

    # Candidate has no `parts` attribute — the stronger invariant.
    assert not hasattr(seed, "parts"), (
        "Candidate should not have a 'parts' attribute"
    )

    # The context records must be exactly the train records from loop-private storage.
    train_records = list(loop._train_item_records.get(seed.id, []))
    assert ctx.item_records == train_records, (
        "context item_records must be exactly the train records, not val/test"
    )
    # The parts are disjoint, so a val id in the context is a leak.
    assert {r["id"] for r in ctx.item_records} == set(NAMES[:2])


# ── test_failed_item_record_has_full_shape ─────────────────────────────────

def test_failed_item_record_has_full_shape(tmp_path):
    """The spine's failed-item path produces a record with full shape.

    The failed_reason branch in command_end must produce exchanges, label,
    label_text, metadata, and fail_reason.  Reverting the parity fix makes
    the record bare (missing those fields).
    """
    from refactory_dsh.items import command_begin, command_end, record_exchange
    from refactory_dsh.nn.executor import CURRENT_ITEM, load_items

    # Build a graph with a data node bound to RecordsCounting.
    graph = _probe_graph_for_records(TASK_REF)
    data_node = None
    for node in graph.nodes.values():
        if node.kind == "data":
            data_node = node
            break
    assert data_node is not None

    workdir = tmp_path / "failed"
    workdir.mkdir(parents=True, exist_ok=True)
    task_module.write_subset(workdir, "train", 0.0)
    task_module.make_manifest(workdir, train_ids=list(NAMES))
    decl = {data_node.id: {
        "task_ref": data_node.task_ref,
        "produces": list(data_node.produces),
    }}
    (workdir / "declarations.json").write_text(json.dumps(decl))

    # Begin one item, write an exchange, then end with a failure.
    # With pass isolation, the exchange must be written to the pass directory
    # (where the subgraph runs), not the run-level workdir.
    from pathlib import Path
    begin_result = command_begin(data_node, workdir, 0)
    pass_dir = Path(begin_result["pass_dir"])
    record_exchange(pass_dir, "agent_node", "hello", "world")
    record = command_end(data_node, workdir, 0,
                         failed_reason="subgraph failed",
                         failed_kind="RuntimeError")

    # The record must have the full shape.
    assert record is not None
    for key in ("exchanges", "label", "label_text", "metadata", "fail_reason"):
        assert key in record, f"missing key: {key}"
    assert record["fail_reason"] == "subgraph failed"
    assert record["exchanges"] == [{"node": "agent_node", "prompt": "hello", "response": "world"}]
    assert record["label"] == "ALPHA"  # First item is "alpha" with label "ALPHA"
    assert isinstance(record["metadata"], dict)


# ── test_prediction_on_pass_and_fail ───────────────────────────────────────

def test_prediction_on_pass_and_fail(tmp_path):
    """Prediction uses VerifyResult.prediction when set; falls back to
    verdict.details on pass and '' on fail when the Task gives none.

    Reverting the prediction fix makes passing items use verdict.details
    regardless and failing items always get None/empty.
    """
    from refactory_dsh.items import command_begin, command_end
    from refactory_dsh.nn.executor import load_items

    graph = _probe_graph_for_records(TASK_REF)
    data_node = None
    for node in graph.nodes.values():
        if node.kind == "data":
            data_node = node
            break
    assert data_node is not None

    workdir = tmp_path / "pred"
    workdir.mkdir(parents=True, exist_ok=True)
    task_module.write_subset(workdir, "train", 0.0)
    task_module.make_manifest(workdir, train_ids=list(NAMES))
    decl = {data_node.id: {
        "task_ref": data_node.task_ref,
        "produces": list(data_node.produces),
    }}
    (workdir / "declarations.json").write_text(json.dumps(decl))

    # Alpha passes: prediction should be verdict.details ("predicted alpha")
    # since the Task sets no VerifyResult.prediction.
    command_begin(data_node, workdir, 0)
    alpha_record = command_end(data_node, workdir, 0)
    assert alpha_record["prediction"] == "predicted alpha", (
        f"passing item without Task prediction should use verdict.details, got {alpha_record['prediction']!r}"
    )

    # Gamma fails: prediction should be "" when Task gives none.
    command_begin(data_node, workdir, 2)
    gamma_record = command_end(data_node, workdir, 2)
    assert gamma_record["prediction"] == "", (
        f"failing item without Task prediction should get '', got {gamma_record['prediction']!r}"
    )


# ── test_prediction_from_task_on_fail ──────────────────────────────────────

class PredictionOnFailTask(task_module.Task):
    """A Task that sets VerifyResult.prediction on failure."""

    name = "pred_fail_task"

    def instances(self):
        return [
            task_module.TaskInstance(id="alpha", metadata={"label": "A"}),
            task_module.TaskInstance(id="beta", metadata={"label": "B"}),
        ]

    def verify(self, instance, workspace):
        if instance.id == "beta":
            return task_module.VerifyResult(
                passed=False, score=0.0,
                details="beta fails",
                prediction="beta_prediction",
            )
        return task_module.VerifyResult(
            passed=True, score=1.0,
            details="ok-alpha",
            prediction="alpha_prediction",
        )


task_module.register_task("pred_fail_task", PredictionOnFailTask)


def test_prediction_from_task_on_fail(tmp_path):
    """A failing item whose Task sets verdict.prediction has that prediction
    in the record, not ''.

    Reverting the VerifyResult.prediction read makes failing items always
    get prediction=''.
    """
    from refactory_dsh.items import command_begin, command_end
    from refactory_dsh import nn

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref="pred_fail_task", writes=("current_item.json",), produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=("current_item.json",), writes=("seen.json",), produces=("seen",),
    ))
    graph.connect("data", "data")  # not used, just need the nodes

    data_node = graph.nodes["data"]

    workdir = tmp_path / "pred_fail"
    workdir.mkdir(parents=True, exist_ok=True)
    task_module.write_subset(workdir, "train", 0.0)
    task_module.make_manifest(workdir, train_ids=["alpha", "beta"])
    decl = {data_node.id: {
        "task_ref": data_node.task_ref,
        "produces": list(data_node.produces),
    }}
    (workdir / "declarations.json").write_text(json.dumps(decl))

    # Alpha passes with Task-set prediction.
    command_begin(data_node, workdir, 0)
    alpha_record = command_end(data_node, workdir, 0)
    assert alpha_record["prediction"] == "alpha_prediction", (
        f"passing item should use Task prediction, got {alpha_record['prediction']!r}"
    )

    # Beta fails with Task-set prediction.
    command_begin(data_node, workdir, 1)
    beta_record = command_end(data_node, workdir, 1)
    assert beta_record["prediction"] == "beta_prediction", (
        f"failing item with Task prediction should use it, got {beta_record['prediction']!r}"
    )


# ── grader-only fields must not appear in item records (#880) ──────────────


class GraderFieldTask(task_module.Task):
    """A Task whose items carry grader-only fields."""

    name = "grader_field_probe"
    grader_fields = ("correct_choice", "theorem")

    def instances(self):
        return [
            task_module.TaskInstance(
                id="q1",
                metadata={
                    "question": "What is 2+2?",
                    "choices": [{"label": "A", "text": "3"}, {"label": "B", "text": "4"}],
                    "correct_choice": {"label": "B", "text": "4"},
                    "theorem": "arithmetic identity",
                },
            ),
        ]

    def verify(self, instance, workspace, **kwargs):
        return task_module.VerifyResult(passed=True, score=1.0)


task_module.register_task("grader_field_probe", GraderFieldTask)


def test_grader_fields_absent_from_item_record_metadata():
    """Item records must not carry the Task's grader-only fields in metadata (#880)."""
    from refactory_dsh.task import record_metadata

    task = GraderFieldTask()
    item = {"id": "q1", "question": "What?", "correct_choice": "B", "theorem": "thm"}
    meta = record_metadata(item, task)
    assert "correct_choice" not in meta
    assert "theorem" not in meta
    assert meta["question"] == "What?"
    assert "id" not in meta


def test_grader_fields_absent_from_walker_item_scores(tmp_path):
    """Walker item_scores fact must not contain grader-only fields (#880)."""
    from refactory_dsh.evaluators import WalkerEvaluator

    class GraderFieldProbe(nn.Mode):
        name = "grader_field_probe_mode"

        def build(self) -> nn.Graph:
            return _probe_graph_for_records("grader_field_probe")

        def score(self, run: nn.RunResult) -> float:
            scores = [e["score"] for e in run.facts.get("item_scores", [])]
            return sum(scores) / len(scores) if scores else 0.0

    mode = GraderFieldProbe()
    state = mode.state_dict()
    evaluator = WalkerEvaluator(project=Path("."), max_steps=2000)
    workdir = tmp_path / "walk"
    result = evaluator.evaluate(mode, state, workdir)

    assert result.item_records, "no item records"
    for record in result.item_records:
        meta = record.get("metadata") or {}
        assert "correct_choice" not in meta, \
            f"grader-only 'correct_choice' leaked into item record metadata: {meta}"
        assert "theorem" not in meta, \
            f"grader-only 'theorem' leaked into item record metadata: {meta}"

    facts = json.loads((workdir / "facts.json").read_text())
    for entry in facts.get("item_scores", []):
        meta = entry.get("metadata") or {}
        assert "correct_choice" not in meta, \
            f"grader-only 'correct_choice' leaked into facts.json item_scores: {meta}"
        assert "theorem" not in meta, \
            f"grader-only 'theorem' leaked into facts.json item_scores: {meta}"

    for path in workdir.rglob(".item_record.json"):
        record = json.loads(path.read_text())
        meta = record.get("metadata") or {}
        assert "correct_choice" not in meta, \
            f"grader-only 'correct_choice' leaked into {path}: {meta}"
        assert "theorem" not in meta, \
            f"grader-only 'theorem' leaked into {path}: {meta}"


def test_grader_fields_absent_from_spine_item_scores(tmp_path):
    """Spine command_end must not write grader-only fields into records (#880)."""
    from refactory_dsh.items import command_begin, command_end
    from refactory_dsh import nn

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        task_ref="grader_field_probe", writes=("current_item.json",),
        produces=("item_scores",),
    ))
    graph.add(nn.Node(
        "work", "op", call="loop_ops:record_item",
        reads=("current_item.json",), writes=("seen.json",), produces=("seen",),
    ))
    graph.connect("data", "data")

    data_node = graph.nodes["data"]
    workdir = tmp_path / "spine"
    workdir.mkdir(parents=True, exist_ok=True)
    task_module.write_subset(workdir, "train", 0.0)
    task_module.make_manifest(workdir, train_ids=["q1"])
    decl = {data_node.id: {
        "kind": "data",
        "task_ref": data_node.task_ref,
        "produces": list(data_node.produces),
        "data": {"task_ref": data_node.task_ref},
    }}
    (workdir / ".refactory").mkdir(parents=True, exist_ok=True)
    (workdir / ".refactory" / "declarations.json").write_text(json.dumps(decl))

    command_begin(data_node, workdir, 0)
    record = command_end(data_node, workdir, 0)
    meta = record.get("metadata") or {}
    assert "correct_choice" not in meta, \
        f"grader-only 'correct_choice' leaked into spine record: {meta}"
    assert "theorem" not in meta, \
        f"grader-only 'theorem' leaked into spine record: {meta}"

    facts = json.loads((workdir / "facts.json").read_text())
    for entry in facts.get("item_scores", []):
        meta = entry.get("metadata") or {}
        assert "correct_choice" not in meta, \
            f"grader-only field leaked into facts.json: {meta}"


# ── card-task auto-derived label/label_text in grader_fields ───────────

class _AutoLabelDataset(tasks_mod.Dataset):
    """Dataset whose answer field triggers auto-derived label/label_text."""

    inputs = ("question",)
    answer = "answer"

    def __len__(self):
        return 2

    def __getitem__(self, index):
        items = [
            {"id": "q0", "question": "What is 1+1?", "answer": "2"},
            {"id": "q1", "question": "What is 2+2?", "answer": "4"},
        ]
        return items[index]


def _make_auto_label_task():
    return tasks_mod.Task(_AutoLabelDataset())


def test_card_task_grader_fields_include_label_before_instances():
    """A freshly constructed card task with an answer field must have label and
    label_text in grader_fields without calling instances() first."""
    t = _make_auto_label_task()
    assert "label" in t.grader_fields, (
        f"label missing from grader_fields before instances(): {t.grader_fields}")
    assert "label_text" in t.grader_fields, (
        f"label_text missing from grader_fields before instances(): {t.grader_fields}")
    assert "answer" in t.grader_fields
    t.instances()
    assert t.grader_fields == ("answer", "label", "label_text")


def test_card_task_node_item_hides_gold_fields():
    """node_item on a card-task item (fresh Task, no instances() call) must strip
    answer, label, and label_text."""
    from refactory_dsh.task import node_item

    t = _make_auto_label_task()
    item = {"id": "q0", "question": "What is 1+1?", "answer": "2",
            "label": "2", "label_text": "2"}
    visible = node_item(item, t)
    for field in ("answer", "label", "label_text"):
        assert field not in visible, \
            f"grader-only '{field}' leaked through node_item: {visible}"
    assert visible["question"] == "What is 1+1?"


def test_card_task_record_metadata_hides_gold_fields():
    """record_metadata on a card-task item (fresh Task, no instances() call) must
    strip answer, label, and label_text."""
    from refactory_dsh.task import record_metadata

    t = _make_auto_label_task()
    item = {"id": "q0", "question": "What is 1+1?", "answer": "2",
            "label": "2", "label_text": "2"}
    meta = record_metadata(item, t)
    for field in ("answer", "label", "label_text"):
        assert field not in meta, \
            f"grader-only '{field}' leaked through record_metadata: {meta}"
    assert meta["question"] == "What is 1+1?"


CARD_TASK_REF = "_auto_label_probe"


class _AutoLabelProbeTask(tasks_mod.Task):
    name = CARD_TASK_REF

    def __init__(self):
        super().__init__(_AutoLabelDataset())


task_module.register_task(CARD_TASK_REF, _AutoLabelProbeTask)


def test_card_task_walker_hides_gold_fields(tmp_path):
    """Walker end-to-end: current_item.json and .item_record.json for a card task
    must not contain answer, label, or label_text."""
    from refactory_dsh.evaluators import WalkerEvaluator

    class AutoLabelProbe(nn.Mode):
        name = "auto_label_probe_mode"

        def build(self) -> nn.Graph:
            return _probe_graph_for_records(CARD_TASK_REF)

        def score(self, run: nn.RunResult) -> float:
            scores = [e["score"] for e in run.facts.get("item_scores", [])]
            return sum(scores) / len(scores) if scores else 0.0

    mode = AutoLabelProbe()
    state = mode.state_dict()
    evaluator = WalkerEvaluator(project=Path("."), max_steps=2000)
    workdir = tmp_path / "walk"
    result = evaluator.evaluate(mode, state, workdir)

    gold_fields = {"answer", "label", "label_text"}
    for ci_path in workdir.rglob("current_item.json"):
        ci = json.loads(ci_path.read_text())
        leaked = gold_fields & set(ci)
        assert not leaked, f"gold fields {leaked} in {ci_path.relative_to(workdir)}: {ci}"

    for rec_path in workdir.rglob(".item_record.json"):
        record = json.loads(rec_path.read_text())
        meta = record.get("metadata") or {}
        leaked = gold_fields & set(meta)
        assert not leaked, \
            f"gold fields {leaked} in {rec_path.relative_to(workdir)} metadata: {meta}"
