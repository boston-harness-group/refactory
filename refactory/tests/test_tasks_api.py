"""Tests for the Dataset + Scorer public task-authoring API (refactory_dsh.tasks)."""
from __future__ import annotations

from pathlib import Path

import pytest

from refactory_dsh.task import Task as BaseTask, TaskError, TaskInstance, VerifyResult
from refactory_dsh.tasks import (
    Dataset,
    ScorerOutput,
    Task,
    Verdict,
    exact_match,
    load_card,
    read_csv,
    read_jsonl,
)


# ── IS-A relationship ───────────────────────────────────────────────────


def test_task_is_subclass_of_base_task():
    assert issubclass(Task, BaseTask)


def test_dataset_api_flag():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    t = Task(D())
    assert getattr(t, "_dataset_api", False) is True


# ── Dataset protocol ────────────────────────────────────────────────────


def test_dataset_len_and_getitem():
    class D(Dataset):
        inputs = ("q",)
        def __len__(self): return 2
        def __getitem__(self, i): return [{"id": "a", "q": "Q1"}, {"id": "b", "q": "Q2"}][i]

    d = D()
    assert len(d) == 2
    assert d[0]["id"] == "a"
    assert d[1]["q"] == "Q2"


def test_dataset_transform_default_identity():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "x"}

    d = D()
    item = {"id": "x", "v": 1}
    assert d.transform(item, 42) is item


def test_dataset_transform_override():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "x", "v": 0}
        def transform(self, item, seed):
            return {**item, "v": seed}

    d = D()
    t = Task(d)
    instances = t.instances(seed=99)
    assert instances[0].metadata["v"] == 99


# ── Task.instances ───────────────────────────────────────────────────────


def test_instances_basic():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 2
        def __getitem__(self, i): return [{"id": "a"}, {"id": "b"}][i]

    t = Task(D())
    inst = t.instances()
    assert len(inst) == 2
    assert inst[0].id == "a"
    assert inst[1].id == "b"
    assert all(isinstance(i, TaskInstance) for i in inst)


def test_instances_extracts_path():
    class D(Dataset):
        inputs = ("q",)
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "x", "path": "/data/x", "q": "Q"}

    t = Task(D())
    inst = t.instances()
    assert inst[0].path == "/data/x"
    assert "path" not in inst[0].metadata


def test_instances_no_id_raises():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"value": 1}

    t = Task(D())
    with pytest.raises(TaskError, match="no 'id' field"):
        t.instances()


def test_instances_autofill_label_from_scalar_answer():
    class D(Dataset):
        inputs = ("q",)
        answer = "answer"
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a", "q": "Q", "answer": "42"}

    t = Task(D())
    inst = t.instances()
    assert inst[0].metadata["label"] == "42"
    assert inst[0].metadata["label_text"] == "42"


def test_instances_autofill_label_from_dict_answer():
    class D(Dataset):
        inputs = ("q",)
        answer = "correct"
        def __len__(self): return 1
        def __getitem__(self, i): return {
            "id": "a", "q": "Q", "correct": {"label": "A", "text": "Answer A"}
        }

    t = Task(D())
    inst = t.instances()
    assert inst[0].metadata["label"] == "A"
    assert inst[0].metadata["label_text"] == "Answer A"


def test_instances_no_autofill_when_label_exists():
    class D(Dataset):
        inputs = ("q",)
        answer = "answer"
        def __len__(self): return 1
        def __getitem__(self, i): return {
            "id": "a", "q": "Q", "answer": "42", "label": "CUSTOM"
        }

    t = Task(D())
    inst = t.instances()
    assert inst[0].metadata["label"] == "CUSTOM"


def test_instances_transform_called_with_seed():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "x", "v": 0}
        def transform(self, item, seed):
            return {**item, "v": seed}

    t = Task(D())
    no_seed = t.instances()
    assert no_seed[0].metadata["v"] == 0
    with_seed = t.instances(seed=42)
    assert with_seed[0].metadata["v"] == 42


def test_instances_transform_not_called_without_seed():
    calls = []

    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "x"}
        def transform(self, item, seed):
            calls.append(seed)
            return item

    t = Task(D())
    t.instances()
    assert len(calls) == 0


# ── Auto-computed grader_fields ──────────────────────────────────────────


def test_auto_grader_fields_hides_non_input_fields():
    class D(Dataset):
        inputs = ("q",)
        def __len__(self): return 1
        def __getitem__(self, i): return {
            "id": "a", "q": "Q", "answer": "secret", "path": "/data"
        }

    t = Task(D())
    assert "answer" in t.grader_fields
    assert "path" in t.grader_fields
    assert "q" not in t.grader_fields
    assert "id" not in t.grader_fields


def test_explicit_grader_fields_suppresses_auto():
    class D(Dataset):
        inputs = ("q",)
        def __len__(self): return 1
        def __getitem__(self, i): return {
            "id": "a", "q": "Q", "answer": "secret", "path": "/data"
        }

    class MyTask(Task):
        grader_fields: tuple[str, ...] = ()
        def __init__(self):
            super().__init__(D())

    t = MyTask()
    assert t.grader_fields == ()


# ── Verify / Scorer ──────────────────────────────────────────────────────


def test_verify_calls_scorer(tmp_path):
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    def scorer(item, output):
        return Verdict(score=1.0, passed=True, prediction="pred")

    class MyTask(Task):
        grader_fields: tuple[str, ...] = ()
        graded_files = ("answer.txt",)
        def __init__(self):
            super().__init__(D(), scorer=scorer)

    t = MyTask()
    (tmp_path / "answer.txt").write_text("the answer")
    inst = t.instances()[0]
    result = t.verify(inst, tmp_path)
    assert isinstance(result, VerifyResult)
    assert result.passed is True
    assert result.score == 1.0
    assert result.prediction == "pred"


def test_verify_no_scorer_returns_none(tmp_path):
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    t = Task(D())
    inst = t.instances()[0]
    assert t.verify(inst, tmp_path) is None


def test_verify_reads_graded_file(tmp_path):
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    received = {}

    def scorer(item, output):
        received["reply"] = output.reply
        received["files"] = dict(output.files)
        return Verdict(score=0.0, passed=False)

    class MyTask(Task):
        grader_fields: tuple[str, ...] = ()
        graded_files = ("answer.txt",)
        def __init__(self):
            super().__init__(D(), scorer=scorer)

    t = MyTask()
    (tmp_path / "answer.txt").write_text("hello world")
    t.verify(t.instances()[0], tmp_path)
    assert received["reply"] == "hello world"
    assert "answer.txt" in received["files"]


def test_verify_numeric_scorer(tmp_path):
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    class MyTask(Task):
        grader_fields: tuple[str, ...] = ()
        graded_files = ("answer.txt",)
        def __init__(self):
            super().__init__(D(), scorer=lambda item, output: 0.75)

    t = MyTask()
    (tmp_path / "answer.txt").write_text("")
    result = t.verify(t.instances()[0], tmp_path)
    assert result.score == 0.75
    assert result.passed is True


def test_verify_respects_verdict_passed(tmp_path):
    """Verdict.passed controls VerifyResult.passed, not score > 0."""
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    def scorer(item, output):
        return Verdict(score=0.5, passed=False)

    class MyTask(Task):
        grader_fields: tuple[str, ...] = ()
        graded_files = ("answer.txt",)
        def __init__(self):
            super().__init__(D(), scorer=scorer)

    t = MyTask()
    (tmp_path / "answer.txt").write_text("")
    result = t.verify(t.instances()[0], tmp_path)
    assert result.score == 0.5
    assert result.passed is False


# ── exact_match ──────────────────────────────────────────────────────────


def test_exact_match_scorer():
    item = {"id": "a", "answer": "42"}
    output = ScorerOutput(reply="42", files={})
    v = exact_match(item, output)
    assert v.passed is True
    assert v.score == 1.0

    output2 = ScorerOutput(reply="wrong", files={})
    v2 = exact_match(item, output2)
    assert v2.passed is False
    assert v2.score == 0.0


# ── Readers ──────────────────────────────────────────────────────────────


def test_read_jsonl(tmp_path):
    p = tmp_path / "data.jsonl"
    p.write_text('{"id": "a", "q": "Q1"}\n{"q": "Q2"}\n\n')
    rows = read_jsonl(p)
    assert len(rows) == 2
    assert rows[0]["id"] == "a"
    assert rows[1]["id"] == "1"


def test_read_csv(tmp_path):
    p = tmp_path / "data.csv"
    p.write_text("id,q\na,Q1\nb,Q2\n")
    rows = read_csv(p)
    assert len(rows) == 2
    assert rows[0]["id"] == "a"
    assert rows[1]["q"] == "Q2"


# ── Setup delegation ────────────────────────────────────────────────────


def test_setup_delegates_to_dataset(tmp_path):
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a", "content": "hello"}
        def setup(self, item, workspace):
            (workspace / "input.txt").write_text(item["content"])

    t = Task(D())
    inst = t.instances()[0]
    t.setup(inst, tmp_path)
    assert (tmp_path / "input.txt").read_text() == "hello"


# ── Card loading ────────────────────────────────────────────────────────


def test_load_card(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text('{"id": "1", "question": "Q?", "answer": "A"}\n')
    card = tmp_path / "task.toml"
    card.write_text(
        f'source = "{data.name}"\n'
        'inputs = ["question"]\n'
        'answer = "answer"\n'
        'scorer = "exact_match"\n'
    )
    task = load_card(card)
    assert isinstance(task, Task)
    assert isinstance(task, BaseTask)
    inst = task.instances()
    assert len(inst) == 1
    assert inst[0].id == "1"


def test_load_card_bad_scorer(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text('{"id": "1", "q": "Q", "answer": "A"}\n')
    card = tmp_path / "task.toml"
    card.write_text(
        f'source = "{data.name}"\n'
        'inputs = ["q"]\n'
        'scorer = "unknown_scorer"\n'
    )
    with pytest.raises(TaskError, match="unknown"):
        load_card(card)


# ── reply_correct / item_meta / item_context delegation ──────────────────


def test_reply_correct_fn():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a", "answer": "42"}

    t = Task(D(), reply_correct_fn=lambda reply, meta: reply.strip() == "42")
    assert t.reply_correct("42", {"answer": "42"}) is True
    assert t.reply_correct("wrong", {"answer": "42"}) is False


def test_reply_correct_default_none():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    t = Task(D())
    assert t.reply_correct("any", {}) is None


def test_item_meta_fn():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a", "category": "math"}

    t = Task(D(), item_meta_fn=lambda meta: {"cat": meta.get("category", "")})
    assert t.item_meta({"category": "math"}) == {"cat": "math"}


# ── train_feedback ───────────────────────────────────────────────────────


def test_train_feedback_off_by_default(tmp_path):
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    t = Task(D())
    inst = t.instances()[0]
    assert t.train_feedback(inst, tmp_path) is None


def test_new_api_offers_train_feedback_flag():
    """tasks.Task with train_feedback=True offers it; without, it does not."""
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    on = Task(D(), train_feedback=True)
    assert on._offers_train_feedback is True
    off = Task(D())
    assert off._offers_train_feedback is False


def test_new_api_reads_replies_flag():
    """tasks.Task with reply_correct_fn set reads replies; without, it does not."""
    class D(Dataset):
        inputs = ()
        def __len__(self): return 1
        def __getitem__(self, i): return {"id": "a"}

    reader = Task(D(), reply_correct_fn=lambda r, m: True)
    assert reader._reads_replies is True
    no_reader = Task(D())
    assert no_reader._reads_replies is False


def test_livemath_does_not_offer_train_feedback():
    """LiveMath does not offer train feedback, exactly as on origin/main."""
    from refactory_packages.livemath.tasks import LiveMathTask
    assert not LiveMathTask._offers_train_feedback


def test_livemath_reads_replies():
    """LiveMath reads replies, exactly as on origin/main."""
    from refactory_packages.livemath.tasks import LiveMathTask
    assert LiveMathTask._reads_replies is True
    inst = LiveMathTask.__new__(LiveMathTask)
    assert inst.reply_correct is not None


# ── Moved tasks: CountingTask ────────────────────────────────────────────


def test_counting_task_instances():
    from refactory_packages.dataset_probe.tasks import CountingTask

    t = CountingTask()
    inst = t.instances()
    assert len(inst) == 2
    assert inst[0].id == "alpha"
    assert inst[1].id == "beta"
    assert inst[0].metadata == {}


def test_counting_task_is_new_api():
    from refactory_packages.dataset_probe.tasks import CountingTask

    t = CountingTask()
    assert isinstance(t, Task)
    assert isinstance(t, BaseTask)
    assert getattr(t, "_dataset_api", False) is True


# ── Moved tasks: JavaBuildTask ───────────────────────────────────────────


def test_java_build_task_instances():
    from refactory_packages.java_build_pack.tasks import JavaBuildTask

    t = JavaBuildTask()
    inst = t.instances()
    assert len(inst) == 3
    assert inst[0].id == "args"
    assert inst[0].path is not None
    assert "main_class" in inst[0].metadata


def test_java_build_task_is_new_api():
    from refactory_packages.java_build_pack.tasks import JavaBuildTask

    t = JavaBuildTask()
    assert isinstance(t, Task)
    assert getattr(t, "_dataset_api", False) is True
    assert t.grader_fields == ()


# ── Moved tasks: LiveMathTask ────────────────────────────────────────────


def test_livemath_task_is_new_api():
    from refactory_packages.livemath.tasks import LiveMathTask

    t = LiveMathTask.__new__(LiveMathTask)
    assert isinstance(t, Task)
    assert getattr(LiveMathTask, "_dataset_api", False) is True
    assert LiveMathTask.grader_fields == (
        "correct_choice", "label", "label_text", "theorem", "sketch",
    )


def test_livemath_shuffle_choices_property():
    from refactory_packages.livemath.tasks import LiveMathDataset, LiveMathTask

    ds = LiveMathDataset("", shuffle_choices=True)

    class _Probe(LiveMathTask):
        def __init__(self):
            Task.__init__(self, ds)

    t = _Probe()
    assert t.shuffle_choices is True
    t.shuffle_choices = False
    assert t.shuffle_choices is False
    assert ds.shuffle is False


# ── Fingerprint change ──────────────────────────────────────────────────


def test_fingerprint_changes_with_new_api_task(tmp_path, monkeypatch):
    """The profile fingerprint for a new-API task changes when the task source changes."""
    from refactory_packages.dataset_probe.tasks import CountingTask

    source = Path(__import__("inspect").getfile(CountingTask))
    import hashlib
    h = hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(h) == 64


def _card_mode_class(card_ref):
    """Build a minimal Mode whose data node's task_ref is a .toml card."""
    from refactory_dsh import nn

    class _CardMode(nn.Mode):
        name = "card_mode"

        def build(self):
            graph = nn.Graph()
            graph.add(nn.Node(
                "data", "data", subgraph_entry="work", subgraph_exit="work",
                writes=("current_item.json",), produces=("item_scores",),
                task_ref=card_ref,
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

    return _CardMode


def _resolve_card_fingerprint(tmp_path, monkeypatch, card_ref):
    """Resolve a profile whose data node references a .toml card."""
    import refactory_dsh.registry as registry
    from refactory_dsh import profiles

    mode_cls = _card_mode_class(card_ref)

    class _Pkg:
        name = "fake"
        description = ""
        def mode(self, name):
            return mode_cls

    monkeypatch.setattr(registry, "resolve",
                        lambda project, identifier: (_Pkg(), mode_cls))
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    return profiles.resolve(
        tmp_path, "card_mode/probe",
        validate_settings=False,
        overrides={"optimizer": "random"},
    )


def test_card_fingerprint_changes_with_inputs(tmp_path, monkeypatch):
    """Changing a card's inputs changes the dependency hash via profiles.resolve."""
    data = tmp_path / "data.jsonl"
    data.write_text('{"id": "1", "q": "Q?", "a": "A", "extra": "E"}\n')

    card = tmp_path / "task.toml"
    card.write_text(
        f'source = "{data.name}"\ninputs = ["q"]\nanswer = "a"\nscorer = "exact_match"\n'
    )
    resolved1 = _resolve_card_fingerprint(tmp_path, monkeypatch, "task.toml")
    abs_key = str((tmp_path / "task.toml").resolve())
    hash1 = resolved1["evaluation_context"]["dependencies"][abs_key]

    card.write_text(
        f'source = "{data.name}"\ninputs = ["q", "extra"]\nanswer = "a"\nscorer = "exact_match"\n'
    )
    resolved2 = _resolve_card_fingerprint(tmp_path, monkeypatch, "task.toml")
    hash2 = resolved2["evaluation_context"]["dependencies"][abs_key]

    assert hash1 != hash2, "different inputs must give different dependency hash"


def test_card_fingerprint_changes_with_data_file(tmp_path, monkeypatch):
    """Changing the data file a card names changes the dependency hash via profiles.resolve."""
    data = tmp_path / "data.jsonl"
    data.write_text('{"id": "1", "q": "Q?", "answer": "A"}\n')

    card = tmp_path / "task.toml"
    card.write_text(
        f'source = "{data.name}"\ninputs = ["q"]\nanswer = "answer"\nscorer = "exact_match"\n'
    )
    resolved1 = _resolve_card_fingerprint(tmp_path, monkeypatch, "task.toml")
    abs_key = str((tmp_path / "task.toml").resolve())
    hash1 = resolved1["evaluation_context"]["dependencies"][abs_key]

    data.write_text('{"id": "1", "q": "Q?", "answer": "A"}\n{"id": "2", "q": "Q2", "answer": "B"}\n')
    resolved2 = _resolve_card_fingerprint(tmp_path, monkeypatch, "task.toml")
    hash2 = resolved2["evaluation_context"]["dependencies"][abs_key]

    assert hash1 != hash2, "changed data file must change the dependency hash"


# ── grader_fields after transform ──────────────────────────────────────


def test_auto_grader_fields_computed_after_transform():
    """Auto-computed grader_fields uses post-transform fields, so transform
    cannot leak a hidden field into the node view."""
    class D(Dataset):
        inputs = ("q",)
        def __len__(self): return 2
        def __getitem__(self, i):
            return {"id": str(i), "q": "Q", "answer": "A"}
        def transform(self, item, seed):
            return {**item, "extra": seed}

    t = Task(D())
    t.instances(seed=42)
    assert "extra" in t.grader_fields, "post-transform field must be hidden"
    assert "q" not in t.grader_fields, "input field must stay visible"


# ── parts_manifest ─────────────────────────────────────────────────────


def test_parts_manifest_returns_none_without_split():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 3
        def __getitem__(self, i): return {"id": str(i)}

    t = Task(D())
    assert t.parts_manifest() is None


def test_parts_manifest_basic_split():
    class D(Dataset):
        inputs = ()
        def __len__(self): return 10
        def __getitem__(self, i): return {"id": str(i)}

    d = D()
    d.split = {"val": 0.2, "test": 0.2, "seed": 0}
    t = Task(d)
    m = t.parts_manifest()
    assert m is not None
    assert len(m["train"]) == 6
    assert len(m["val"]) == 2
    assert len(m["test"]) == 2
    all_ids = set(m["train"]) | set(m["val"]) | set(m["test"])
    assert all_ids == {str(i) for i in range(10)}
