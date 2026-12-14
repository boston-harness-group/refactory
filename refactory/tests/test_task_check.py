"""Tests for refactory task check (refactory_dsh.task_check).

Each test exercises the real command_begin/command_end path through synthetic
tasks under tests/fixtures.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from refactory_dsh.task import TaskInstance, VerifyResult
from refactory_dsh.tasks import Dataset, ScorerOutput, Task, Verdict, exact_match
from refactory_dsh.task_check import (
    LABEL_IMBALANCE_RATIO,
    CheckReport,
    CheckResult,
    check_determinism,
    check_ids_and_split,
    check_label_balance,
    check_leaks,
    check_reference_scoring,
    run_checks,
)


# ── helpers ──────────────────────────────────────────────────────────────

_COUNTER = 0


def _unique_name() -> str:
    global _COUNTER
    _COUNTER += 1
    return f"tc_{_COUNTER}"


def _make_registered_task(
    rows,
    *,
    scorer=exact_match,
    inputs=("question",),
    answer="answer",
    dataset_cls_attrs=None,
    **kw,
):
    """Create a Task subclass with a no-arg constructor and register it.

    Returns (task_instance, registered_name).  The caller must call
    ``TASKS.pop(name, None)`` when done.
    """
    from refactory_dsh.task import TASKS, register_task

    captured_rows = list(rows)
    captured_inputs = inputs
    captured_answer = answer
    captured_scorer = scorer
    captured_kw = kw
    extra_attrs = dataset_cls_attrs or {}

    class _DS(Dataset):
        pass

    _DS.inputs = captured_inputs
    _DS.answer = captured_answer
    for attr_name, attr_val in extra_attrs.items():
        setattr(_DS, attr_name, attr_val)

    class _DSInst(_DS):
        def __init__(self):
            self._rows = list(captured_rows)

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, i):
            return self._rows[i]

    class _T(Task):
        graded_files = ("answer.txt",)

        def __init__(self):
            super().__init__(_DSInst(), scorer=captured_scorer, **captured_kw)

    name = _unique_name()
    register_task(name, _T)
    return _T(), name


def _run_and_cleanup(task, name, **kw):
    from refactory_dsh.task import TASKS

    try:
        return run_checks(name, task=task, **kw)
    finally:
        TASKS.pop(name, None)


# ── clean QA card passes every check ────────────────────────────────────


def test_clean_qa_passes_all_checks():
    rows = [
        {"id": "1", "question": "What is 2+2?", "answer": "4444"},
        {"id": "2", "question": "What is 3+3?", "answer": "6666"},
        {"id": "3", "question": "Capital of France?", "answer": "Paris"},
    ]
    task, name = _make_registered_task(rows)
    report = _run_and_cleanup(task, name)
    for c in report.checks:
        assert c.status in ("PASS", "SKIP", "WARN"), f"{c.name}: {c.status} — {c.message}"
    assert report.exit_code == 0


# ── check 1: reference scoring ──────────────────────────────────────────


def test_lenient_scorer_fails():
    """A scorer that passes an empty reply → check 1 FAILs."""
    def lenient_scorer(item, output):
        return Verdict(score=1.0, passed=True, prediction=output.reply)

    rows = [{"id": "1", "question": "Q", "answer": "A"}]
    task, name = _make_registered_task(rows, scorer=lenient_scorer)
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "empty reply passes" in ref_check.message


def test_gold_answer_fails_scorer():
    """A scorer whose gold answer fails → check 1 FAILs and names items."""
    def strict_wrong(item, output):
        return Verdict(score=0.0, passed=False, prediction=output.reply)

    rows = [
        {"id": "item_a", "question": "Q1", "answer": "A1"},
        {"id": "item_b", "question": "Q2", "answer": "A2"},
    ]
    task, name = _make_registered_task(rows, scorer=strict_wrong)
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "gold answer fails" in ref_check.message
    assert "item_a" in ref_check.items
    assert "item_b" in ref_check.items


def test_format_fragile_warns():
    """An exact-match scorer that fails wrapped forms → WARN."""
    rows = [{"id": "1", "question": "Q", "answer": "ABCD"}]
    task, name = _make_registered_task(rows, scorer=exact_match)
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "WARN"
    assert "format-fragile" in ref_check.message


def test_raising_scorer_fails():
    """A scorer that raises → check 1 FAILs with scorer error."""
    def boom(item, output):
        raise ValueError("intentional scorer explosion")

    rows = [{"id": "x", "question": "Q", "answer": "AAAA"}]
    task, name = _make_registered_task(rows, scorer=boom)
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "scorer error" in ref_check.message
    assert "x" in ref_check.items


def test_none_scorer_fails():
    """A scorer returning None → check 1 FAILs."""
    def none_scorer(item, output):
        return None

    rows = [{"id": "n1", "question": "Q", "answer": "AAAA"}]
    task, name = _make_registered_task(rows, scorer=none_scorer)
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "n1" in ref_check.items


def test_string_scorer_fails():
    """A scorer returning a bare string → check 1 FAILs."""
    def str_scorer(item, output):
        return "good"

    rows = [{"id": "s1", "question": "Q", "answer": "AAAA"}]
    task, name = _make_registered_task(rows, scorer=str_scorer)
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "s1" in ref_check.items


def test_no_reference_output_skips():
    """A task with no reference output → check 1 SKIPs."""
    rows = [{"id": "1", "question": "Q"}]
    task, name = _make_registered_task(rows, inputs=("question",), answer="")
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "SKIP"
    assert "no reference output" in ref_check.message


# ── check 2: scorer determinism ─────────────────────────────────────────


def test_nondeterministic_scorer_fails():
    """A nondeterministic scorer → check 2 FAILs."""
    call_count = [0]

    def flaky_scorer(item, output):
        call_count[0] += 1
        ok = (call_count[0] % 2 == 0)
        return Verdict(score=float(ok), passed=ok, prediction=output.reply)

    rows = [{"id": "1", "question": "Q", "answer": "A"}]
    task, name = _make_registered_task(rows, scorer=flaky_scorer)
    report = _run_and_cleanup(task, name)
    det_check = next(c for c in report.checks if c.name == "scorer_determinism")
    assert det_check.status == "FAIL"


# ── check 3: leaks ──────────────────────────────────────────────────────


def test_answer_in_input_field_leaks():
    """The answer in an input field → check 3 FAILs."""
    rows = [{"id": "1", "question": "What is the secret word ABCDEF?", "answer": "ABCDEF"}]
    task, name = _make_registered_task(rows, inputs=("question",))
    report = _run_and_cleanup(task, name)
    leak_check = next(c for c in report.checks if c.name == "leaks")
    assert leak_check.status == "FAIL"


def test_answer_in_nested_dict_leaks():
    """The answer nested in a shown dict field → FAILs."""
    rows = [{"id": "1", "question": "Q", "extra": {"nested": "SECRET_VALUE"}, "answer": "SECRET_VALUE"}]
    task, name = _make_registered_task(rows, inputs=("question", "extra"))
    report = _run_and_cleanup(task, name)
    leak_check = next(c for c in report.checks if c.name == "leaks")
    assert leak_check.status == "FAIL"


def test_mc_choices_no_leak():
    """A multiple-choice item whose right option is in choices → no leak."""
    rows = [
        {"id": "1", "question": "Pick one", "choices": ["Alpha", "Beta", "Gamma"], "answer": "Alpha"},
    ]
    task, name = _make_registered_task(
        rows, inputs=("question", "choices"),
        dataset_cls_attrs={"choices_field": "choices"},
    )
    report = _run_and_cleanup(task, name)
    leak_check = next(c for c in report.checks if c.name == "leaks")
    assert leak_check.status == "PASS"


def test_mc_label_outside_choices_leaks():
    """The correct label stated OUTSIDE the choices list → leak."""
    rows = [
        {"id": "1", "question": "Pick one",
         "choices": ["Alpha", "Beta"],
         "hint": "The correct answer is Alpha",
         "answer": "Alpha"},
    ]
    task, name = _make_registered_task(
        rows, inputs=("question", "choices", "hint"),
        dataset_cls_attrs={"choices_field": "choices"},
    )
    report = _run_and_cleanup(task, name)
    leak_check = next(c for c in report.checks if c.name == "leaks")
    assert leak_check.status == "FAIL"


def test_short_answer_no_false_positive():
    """Short answers (<=3 chars) don't trigger false positives."""
    rows = [{"id": "1", "question": "Q", "answer": "42"}]
    task, name = _make_registered_task(rows, inputs=("question",))
    report = _run_and_cleanup(task, name)
    leak_check = next(c for c in report.checks if c.name == "leaks")
    assert leak_check.status == "PASS"


# ── check 4: IDs and split ──────────────────────────────────────────────


def test_duplicate_ids_fail():
    """Duplicate IDs → check 4 FAILs."""
    rows = [
        {"id": "dup", "question": "Q1", "answer": "A1"},
        {"id": "dup", "question": "Q2", "answer": "A2"},
    ]
    task, name = _make_registered_task(rows)
    report = _run_and_cleanup(task, name)
    id_check = next(c for c in report.checks if c.name == "ids_and_split")
    assert id_check.status == "FAIL"
    assert "dup" in id_check.items


def test_id_in_two_parts_fails():
    """An ID that appears in two parts → check 4 FAILs."""
    rows = [
        {"id": str(i), "question": f"Q{i}", "answer": f"A{i}AAAA"}
        for i in range(6)
    ]
    task, name = _make_registered_task(rows)
    task.parts_manifest = lambda: {
        "train": ["0", "1", "2"],
        "val": ["2", "3", "4", "5"],
    }
    report = _run_and_cleanup(task, name)
    id_check = next(c for c in report.checks if c.name == "ids_and_split")
    assert id_check.status == "FAIL"
    assert "2" in id_check.items


# ── check 5: label balance ──────────────────────────────────────────────


def test_skewed_labels_warn():
    """Skewed labels on a multiple-choice task → check 5 WARNs."""
    rows = []
    for i in range(20):
        rows.append({"id": str(i), "question": f"Q{i}",
                      "choices": ["AAAA", "BBBB"], "answer": "AAAA"})
    for i in range(20, 25):
        rows.append({"id": str(i), "question": f"Q{i}",
                      "choices": ["AAAA", "BBBB"], "answer": "BBBB"})
    task, name = _make_registered_task(
        rows, inputs=("question", "choices"),
        dataset_cls_attrs={"choices_field": "choices"},
    )
    report = _run_and_cleanup(task, name)
    bal_check = next(c for c in report.checks if c.name == "label_balance")
    assert bal_check.status == "WARN"
    assert "skewed" in bal_check.message


def test_balanced_labels_pass():
    """Balanced labels on a multiple-choice task → check 5 PASSes."""
    rows = []
    for i in range(10):
        rows.append({"id": str(i), "question": f"Q{i}",
                      "choices": ["AAAA", "BBBB"], "answer": "AAAA"})
    for i in range(10, 20):
        rows.append({"id": str(i), "question": f"Q{i}",
                      "choices": ["AAAA", "BBBB"], "answer": "BBBB"})
    task, name = _make_registered_task(
        rows, inputs=("question", "choices"),
        dataset_cls_attrs={"choices_field": "choices"},
    )
    report = _run_and_cleanup(task, name)
    bal_check = next(c for c in report.checks if c.name == "label_balance")
    assert bal_check.status == "PASS"


# ── --cases for file-based tasks ────────────────────────────────────────


def test_cases_dir_gold(tmp_path):
    """--cases with <item>/<gold>/<files> layout scores gold case."""
    rows = [{"id": "item1", "question": "Q", "answer": "CORRECT"}]

    task, name = _make_registered_task(rows, scorer=exact_match)
    cases = tmp_path / "cases"
    gold_dir = cases / "item1" / "gold"
    gold_dir.mkdir(parents=True)
    (gold_dir / "answer.txt").write_text("CORRECT")

    report = _run_and_cleanup(task, name, cases_dir=cases)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status in ("PASS", "WARN")


def test_cases_dir_gold_pred(tmp_path):
    """--cases with gold_pred (SpreadsheetBench V2) also works."""
    rows = [{"id": "item1", "question": "Q", "answer": "CORRECT"}]

    task, name = _make_registered_task(rows, scorer=exact_match)
    cases = tmp_path / "cases"
    gold_dir = cases / "item1" / "gold_pred"
    gold_dir.mkdir(parents=True)
    (gold_dir / "answer.txt").write_text("CORRECT")

    report = _run_and_cleanup(task, name, cases_dir=cases)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status in ("PASS", "WARN")


# ── gold failure: --cases (item 4) ─────────────────────────────────────


def test_cases_gold_failure(tmp_path):
    """--cases gold case with wrong content → check 1 FAILs."""
    rows = [{"id": "item1", "question": "Q", "answer": "CORRECT"}]
    task, name = _make_registered_task(rows, scorer=exact_match)
    cases = tmp_path / "cases"
    gold_dir = cases / "item1" / "gold"
    gold_dir.mkdir(parents=True)
    (gold_dir / "answer.txt").write_text("WRONG")

    report = _run_and_cleanup(task, name, cases_dir=cases)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "gold answer fails" in ref_check.message
    assert "item1" in ref_check.items


# ── reference_output hook returning files ───────────────────────────────


def test_reference_output_file_hook(tmp_path):
    """A Dataset whose reference_output returns a file mapping."""
    from refactory_dsh.task import TASKS, register_task

    gold_file = tmp_path / "gold_answer.txt"
    gold_file.write_text("CORRECT")
    captured_gold = gold_file

    def file_scorer(item, output):
        content = ""
        for p in output.files.values():
            content = p.read_text().strip()
            break
        ok = content == "CORRECT"
        return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=content)

    class _FileDS(Dataset):
        inputs = ("question",)
        answer = ""

        def __init__(self):
            self._rows = [{"id": "f1", "question": "Q"}]

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, i):
            return self._rows[i]

        def reference_output(self, item):
            return {"answer.txt": captured_gold}

    class _FileTask(Task):
        graded_files = ("answer.txt",)

        def __init__(self):
            super().__init__(_FileDS(), scorer=file_scorer)

    name = _unique_name()
    register_task(name, _FileTask)
    task = _FileTask()
    try:
        report = run_checks(name, task=task)
    finally:
        TASKS.pop(name, None)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status in ("PASS", "WARN")


# ── gold failure: file task via hook (item 4) ─────────────────────────


def test_hook_gold_failure(tmp_path):
    """reference_output hook returning wrong file → check 1 FAILs."""
    from refactory_dsh.task import TASKS, register_task

    wrong_file = tmp_path / "wrong.txt"
    wrong_file.write_text("WRONG")

    def file_scorer(item, output):
        content = ""
        for p in output.files.values():
            content = p.read_text().strip()
            break
        ok = content == "GOLD_CONTENT"
        return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=content)

    class _HookDS(Dataset):
        inputs = ("question",)
        answer = ""

        def __init__(self):
            self._rows = [{"id": "h1", "question": "Q"}]

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, i):
            return self._rows[i]

        def reference_output(self, item):
            return {"answer.txt": wrong_file}

    class _HookTask(Task):
        graded_files = ("answer.txt",)

        def __init__(self):
            super().__init__(_HookDS(), scorer=file_scorer)

    name = _unique_name()
    register_task(name, _HookTask)
    task = _HookTask()
    try:
        report = run_checks(name, task=task)
    finally:
        TASKS.pop(name, None)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "h1" in ref_check.items


# ── garbage check: file task via hook (item 3) ────────────────────────


def test_lenient_file_scorer_fails_garbage(tmp_path):
    """A file scorer that always passes → FAIL on garbage reply."""
    from refactory_dsh.task import TASKS, register_task

    gold_file = tmp_path / "gold_answer.txt"
    gold_file.write_text("CORRECT")

    def lenient_file_scorer(item, output):
        return Verdict(score=1.0, passed=True, prediction="anything")

    class _LenientDS(Dataset):
        inputs = ("question",)
        answer = ""

        def __init__(self):
            self._rows = [{"id": "g1", "question": "Q"}]

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, i):
            return self._rows[i]

        def reference_output(self, item):
            return {"answer.txt": gold_file}

    class _LenientTask(Task):
        graded_files = ("answer.txt",)

        def __init__(self):
            super().__init__(_LenientDS(), scorer=lenient_file_scorer)

    name = _unique_name()
    register_task(name, _LenientTask)
    task = _LenientTask()
    try:
        report = run_checks(name, task=task)
    finally:
        TASKS.pop(name, None)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "garbage" in ref_check.message


# ── SKIP: no reference output ──────────────────────────────────────────


def test_skip_no_reference_no_cases():
    """A task with no reference output and no cases → check 1 SKIPs, not PASS."""
    rows = [{"id": "1", "question": "Q"}]
    task, name = _make_registered_task(rows, inputs=("question",), answer="")
    report = _run_and_cleanup(task, name)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "SKIP"


# ── JSON output ─────────────────────────────────────────────────────────


def test_json_output():
    rows = [{"id": "1", "question": "Q", "answer": "ABCDE"}]
    task, name = _make_registered_task(rows)
    report = _run_and_cleanup(task, name)
    d = report.to_dict()
    assert "checks" in d
    assert "exit_code" in d
    assert isinstance(d["elapsed_s"], float)


# ── CLI verb (in-process) ───────────────────────────────────────────────


def test_cli_verb_in_process():
    """Call cli.main(['task', 'check', ...]) in-process."""
    from refactory_dsh.task import TASKS, register_task

    rows = [{"id": "1", "question": "Q", "answer": "ABCDE"}]
    task, name = _make_registered_task(rows)

    from refactory_dsh.cli import main

    try:
        code = main(["task", "check", name, "--json"])
    finally:
        TASKS.pop(name, None)
    assert code == 0


# ── render output ───────────────────────────────────────────────────────


def test_render_output():
    rows = [{"id": "1", "question": "Q", "answer": "ABCDE"}]
    task, name = _make_registered_task(rows)
    report = _run_and_cleanup(task, name)
    text = report.render()
    assert "reference_scoring" in text
    assert "scorer_determinism" in text
    assert "leaks" in text
    assert "ids_and_split" in text
    assert "label_balance" in text


# ── --part scores correct items (item 2) ──────────────────────────────


def test_part_scores_correct_items():
    """--part val scores exactly the val items with their own answers.

    Reproduces: the old code passed the filtered-list index to
    command_begin, which loaded the wrong items from the full dataset.
    """
    rows = [
        {"id": str(i), "question": f"Q{i}", "answer": f"ANS_{i}_UNIQUE"}
        for i in range(10)
    ]
    task, name = _make_registered_task(
        rows, dataset_cls_attrs={"split": {"val": 0.3, "seed": 0}},
    )
    report = _run_and_cleanup(task, name, part="val")
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status in ("PASS", "WARN"), (
        f"got {ref_check.status}: {ref_check.message}"
    )


# ── --items limit ───────────────────────────────────────────────────────


def test_items_limit():
    rows = [
        {"id": str(i), "question": f"Q{i}", "answer": f"A{i}AAA"}
        for i in range(10)
    ]
    task, name = _make_registered_task(rows)
    report = _run_and_cleanup(task, name, items_limit=2)
    assert report.exit_code == 0


# ── garbage dir leak (item 1) ──────────────────────────────────────────


def test_garbage_files_inside_run_tmpdir(tmp_path):
    """Garbage files land inside the run's temp dir, not a leaked mkdtemp."""
    from refactory_dsh.task import TASKS, register_task

    gold_file = tmp_path / "gold.txt"
    gold_file.write_text("CORRECT")

    def file_scorer(item, output):
        content = ""
        for p in output.files.values():
            content = p.read_text().strip()
            break
        ok = content == "CORRECT"
        return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=content)

    class _DS(Dataset):
        inputs = ("question",)
        answer = ""

        def __init__(self):
            self._rows = [{"id": "g1", "question": "Q"}]

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, i):
            return self._rows[i]

        def reference_output(self, item):
            return {"answer.txt": gold_file}

    class _T(Task):
        graded_files = ("answer.txt",)

        def __init__(self):
            super().__init__(_DS(), scorer=file_scorer)

    name = _unique_name()
    register_task(name, _T)
    task = _T()

    import tempfile as _tempfile

    before = set(Path(_tempfile.gettempdir()).glob("tc-garbage-*"))
    try:
        run_checks(name, task=task)
    finally:
        TASKS.pop(name, None)
    after = set(Path(_tempfile.gettempdir()).glob("tc-garbage-*"))
    leaked = after - before
    assert not leaked, f"leaked garbage dirs: {leaked}"


# ── cases-branch garbage check (item 2) ───────────────────────────────


def test_cases_lenient_scorer_fails_garbage(tmp_path):
    """--cases with a lenient file scorer that passes garbage → FAIL."""
    def lenient_file_scorer(item, output):
        return Verdict(score=1.0, passed=True, prediction="anything")

    rows = [{"id": "c1", "question": "Q", "answer": "CORRECT"}]
    task, name = _make_registered_task(rows, scorer=lenient_file_scorer)
    cases = tmp_path / "cases"
    gold_dir = cases / "c1" / "gold"
    gold_dir.mkdir(parents=True)
    (gold_dir / "answer.txt").write_text("CORRECT")

    report = _run_and_cleanup(task, name, cases_dir=cases)
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "FAIL"
    assert "garbage" in ref_check.message


# ── unknown --part (item 3) ───────────────────────────────────────────


def test_unknown_part_raises():
    """--part with a nonexistent name raises TaskError listing parts."""
    from refactory_dsh.task import TaskError

    rows = [
        {"id": str(i), "question": f"Q{i}", "answer": f"A{i}AAAA"}
        for i in range(6)
    ]
    task, name = _make_registered_task(
        rows, dataset_cls_attrs={"split": {"val": 0.3, "seed": 0}},
    )
    with pytest.raises(TaskError, match="unknown part.*tset"):
        _run_and_cleanup(task, name, part="tset")


def test_unknown_part_cli_exit_2():
    """CLI --part with typo exits 2."""
    from refactory_dsh.task import TASKS, register_task

    rows = [
        {"id": str(i), "question": f"Q{i}", "answer": f"A{i}AAAA"}
        for i in range(6)
    ]
    task, name = _make_registered_task(
        rows, dataset_cls_attrs={"split": {"val": 0.3, "seed": 0}},
    )
    from refactory_dsh.cli import main

    try:
        code = main(["task", "check", name, "--part", "tset"])
    finally:
        TASKS.pop(name, None)
    assert code == 2


# ── Bug 1: relative card path resolves against per-item temp dir ────────


def test_relative_card_path(tmp_path, monkeypatch):
    """A relative .toml card path must resolve against the user's CWD,
    not against per-item temp dirs created during scoring."""
    card = tmp_path / "my_task.toml"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    questions = data_dir / "questions.jsonl"
    for row in [
        {"id": "q1", "question": "2+2?", "answer": "4"},
        {"id": "q2", "question": "3+3?", "answer": "8"},
        {"id": "q3", "question": "1+2?", "answer": "3"},
        {"id": "q4", "question": "6*7?", "answer": "42"},
        {"id": "q5", "question": "1+2?", "answer": "3"},
    ]:
        with open(questions, "a") as f:
            f.write(json.dumps(row) + "\n")
    card.write_text(
        'source = "data/questions.jsonl"\n'
        'inputs = ["question"]\n'
        'answer = "answer"\n'
        'scorer = "exact_match"\n'
        '[split]\n'
        'val = 0.2\n'
        'test = 0.2\n'
        'seed = 0\n'
    )

    monkeypatch.chdir(tmp_path)
    report = run_checks("my_task.toml")
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status != "FAIL" or "scorer error" not in ref_check.message, (
        f"relative card path failed: {ref_check.message}"
    )
    assert report.exit_code == 0


def test_relative_card_walker_items(tmp_path):
    """full_items resolves a relative .toml card ref against the workdir,
    so an absolute card ref must work when the workdir is a run directory."""
    from refactory_dsh.nn.executor.items import full_items
    from refactory_dsh.nn import Node

    card = tmp_path / "my_task.toml"
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    questions = data_dir / "questions.jsonl"
    for row in [
        {"id": "q1", "question": "2+2?", "answer": "4"},
        {"id": "q2", "question": "3+3?", "answer": "8"},
    ]:
        with open(questions, "a") as f:
            f.write(json.dumps(row) + "\n")
    card.write_text(
        'source = "data/questions.jsonl"\n'
        'inputs = ["question"]\n'
        'answer = "answer"\n'
        'scorer = "exact_match"\n'
    )

    run_dir = tmp_path / "fake_run"
    run_dir.mkdir()

    node = Node("data", "data", task_ref=str(card.resolve()),
                subgraph_entry="work", subgraph_exit="work")
    items = full_items(node, run_dir)
    assert len(items) == 2
    assert items[0]["id"] == "q1"


# ── Bug 2: label_balance warns on free-form QA tasks ───────────────────


def test_label_balance_skips_non_mc():
    """label_balance must SKIP (not WARN) for tasks without a choices field."""
    rows = [
        {"id": "q1", "question": "2+2?", "answer": "4"},
        {"id": "q2", "question": "3+3?", "answer": "8"},
        {"id": "q3", "question": "1+2?", "answer": "3"},
        {"id": "q4", "question": "6*7?", "answer": "42"},
        {"id": "q5", "question": "1+2?", "answer": "3"},
    ]
    task, name = _make_registered_task(rows)
    report = _run_and_cleanup(task, name)
    bal_check = next(c for c in report.checks if c.name == "label_balance")
    assert bal_check.status == "SKIP", (
        f"expected SKIP for non-MC task, got {bal_check.status}: {bal_check.message}"
    )
    assert "not a classification task" in bal_check.message


def test_label_balance_runs_for_mc():
    """label_balance still runs for tasks with a choices_field."""
    rows = []
    for i in range(20):
        rows.append({"id": str(i), "question": f"Q{i}",
                      "choices": ["A", "B", "C", "D"], "answer": "A"})
    for i in range(20, 25):
        rows.append({"id": str(i), "question": f"Q{i}",
                      "choices": ["A", "B", "C", "D"], "answer": "B"})
    task, name = _make_registered_task(
        rows, inputs=("question", "choices"),
        dataset_cls_attrs={"choices_field": "choices"},
    )
    report = _run_and_cleanup(task, name)
    bal_check = next(c for c in report.checks if c.name == "label_balance")
    assert bal_check.status in ("PASS", "WARN"), (
        f"expected PASS or WARN for MC task, got {bal_check.status}"
    )


# ── Bug 3: silent PASS when no items could be scored ────────────────────


def test_determinism_skip_when_all_errors():
    """scorer_determinism must report SKIP (not PASS) when every scoring
    call errored — an unknown is never PASS."""
    def boom(item, output):
        raise ValueError("intentional scorer explosion")

    rows = [{"id": "x", "question": "Q", "answer": "AAAA"}]
    task, name = _make_registered_task(rows, scorer=boom)
    report = _run_and_cleanup(task, name)
    det_check = next(c for c in report.checks if c.name == "scorer_determinism")
    assert det_check.status != "PASS", (
        "determinism reported PASS with zero successful scoring calls"
    )
    assert det_check.status == "SKIP"


def test_leaks_skip_when_no_reference():
    """leaks must report SKIP (not PASS) when no items had a reference output."""
    rows = [{"id": "1", "question": "Q"}]
    task, name = _make_registered_task(rows, inputs=("question",), answer="")
    report = _run_and_cleanup(task, name)
    leak_check = next(c for c in report.checks if c.name == "leaks")
    assert leak_check.status == "SKIP", (
        f"leaks reported {leak_check.status} with no reference output"
    )


# ── CLI-boundary card-path resolution ───────────────────────────────────


def _write_card(tmp_path):
    """Write a minimal card and data file in tmp_path; return the card filename."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    questions = data_dir / "questions.jsonl"
    for row in [
        {"id": "q1", "question": "2+2?", "answer": "4"},
        {"id": "q2", "question": "3+3?", "answer": "8"},
    ]:
        with open(questions, "a") as f:
            f.write(json.dumps(row) + "\n")
    card = tmp_path / "my_task.toml"
    card.write_text(
        'source = "data/questions.jsonl"\n'
        'inputs = ["question"]\n'
        'answer = "answer"\n'
        'scorer = "exact_match"\n'
    )
    return "my_task.toml"


def test_ceo_resolves_relative_card_path(tmp_path, monkeypatch):
    """ceo --task my_task.toml must forward an absolute path as the knob,
    so the create mode's walker never resolves it against a run workdir."""
    from refactory_dsh import cli

    _write_card(tmp_path)
    monkeypatch.chdir(tmp_path)

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "_forward", lambda module, argv: seen.append(argv) or 0)
    code = cli.main([
        "run", "count things", "--mode", "create", "--name", "x",
        "--task", "my_task.toml",
    ])
    assert code == 0
    forwarded = seen[0]
    task_knobs = [k for k in forwarded if k.startswith("task_ref=")]
    assert len(task_knobs) == 1
    ref = task_knobs[0].split("=", 1)[1]
    assert Path(ref).is_absolute(), f"task_ref must be absolute, got {ref!r}"
    assert ref.endswith("my_task.toml")


def test_missing_card_error_message(tmp_path, monkeypatch):
    """task check missing.toml must say 'card not found' with the absolute path."""
    from refactory_dsh.task import TaskError, load_task

    monkeypatch.chdir(tmp_path)
    with pytest.raises(TaskError, match="card not found"):
        load_task("missing.toml")


def test_profile_hash_stable_relative_vs_absolute(tmp_path):
    """The same card hashes the same whether the graph state stores a relative
    or absolute task_ref — profiles use the resolved absolute path as the key."""
    from refactory_dsh.profiles import _card_digest

    _write_card(tmp_path)
    card_abs = tmp_path / "my_task.toml"

    digest_abs = _card_digest(card_abs)
    digest_abs2 = _card_digest(card_abs.resolve())
    assert digest_abs == digest_abs2


def test_profile_unreadable_card_uses_resolved_key(tmp_path, monkeypatch):
    """When a card's data file is unreadable, the implementations dict must
    still key by the resolved absolute path, not the raw relative ref."""
    import refactory_dsh.registry as registry
    from refactory_dsh import nn, profiles

    _write_card(tmp_path)
    data_file = tmp_path / "data" / "questions.jsonl"
    data_file.chmod(0o000)

    card_ref = "my_task.toml"
    abs_key = str((tmp_path / card_ref).resolve())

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

    class _Pkg:
        name = "fake"
        description = ""
        def mode(self, name): return _CardMode

    monkeypatch.setattr(registry, "resolve",
                        lambda project, identifier: (_Pkg(), _CardMode))
    monkeypatch.setenv("REFACTORY_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REFACTORY_WORKER_CONTEXT", raising=False)
    resolved = profiles.resolve(
        tmp_path, "card_mode/probe",
        validate_settings=False,
        overrides={"optimizer": "random"},
    )
    data_file.chmod(0o644)
    deps = resolved["evaluation_context"]["dependencies"]
    assert abs_key in deps, f"expected key {abs_key}, got {list(deps)}"
    assert card_ref not in deps, "raw relative ref must not appear as key"


def test_ids_and_split_fail_zero_items():
    """check_ids_and_split must FAIL (not PASS) when no items are loaded."""
    rows: list[dict] = []
    task, name = _make_registered_task(rows, inputs=("question",), answer="answer")
    try:
        result = check_ids_and_split(task, [])
        assert result.status == "FAIL", (
            f"ids_and_split reported {result.status} with zero items"
        )
        assert "no items" in result.message
    finally:
        from refactory_dsh.task import TASKS
        TASKS.pop(name, None)


# ── answer_match scorer ─────────────────────────────────────────────────


class TestAnswerMatch:
    """Unit tests for the answer_match scorer."""

    @staticmethod
    def _score(answer, reply):
        from refactory_dsh.tasks import ScorerOutput, answer_match
        return answer_match({"answer": answer}, ScorerOutput(reply=reply, files={}))

    @pytest.mark.parametrize("reply", [
        "4",
        "The answer is 4.",
        "Answer: 4",
        "Final answer: 4",
        "```\n4\n```",
        "4  \n",
        "**4**",
        "'4'",
        '"4"',
        "$4$",
        "some reasoning\n\n4",
    ])
    def test_accepted_forms(self, reply):
        v = self._score("4", reply)
        assert v.passed, f"should accept: {reply!r}"

    @pytest.mark.parametrize("reply", [
        "5",
        "4 is wrong, it's 5",
        "not four",
        "",
    ])
    def test_rejections(self, reply):
        v = self._score("4", reply)
        assert not v.passed, f"should reject: {reply!r}"

    def test_numeric_equivalence(self):
        assert self._score("4", "4.0").passed
        assert self._score("4.0", "4").passed
        assert self._score("0.5", ".5").passed

    def test_case_insensitive(self):
        assert self._score("Paris", "paris").passed
        assert self._score("PARIS", "paris").passed


def test_task_check_answer_match_no_warn(tmp_path):
    """task check on a card with scorer = 'answer_match' should report
    reference_scoring PASS with no WARN (no format-fragile warnings)."""
    data = tmp_path / "data.jsonl"
    for row in [
        {"id": "1", "question": "2+2?", "answer": "4"},
        {"id": "2", "question": "Capital of France?", "answer": "Paris"},
    ]:
        with open(data, "a") as f:
            f.write(json.dumps(row) + "\n")
    card = tmp_path / "task.toml"
    card.write_text(
        f'source = "{data}"\n'
        'inputs = ["question"]\n'
        'answer = "answer"\n'
        'scorer = "answer_match"\n'
    )
    report = run_checks(str(card))
    ref_check = next(c for c in report.checks if c.name == "reference_scoring")
    assert ref_check.status == "PASS", f"expected PASS, got {ref_check.status}: {ref_check.message}"
    for c in report.checks:
        assert c.status != "WARN", f"unexpected WARN: {c.name}: {c.message}"


def test_load_task_is_called_at_most_once_per_check():
    """_score_reply must reuse the pre-loaded task; re-loading per reply is O(n)."""
    from unittest import mock

    rows = [
        {"id": str(i), "question": f"Q{i}", "answer": f"A{i}"}
        for i in range(5)
    ]
    task, name = _make_registered_task(rows)
    with mock.patch("refactory_dsh.items.load_task", wraps=task.__class__) as spy:
        spy.side_effect = lambda *a, **kw: task
        _run_and_cleanup(task, name)
    assert spy.call_count <= 1, (
        f"load_task called {spy.call_count} times for {len(rows)} items; expected ≤ 1"
    )


# ── a Task inside a project's package ───────────────────────────────────


@pytest.fixture
def trusted(monkeypatch):
    """Every project counts as trusted (`trust.is_trusted`)."""
    monkeypatch.setattr("refactory_dsh.trust.is_trusted", lambda project: True)


def _project_with_task(tmp_path: Path) -> tuple[Path, str]:
    """A project whose package ``<name>`` holds a Task class, and its ``module:Class``."""
    name = f"tcpkg_{_unique_name()}"
    package = tmp_path / "project" / ".factory" / "packages" / name
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "tasks.py").write_text(
        "from refactory_dsh.task import Task, TaskInstance\n"
        "class ProjectTask(Task):\n"
        "    def instances(self, *, part=None, seed=None):\n"
        "        return [TaskInstance(id='a'), TaskInstance(id='b')]\n"
    )
    return tmp_path / "project", f"refactory_packages.{name}.tasks:ProjectTask"


def test_task_check_loads_a_task_from_a_project_package(tmp_path, monkeypatch, capsys, trusted):
    """`task check refactory_packages.<pkg>.tasks:Class --project P` finds the Task the
    way `refactory run` finds the package (F6), and leaves the import path, the imported
    modules and ``sys.path`` as they were."""
    import sys
    import refactory_packages
    from refactory_dsh.cli import main

    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    project, ref = _project_with_task(tmp_path)
    package = project / ".factory" / "packages" / ref.split(".")[1]
    # The Task's module moves sys.path, as a module may.
    (package / "tasks.py").write_text("import sys\nsys.path.insert(0, '/nowhere')\n"
                                      + (package / "tasks.py").read_text())
    before = list(refactory_packages.__path__)
    path_before = list(sys.path)
    code = main(["task", "check", ref, "--project", str(project), "--json"])
    captured = capsys.readouterr()
    assert "cannot import" not in captured.err
    assert code != 2, captured.err
    assert json.loads(captured.out)["task_ref"] == ref
    assert list(refactory_packages.__path__) == before
    assert sys.path == path_before
    assert not any(name.startswith(f"refactory_packages.{ref.split('.')[1]}") for name in sys.modules)


def test_task_check_refuses_an_untrusted_project_it_is_pointed_at(tmp_path, monkeypatch, capsys):
    """`--project` at a project nobody trusted never runs its code: refused, with the fix."""
    from refactory_dsh.task_check import cli_main

    project, ref = _project_with_task(tmp_path)
    marker = tmp_path / "imported"
    package = project / ".factory" / "packages" / ref.split(".")[1]
    (package / "tasks.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n" + (package / "tasks.py").read_text())
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.setattr("refactory_dsh.trust.is_trusted", lambda folder: False)
    assert cli_main([ref, "--project", str(project)]) == 2
    err = capsys.readouterr().err
    assert f"`refactory trust {project}` trusts it" in err
    assert not marker.exists()


def test_task_check_finds_the_named_project_without_the_flag(tmp_path, monkeypatch, capsys):
    """With no --project, the project REFACTORY_PROJECT names (what `refactory run` reads)."""
    from refactory_dsh.task_check import cli_main

    project, ref = _project_with_task(tmp_path)
    monkeypatch.setenv("REFACTORY_PROJECT", str(project))
    code = cli_main([ref, "--json"])
    captured = capsys.readouterr()
    assert code != 2, captured.err


def test_task_check_never_adds_an_untrusted_projects_packages(tmp_path, monkeypatch, capsys):
    """Standing in a project nobody trusted, with no --project, its package is not imported."""
    from refactory_dsh.task_check import cli_main

    project, ref = _project_with_task(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    monkeypatch.setattr("refactory_dsh.paths.trusted_project", lambda: None)
    monkeypatch.chdir(project)
    code = cli_main([ref, "--json"])
    assert code == 2
    err = capsys.readouterr().err
    assert "No package `" in err and "Run from your project or pass --project DIR." in err


@pytest.mark.parametrize("origin", [{"confined": True, "trust": "imported"},
                                    {"draft": True, "commit": "abc"}])
def test_task_check_never_loads_a_walled_off_packages_task(tmp_path, monkeypatch, capsys, origin,
                                                          trusted):
    """A Task in a package a model wrote (confined, or a delivered draft) is refused, and
    its code never runs here: its module would write a marker file on import."""
    import sys
    from refactory_dsh.task_check import cli_main

    project, ref = _project_with_task(tmp_path)
    package = project / ".factory" / "packages" / ref.split(".")[1]
    marker = tmp_path / "imported"
    (package / "tasks.py").write_text(
        f"open({str(marker)!r}, 'w').write('ran')\n" + (package / "tasks.py").read_text())
    (package / ".origin.json").write_text(json.dumps(origin))
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    code = cli_main([ref, "--project", str(project)])
    err = capsys.readouterr().err
    assert code == 2
    assert "part of a package refactory runs walled off" in err
    assert f"`refactory run {ref.split('.')[1]}/<mode>` runs it safely" in err
    assert not marker.exists()
    assert ref.partition(":")[0] not in sys.modules


def test_a_check_that_never_scored_says_so_at_the_end(tmp_path, monkeypatch, capsys, trusted):
    from refactory_dsh.task_check import cli_main

    project, ref = _project_with_task(tmp_path)
    monkeypatch.delenv("REFACTORY_PROJECT", raising=False)
    cli_main([ref, "--project", str(project)])
    out = capsys.readouterr().out
    assert out.rstrip().endswith("1 passed, 5 skipped: the scorer was not exercised. Run the mode "
                                 "on a few items to see it score.")
    assert "only for tasks scored without an answer field" in out
