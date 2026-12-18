"""Dataset + Scorer: the public task-authoring API.

A task is a ``Dataset`` paired with a scorer through ``Task``.  The same
task can be written as a Python class or as a no-code TOML card; both
produce a ``Task`` that the runtimes, the loop and the profiles consume
through the same ``refactory_dsh.task.Task`` protocol.

::

    from refactory_dsh import tasks

    class MathQA(tasks.Dataset):
        inputs = ("question",)
        answer = "answer"
        def __init__(self, path="data/math_qa.jsonl"):
            self.rows = tasks.read_jsonl(path)
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            return self.rows[i]

    task = tasks.Task(MathQA(), scorer=tasks.exact_match)
"""
from __future__ import annotations

import csv as _csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from collections import Counter as _Counter

from refactory_dsh.objective import Metric, Objective
from refactory_dsh.task import (
    Task as _BaseTask,
    TaskError,
    TaskInstance,
    ToolEnvironment,
    VerifyResult,
    register_task,
)

__all__ = [
    "Dataset",
    "Metric",
    "Objective",
    "ScorerOutput",
    "Task",
    "TaskError",
    "TaskInstance",
    "ToolEnvironment",
    "Verdict",
    "VerifyResult",
    "answer_match",
    "exact_match",
    "load_card",
    "numeric_close",
    "read_csv",
    "read_jsonl",
    "register_task",
]

CARD_SCHEMA_VERSION = 1
_CARD_KNOWN_KEYS = frozenset({
    "schema_version", "source", "id", "inputs", "kind", "answer",
    "scorer", "scorer_options", "split",
    # Informational: where the data came from and its license, as `task from` writes it.
    # Read onto the task as ``meta``; nothing scores or splits by it.
    "meta",
})


# ── Dataset ──────────────────────────────────────────────────────────────

class Dataset:
    """A collection of items, each a dict with a unique ``"id"`` key.

    Subclass this and implement ``__len__`` and ``__getitem__``.  Declare
    ``inputs`` (the fields any workflow node sees) and ``answer`` (the
    field name of the gold answer, shown to analysts as the label).
    """

    #: The item fields a workflow node sees; every other field is hidden.
    inputs: tuple[str, ...] = ()
    #: The field name of the gold answer (grader-side, shown as the label).
    answer: str = ""

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, index: int) -> dict[str, Any]:
        raise NotImplementedError

    def transform(self, item: dict[str, Any], seed: int) -> dict[str, Any]:
        """Return a seed-dependent variant of *item* (e.g. shuffled choices).

        The default returns the item unchanged.  Override to vary items by
        seed — the loop passes the evaluation's seed so the same item is
        presented differently on each evaluation.
        """
        return item

    split: dict[str, Any] | None = None
    files: tuple[str, ...] = ()
    tools: ToolEnvironment | None = None
    context: tuple[str, ...] = ()

    def reference_output(self, item: dict[str, Any]) -> str | Mapping[str, Path] | None:
        """The gold output for *item*, used by ``task check``.

        Return a string (the reply text) or a mapping of graded-file names to
        source paths (for tasks that work on files).  Return ``None`` when no
        reference is available.  The default returns ``item[self.answer]`` as a
        string when ``answer`` is set.
        """
        if not self.answer:
            return None
        val = item.get(self.answer)
        if val is None:
            return None
        return str(val)

    def setup(self, item: dict[str, Any], workspace: Path) -> None:
        """Prepare the workspace for one item.  Nothing by default."""


# ── Verdict ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Verdict:
    """What one item's pass was worth.

    A scorer of a Task that declares ``metrics`` reports each value, and each declared
    component's, under exactly the declared names; ``score`` is then the primary metric's
    value and may be left unset (`refactory_dsh.objective`)."""

    score: float | None = None
    passed: bool = False
    prediction: str = ""
    metrics: Mapping[str, float] = field(default_factory=dict)
    components: Mapping[str, float] = field(default_factory=dict)
    constraints_broken: tuple[str, ...] = ()


# ── Scorer output ────────────────────────────────────────────────────────

class ScorerOutput:
    """The output handed to a scorer function."""

    __slots__ = ("reply", "files")

    def __init__(self, reply: str, files: Mapping[str, Path]):
        self.reply = reply
        self.files = files


# ── Built-in scorers ────────────────────────────────────────────────────

def exact_match(item: dict[str, Any], output: ScorerOutput) -> Verdict:
    """Score 1 when ``output.reply`` exactly matches the item's answer."""
    expected = str(item.get("answer", "")).strip()
    actual = output.reply.strip()
    ok = actual == expected
    return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=actual)


_ANSWER_PREFIX = re.compile(
    r"^(?:final\s+answer\s*:|the\s+answer\s+is\s*|answer\s*:)\s*",
    re.IGNORECASE,
)
_STRIP_CHARS = "`'\"$*"


_FENCE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def _normalize_answer(text: str) -> str:
    """Extract and normalize a final answer from text."""
    stripped = text.strip()
    fence = _FENCE.search(stripped)
    if fence:
        stripped = fence.group(1).strip()
    lines = stripped.splitlines()
    final = ""
    for line in reversed(lines):
        line = line.strip()
        if line:
            final = line
            break
    final = _ANSWER_PREFIX.sub("", final)
    final = final.strip(_STRIP_CHARS + " ")
    final = final.rstrip(".")
    return " ".join(final.split()).lower()


_NUMERIC_CLEAN = re.compile(r"[,\s_]")
_UNICODE_MINUS = "\u2212"
_BOXED = re.compile(r"\\boxed\{([^}]*)\}")


def _clean_numeric(s: str) -> str:
    """Normalise a string toward something ``float()`` accepts."""
    s = s.strip()
    m = _BOXED.search(s)
    if m:
        s = m.group(1).strip()
    s = s.replace(_UNICODE_MINUS, "-")
    s = _NUMERIC_CLEAN.sub("", s)
    return s


def _as_number(s: str) -> float | None:
    try:
        return float(_clean_numeric(s))
    except (ValueError, OverflowError):
        return None


def numeric_close(
    item: dict[str, Any],
    output: ScorerOutput,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-4,
) -> Verdict:
    """Score 1 when ``|reply − answer| ≤ max(abs_tol, rel_tol · |answer|)``."""
    expected_raw = str(item.get("answer", "")).strip()
    actual_raw = _normalize_answer(output.reply)
    try:
        expected = float(_clean_numeric(expected_raw))
    except (ValueError, OverflowError):
        return Verdict(score=0.0, passed=False, prediction=actual_raw)
    actual_cleaned = _clean_numeric(actual_raw)
    try:
        actual = float(actual_cleaned)
    except (ValueError, OverflowError):
        return Verdict(score=0.0, passed=False, prediction=actual_raw)
    if expected != expected or actual != actual:  # NaN
        return Verdict(score=0.0, passed=False, prediction=actual_raw)
    if expected == float("inf") or expected == float("-inf"):
        ok = actual == expected
        return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=actual_raw)
    tol = max(abs_tol, rel_tol * abs(expected))
    ok = abs(actual - expected) <= tol
    return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=actual_raw)


def answer_match(item: dict[str, Any], output: ScorerOutput) -> Verdict:
    """Score 1 when the reply's final answer matches the item's answer.

    Strips common answer prefixes, surrounding formatting, and trailing
    periods; compares case-insensitively with whitespace collapsed.
    Numeric values are compared by value (``"4.0"`` equals ``"4"``).
    """
    expected_raw = str(item.get("answer", "")).strip()
    expected = _normalize_answer(expected_raw)
    actual = _normalize_answer(output.reply)
    if actual == expected:
        ok = True
    else:
        en = _as_number(expected)
        an = _as_number(actual)
        ok = en is not None and an is not None and en == an
    return Verdict(score=1.0 if ok else 0.0, passed=ok, prediction=actual)


# What each built-in scorer measures, declared with it (docs/objectives.md): a Task built
# on one (a task card, or ``Task(dataset, scorer=...)``) that declares no ``metrics`` of
# its own takes these. A scorer of your own may carry the same ``metrics`` attribute.
exact_match.metrics = {"exact_match": Metric(  # type: ignore[attr-defined]
    "1 when the reply, with surrounding whitespace stripped, is exactly the item's "
    "answer, else 0", "maximize")}
numeric_close.metrics = {"numeric_close": Metric(  # type: ignore[attr-defined]
    "1 when the reply's final answer is a number within the tolerance of the item's "
    "answer (by default 1e-6, or 1e-4 of its size), else 0", "maximize")}
answer_match.metrics = {"answer_match": Metric(  # type: ignore[attr-defined]
    "1 when the reply's final answer, with an answer prefix, quotes and a closing "
    "period stripped, equals the item's answer ignoring case and spacing (numbers by "
    "value), else 0", "maximize")}


def _scorer_metrics(scorer: Any) -> Mapping[str, Metric]:
    """The ``metrics`` a scorer function declares for itself (a built-in, a
    ``functools.partial`` of one, or your own function with the attribute); none
    otherwise."""
    found = getattr(scorer, "metrics", None) or getattr(getattr(scorer, "func", None),
                                                         "metrics", None)
    return dict(found) if isinstance(found, Mapping) else {}


# ── Readers ──────────────────────────────────────────────────────────────

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, assigning ``id`` where absent."""
    rows: list[dict[str, Any]] = []
    with open(path) as fh:
        for index, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                row = {"value": row}
            row.setdefault("id", str(index))
            rows.append(row)
    return rows


def read_csv(path: str | Path) -> list[dict[str, Any]]:
    """Read a CSV file into a list of dicts, assigning ``id`` where absent."""
    rows: list[dict[str, Any]] = []
    with open(path, newline="") as fh:
        for index, row in enumerate(_csv.DictReader(fh)):
            row.setdefault("id", str(index))
            rows.append(dict(row))
    return rows


# ── Stratified-split helpers ────────────────────────────────────────────

_UNSET: Any = object()
_POOLED_KEY = "\xff__pooled__"
_MAX_AUTO_DISTINCT = 50
_MIN_PER_VALUE = 3
_MIN_GROUP_SIZE = 3
_NUM_QUANTILE_BINS = 5


def _lr_alloc(n: int, parts: list[tuple[str, float]]) -> dict[str, int]:
    """Largest-remainder allocation of *n* items among named parts.

    *parts* is ``[("val", frac), ("test", frac)]``; ``"train"`` gets the
    remainder.  Returns ``{name: count}``.
    """
    exact: dict[str, float] = {name: n * frac for name, frac in parts}
    exact["train"] = n - sum(exact.values())
    floored = {name: int(v) for name, v in exact.items()}
    leftover = n - sum(floored.values())
    remainders = sorted(
        ((v - floored[name], name) for name, v in exact.items()),
        key=lambda x: (-x[0], x[1]),
    )
    for _, name in remainders:
        if leftover <= 0:
            break
        floored[name] += 1
        leftover -= 1
    return floored


def _is_numeric(v: Any) -> bool:
    if isinstance(v, (int, float)):
        return True
    if isinstance(v, str):
        try:
            float(v)
            return True
        except (ValueError, OverflowError):
            return False
    return False


def _bin_numeric(id_values: dict[str, Any], n_bins: int = _NUM_QUANTILE_BINS) -> dict[str, list[str]]:
    """Bin items into equal-size quantile groups by their numeric value."""
    items_sorted = sorted(id_values.items(), key=lambda x: float(x[1]))
    n = len(items_sorted)
    groups: dict[str, list[str]] = {}
    for i, (id_, _) in enumerate(items_sorted):
        bin_idx = min(i * n_bins // n, n_bins - 1)
        groups.setdefault(f"q{bin_idx}", []).append(id_)
    return groups


def _build_strata(
    instances: list[TaskInstance], field: str,
) -> dict[str, list[str]]:
    """Group instance IDs by *field* value; numeric fields are binned."""
    id_values: dict[str, Any] = {}
    for inst in instances:
        id_values[str(inst.id)] = inst.metadata.get(field)

    all_numeric = id_values and all(_is_numeric(v) for v in id_values.values())
    if all_numeric:
        numeric = {id_: float(v) for id_, v in id_values.items()}
        if len(set(numeric.values())) > _NUM_QUANTILE_BINS:
            return _bin_numeric(id_values)

    groups: dict[str, list[str]] = {}
    for id_, v in id_values.items():
        groups.setdefault(str(v) if v is not None else "__none__", []).append(id_)
    return groups


def _auto_stratify_field(
    dataset: "Dataset", instances: list[TaskInstance],
) -> str | None:
    """Return the answer field if it qualifies for auto-stratification."""
    answer = getattr(dataset, "answer", "")
    if not answer:
        return None
    values: list[Any] = []
    for inst in instances:
        val = inst.metadata.get(answer)
        if val is None or not isinstance(val, str):
            return None
        values.append(val)
    if not values:
        return None
    counts = _Counter(values)
    if len(counts) > _MAX_AUTO_DISTINCT:
        return None
    if any(c < _MIN_PER_VALUE for c in counts.values()):
        return None
    return answer


def _stratified_manifest(
    instances: list[TaskInstance],
    field: str,
    val_frac: float,
    test_frac: float,
    rng: Any,
) -> dict[str, list[str]]:
    """Build a train/val/test manifest with stratified allocation."""
    raw_groups = _build_strata(instances, field)

    pooled: list[str] = []
    regular: dict[str, list[str]] = {}
    for key, members in raw_groups.items():
        if len(members) < _MIN_GROUP_SIZE:
            pooled.extend(members)
        else:
            regular[key] = members
    if pooled:
        regular[_POOLED_KEY] = pooled

    parts_fracs: list[tuple[str, float]] = []
    if val_frac > 0:
        parts_fracs.append(("val", val_frac))
    if test_frac > 0:
        parts_fracs.append(("test", test_frac))

    train_ids: list[str] = []
    val_ids: list[str] = []
    test_ids: list[str] = []
    for key in sorted(regular, key=str):
        members = list(regular[key])
        if rng is not None:
            rng.shuffle(members)
        else:
            members.sort()
        alloc = _lr_alloc(len(members), parts_fracs)
        idx = 0
        n_train = alloc.get("train", 0)
        train_ids.extend(members[idx: idx + n_train])
        idx += n_train
        n_val = alloc.get("val", 0)
        val_ids.extend(members[idx: idx + n_val])
        idx += n_val
        n_test = alloc.get("test", 0)
        test_ids.extend(members[idx: idx + n_test])

    manifest: dict[str, list[str]] = {"train": train_ids}
    if val_ids:
        manifest["val"] = val_ids
    if test_ids:
        manifest["test"] = test_ids
    return manifest


# ── Task: the object a package exposes ───────────────────────────────────

class Task(_BaseTask):
    """A ``Dataset`` paired with a scorer: the object a package exposes.

    Subclasses ``refactory_dsh.task.Task`` so every consumer (the walker,
    the spine, profiles, the loop) works without changes.

    When a subclass does not set ``grader_fields`` as a class attribute,
    it is computed from the dataset's ``inputs``: every field not in
    ``inputs`` (and not ``id``) is hidden, including ``path``.  A
    subclass that needs ``path`` visible adds it to ``inputs``.

    ``graded_files``, ``grader_outputs`` and ``item_files`` must be class
    attributes (the validator reads them from the class, never the
    instance); subclasses set them.
    """

    _dataset_api = True
    _reply_correct_fn: Callable[[str, Mapping[str, Any]], bool | None] | None = None
    _item_meta_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None
    _item_context_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None
    _train_feedback_on: bool = False

    def __init__(
        self,
        dataset: Dataset,
        *,
        scorer: Callable[..., Verdict | float] | None = None,
        train_feedback: bool = False,
        reply_correct_fn: Callable[[str, Mapping[str, Any]], bool | None] | None = None,
        item_meta_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
        item_context_fn: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
    ):
        super().__init__()
        self._dataset = dataset
        self._scorer_fn = scorer
        if not type(self).metrics and _scorer_metrics(scorer):
            # The scorer says what it measures (the built-in ones do): a Task that
            # declares no metrics of its own measures that.
            self.metrics = _scorer_metrics(scorer)
        self._train_feedback_on = train_feedback
        self._offers_train_feedback = train_feedback
        self._reply_correct_fn = reply_correct_fn
        self._reads_replies = reply_correct_fn is not None
        self._item_meta_fn = item_meta_fn
        self._item_context_fn = item_context_fn
        self._auto_grader_fields = "grader_fields" not in type(self).__dict__
        cls_graded = type(self).graded_files
        self._ds_graded_files = cls_graded if cls_graded else (
            ("answer.txt",) if scorer else ()
        )
        if self._auto_grader_fields:
            try:
                n = len(dataset)
            except (NotImplementedError, Exception):
                n = 0
            if n > 0:
                first = dataset[0]
                visible = set(dataset.inputs) | {"id"}
                hidden = [k for k in first if k not in visible]
                # instances() auto-fills label/label_text from the answer field;
                # include them now so grader_fields is complete before instances().
                if dataset.answer and dataset.answer in first and "label" not in first:
                    for derived in ("label", "label_text"):
                        if derived not in visible and derived not in hidden:
                            hidden.append(derived)
                self.grader_fields = tuple(hidden)

    def instances(
        self, *, part: str | None = None, seed: int | None = None,
    ) -> list[TaskInstance]:
        ds = self._dataset
        has_transform = type(ds).transform is not Dataset.transform
        result: list[TaskInstance] = []
        for i in range(len(ds)):
            item = dict(ds[i])
            if "id" not in item:
                raise TaskError(f"item at index {i} has no 'id' field")
            if seed is not None and has_transform:
                item = dict(ds.transform(item, seed))
            mid = {k: v for k, v in item.items() if k != "id"}
            # Auto-fill label/label_text from the answer field.
            if ds.answer and ds.answer in mid and "label" not in mid:
                answer_val = mid[ds.answer]
                if isinstance(answer_val, dict):
                    if "label" in answer_val:
                        mid["label"] = str(answer_val["label"])
                    if "text" in answer_val and "label_text" not in mid:
                        mid["label_text"] = str(answer_val["text"])
                else:
                    mid["label"] = str(answer_val)
                    if "label_text" not in mid:
                        mid["label_text"] = str(answer_val)
            path = mid.pop("path", None)
            result.append(TaskInstance(
                id=str(item["id"]),
                path=str(path) if path is not None else None,
                metadata=mid,
            ))
        if result and self._auto_grader_fields:
            first = {"id": result[0].id, **result[0].metadata}
            if result[0].path is not None:
                first["path"] = result[0].path
            visible = set(ds.inputs) | {"id"}
            self.grader_fields = tuple(k for k in first if k not in visible)
        return result

    def setup(
        self, instance: TaskInstance, workspace: Path,
        *, part: str | None = None, seed: int | None = None,
    ) -> None:
        if type(self._dataset).setup is not Dataset.setup:
            item = {"id": instance.id, **instance.metadata}
            if instance.path:
                item["path"] = instance.path
            self._dataset.setup(item, workspace)

    def verify(
        self, instance: TaskInstance, workspace: Path,
        *, part: str | None = None, seed: int | None = None,
    ) -> VerifyResult | None:
        if self._scorer_fn is None:
            return None
        item = {"id": instance.id, **instance.metadata}
        if instance.path:
            item["path"] = instance.path
        reply_text = ""
        if self._ds_graded_files:
            answer_file = workspace / self._ds_graded_files[0]
            if answer_file.exists():
                reply_text = answer_file.read_text()
        files: dict[str, Path] = {}
        for entry in sorted(workspace.iterdir()):
            if entry.is_file():
                files[entry.name] = entry
        output = ScorerOutput(reply=reply_text, files=files)
        result = self._scorer_fn(item, output)
        if isinstance(result, (int, float)):
            score = float(result)
            return VerifyResult(passed=score > 0, score=score)
        if isinstance(result, Verdict):
            return VerifyResult(
                passed=result.passed, score=result.score,
                prediction=result.prediction,
                metrics=result.metrics, components=result.components,
                constraints_broken=result.constraints_broken,
            )
        return None

    def train_feedback(
        self, instance: TaskInstance, workspace: Path,
        *, part: str | None = None, seed: int | None = None,
    ) -> Any:
        if not self._train_feedback_on:
            return None
        return super().train_feedback(instance, workspace, part=part, seed=seed)

    def reply_correct(self, reply: str, metadata: Mapping[str, Any]) -> bool | None:
        if self._reply_correct_fn is not None:
            return self._reply_correct_fn(reply, metadata)
        return None

    def item_meta(self, metadata: Mapping[str, Any]) -> dict[str, Any]:
        if self._item_meta_fn is not None:
            return self._item_meta_fn(metadata)
        return super().item_meta(metadata)

    def item_context_values(self, metadata: Mapping[str, Any]) -> dict[str, Any]:
        if self._item_context_fn is not None:
            return self._item_context_fn(metadata)
        return super().item_context_values(metadata)

    def _effective_stratify(self) -> str | None:
        """Return the field name being stratified on, or ``None``."""
        split = getattr(self._dataset, "split", None)
        if not split or not isinstance(split, dict):
            return None
        raw = split.get("stratify", _UNSET)
        if raw is _UNSET:
            return _auto_stratify_field(self._dataset, self.instances())
        if raw is False or not raw:
            return None
        return str(raw)

    def parts_manifest(self) -> dict[str, list[str]] | None:
        """Compute a train/val/test ID-list manifest from the dataset's split spec.

        Supports an optional ``stratify`` key: a field name for stratified
        splitting, ``False`` to disable, or omitted for auto-detection (the
        answer field is used when it is categorical with ≤ 50 distinct values,
        each appearing ≥ 3 times).
        """
        import random as _random

        split = getattr(self._dataset, "split", None)
        if not split or not isinstance(split, dict):
            return None

        instances = self.instances()
        split_seed = split.get("seed")
        rng = _random.Random(int(split_seed)) if split_seed is not None else None

        val_frac = float(split.get("val", 0.0))
        test_frac = float(split.get("test", 0.0))
        if val_frac < 0 or test_frac < 0:
            raise TaskError(
                f"split fractions must be non-negative: val={val_frac}, test={test_frac}"
            )
        if val_frac + test_frac >= 1.0:
            raise TaskError(
                f"split fractions must sum to less than 1: val={val_frac} + test={test_frac} = {val_frac + test_frac}"
            )

        strat_field = self._effective_stratify()
        if strat_field:
            return _stratified_manifest(
                instances, strat_field, val_frac, test_frac, rng,
            )

        ids = [str(inst.id) for inst in instances]
        if rng is not None:
            rng.shuffle(ids)
        else:
            ids = sorted(ids)
        n = len(ids)
        n_test = max(0, int(round(n * test_frac)))
        n_val = max(0, int(round(n * val_frac)))
        train_ids = ids[: n - n_test - n_val]
        val_ids = ids[n - n_test - n_val: n - n_test] if n_val else None
        test_ids = ids[n - n_test:] if n_test else None
        manifest: dict[str, list[str]] = {"train": train_ids}
        if val_ids is not None:
            manifest["val"] = val_ids
        if test_ids is not None:
            manifest["test"] = test_ids
        return manifest


# ── Card loading ─────────────────────────────────────────────────────────

_SCORERS: dict[str, Callable] = {
    "exact_match": exact_match,
    "answer_match": answer_match,
    "numeric_close": numeric_close,
}


def _resolve_scorer(
    name: str,
    scorer_options: dict[str, Any] | None = None,
    *,
    card_dir: Path | None = None,
) -> Callable:
    """Resolve a scorer by built-in name or ``module:fn`` reference."""
    builtin = _SCORERS.get(name)
    if builtin is not None:
        if scorer_options:
            if name != "numeric_close":
                import warnings
                warnings.warn(
                    f"[scorer_options] is ignored for scorer {name!r} "
                    f"(only numeric_close uses it)",
                    stacklevel=2,
                )
            else:
                import functools
                return functools.partial(builtin, **scorer_options)
        return builtin
    if ":" in name:
        mod_name, fn_name = name.rsplit(":", 1)
        import importlib
        import importlib.util
        import sys
        mod = None
        if card_dir is not None:
            local_file = Path(card_dir) / f"{mod_name}.py"
            if local_file.is_file():
                unique_name = f"_card_scorer_{id(card_dir)}_{mod_name}"
                spec = importlib.util.spec_from_file_location(unique_name, local_file)
                if spec and spec.loader:
                    cd = str(card_dir)
                    appended = cd not in sys.path
                    if appended:
                        sys.path.append(cd)
                    try:
                        mod = importlib.util.module_from_spec(spec)
                        sys.modules[unique_name] = mod
                        spec.loader.exec_module(mod)
                    except Exception as exc:
                        sys.modules.pop(unique_name, None)
                        raise TaskError(f"scorer {name!r}: error loading {local_file}: {exc}") from exc
        if mod is None:
            try:
                mod = importlib.import_module(mod_name)
            except ImportError as exc:
                raise TaskError(f"scorer {name!r}: cannot import {mod_name!r}: {exc}") from exc
        fn = getattr(mod, fn_name, None)
        if fn is None:
            raise TaskError(f"scorer {name!r}: {mod_name!r} has no attribute {fn_name!r}")
        if not callable(fn):
            raise TaskError(f"scorer {name!r}: {mod_name}.{fn_name} is not callable")
        return fn
    raise TaskError(
        f"scorer {name!r}: unknown; built-in scorers: "
        f"{', '.join(_SCORERS)}; for a custom scorer use 'module:fn'"
    )


class _CardDataset(Dataset):
    """A Dataset built from a TOML card."""

    choices_field: str | None = None

    def __init__(self, rows: list[dict[str, Any]], *, inputs: tuple[str, ...],
                 answer: str, id_field: str = "id", kind: str = ""):
        self.rows = rows
        self.inputs = inputs
        self.answer = answer
        self.kind = kind
        if id_field != "id":
            for row in self.rows:
                if id_field in row:
                    row["id"] = str(row[id_field])
        if answer and answer != "answer":
            has_answer_col = any("answer" in row for row in self.rows)
            if has_answer_col:
                raise TaskError(
                    f"card declares answer = {answer!r} but rows also have an "
                    f"'answer' column; rename or remove one to avoid ambiguity"
                )
            for row in self.rows:
                if answer in row:
                    row["answer"] = row[answer]
        if kind == "classification":
            self.choices_field = answer or "answer"

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


def load_card(path: str | Path) -> Task:
    """Build a ``Task`` from a TOML card file."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]

    import warnings

    path = Path(path)
    with open(path, "rb") as fh:
        card = tomllib.load(fh)

    from refactory_dsh.format_version import check_schema_version
    check_schema_version(card, current=CARD_SCHEMA_VERSION, origin=str(path))

    unknown = set(card) - _CARD_KNOWN_KEYS
    for key in sorted(unknown):
        warnings.warn(f"{path}: unknown task-card key {key!r}", stacklevel=2)

    source = card.get("source", "")
    id_field = card.get("id", "id")
    inputs = tuple(card.get("inputs", []))
    kind = card.get("kind", "")
    if "answer" in card:
        answer = card["answer"]
    elif kind == "score-only":
        answer = ""
    else:
        answer = "answer"
    scorer_name = card.get("scorer", "exact_match")
    split_spec = card.get("split")

    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = path.parent / source_path

    suffix = source_path.suffix.lower()
    if suffix == ".jsonl":
        rows = read_jsonl(source_path)
    elif suffix == ".csv":
        rows = read_csv(source_path)
    else:
        raise TaskError(
            f"card source {source!r}: unsupported format {suffix!r}"
        )

    scorer_options = card.get("scorer_options")
    scorer = _resolve_scorer(scorer_name, scorer_options, card_dir=path.parent.resolve())

    ds = _CardDataset(rows, inputs=inputs, answer=answer, id_field=id_field, kind=kind)
    card_cls = type("CardTask", (Task,), {"graded_files": ("answer.txt",)})
    task = card_cls(ds, scorer=scorer)

    if split_spec and isinstance(split_spec, dict):
        ds.split = dict(split_spec)
    meta = card.get("meta")
    if meta is not None and not isinstance(meta, dict):
        raise TaskError(f"{path}: [meta] must be a table (source, license, …), got {type(meta).__name__}")
    task.meta = dict(meta or {})

    return task
