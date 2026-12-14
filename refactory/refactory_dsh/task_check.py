"""``refactory task check``: offline sanity checks for a Task.

Checks (each reports PASS, FAIL, WARN or SKIP with item ids and a reason):

1. **Reference-output scoring** — the gold answer scores full marks; empty and
   garbage outputs score zero.  For QA tasks, the gold answer wrapped in typical
   reply formats is also checked; a scorer that passes the bare form but fails a
   wrapped form is flagged as *format-fragile* (WARN, not FAIL).
2. **Scorer determinism** — the same output scored twice gives the same result.
3. **Leaks** — the answer readable from the item file nodes actually receive.
4. **IDs and split** — unique IDs, no ID in two parts.
5. **Label balance** — for multiple-choice tasks, the distribution of correct
   positions/labels.

The blind baseline and ``--power`` come in a later change; the architecture
leaves a clear place for them (additional check functions that make model calls).
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from refactory_dsh.task import Task, TaskError, load_task, node_item
from refactory_dsh.tasks import Dataset, ScorerOutput, Task as DsTask, Verdict

# ── constants ───────────────────────────────────────────────────────────

LABEL_IMBALANCE_RATIO = 1.5

GOLD_CASE_NAMES = ("gold", "gold_pred")


# ── result types ────────────────────────────────────────────────────────

@dataclass
class CheckResult:
    name: str
    status: str  # PASS, FAIL, WARN, SKIP
    message: str = ""
    items: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "status": self.status}
        if self.message:
            d["message"] = self.message
        if self.items:
            d["items"] = self.items
        if self.details:
            d["details"] = self.details
        return d


@dataclass
class CheckReport:
    task_ref: str
    checks: list[CheckResult] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def exit_code(self) -> int:
        return 1 if any(c.status == "FAIL" for c in self.checks) else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_ref": self.task_ref,
            "checks": [c.to_dict() for c in self.checks],
            "elapsed_s": round(self.elapsed_s, 2),
            "exit_code": self.exit_code,
        }

    def render(self) -> str:
        lines: list[str] = []
        for c in self.checks:
            line = f"  {c.status:<4}  {c.name}"
            if c.message:
                line += f"  — {c.message}"
            lines.append(line)
            if c.items:
                ids = ", ".join(c.items[:20])
                if len(c.items) > 20:
                    ids += f" … ({len(c.items)} total)"
                lines.append(f"        items: {ids}")
            for key, val in c.details.items():
                lines.append(f"        {key}: {val}")
        lines.append(f"\n  {self.closing()}")
        return "\n".join(lines)

    def closing(self) -> str:
        """The last line: how many checks ran, or, when none of them scored anything,
        what the counts mean and what shows the scorer at work."""
        if any(c.name in _SCORING_CHECKS and c.status != "SKIP" for c in self.checks):
            return f"{len(self.checks)} checks in {self.elapsed_s:.1f}s"
        counts = [f"{sum(c.status == status for c in self.checks)} {word}"
                  for status, word in (("PASS", "passed"), ("WARN", "warned"),
                                       ("FAIL", "failed"), ("SKIP", "skipped"))
                  if any(c.status == status for c in self.checks)]
        return (f"{', '.join(counts)}: the scorer was not exercised. Run the mode on a few "
                "items to see it score.")


#: The checks that call the Task's scorer: when all of them SKIP, it never ran.
_SCORING_CHECKS = frozenset({"reference_scoring", "scorer_determinism", "scorer_callable"})


# ── workdir plumbing (reuses task_fixtures machinery) ───────────────────

def _build_graph(task_ref: str) -> dict[str, Any]:
    from refactory_dsh import nn
    from refactory_dsh.nn.executor import CURRENT_ITEM

    graph = nn.Graph()
    graph.add(nn.Node(
        "data", "data", subgraph_entry="work", subgraph_exit="work",
        writes=(CURRENT_ITEM,), produces=("item_scores",), task_ref=task_ref,
    ))
    graph.add(nn.Node("work", "op", call="loop_ops:noop", reads=(CURRENT_ITEM,)))
    graph.connect("data", "work")
    return {"graph": graph.to_state()}


def _make_workdir(tmpdir: Path, state: dict[str, Any]) -> tuple[Path, Any]:
    from refactory_dsh import lowering
    from refactory_dsh.items import data_node

    workdir = Path(tmpdir) / "run"
    workdir.mkdir(parents=True, exist_ok=True)
    lowering.write_declarations(state, workdir)
    node = data_node(workdir, "data")
    return workdir, node


# ── scoring helpers ─────────────────────────────────────────────────────

_SCORE_COUNTER = 0


def _score_reply(
    task: Task,
    item: dict[str, Any],
    reply_text: str,
    workdir_base: Path,
    state: dict[str, Any],
    index: int,
    *,
    files: dict[str, Path] | None = None,
) -> tuple[float | None, bool | None, str]:
    """Score a reply through the real command_begin/command_end path.

    Returns ``(score, passed, error)``.  *error* is empty on success, or the
    exception class+message (cut to 200 chars) on failure.
    """
    from refactory_dsh.items import command_begin, command_end

    global _SCORE_COUNTER
    _SCORE_COUNTER += 1
    run_dir = workdir_base / f"score_{_SCORE_COUNTER}"
    run_dir.mkdir(parents=True, exist_ok=True)
    workdir, node = _make_workdir(run_dir, state)

    try:
        begin_result = command_begin(node, workdir, index, concurrent=True, task=task)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"[:200]
        return None, None, reason

    if begin_result.get("pass_finished"):
        return None, None, "pass already finished"

    pass_dir_str = begin_result.get("pass_dir")
    if not pass_dir_str:
        return None, None, "command_begin returned no pass_dir"

    pass_dir = Path(pass_dir_str)

    graded = getattr(task, "graded_files", None) or ("answer.txt",)
    if files:
        for name, src in files.items():
            dst = pass_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src), str(dst))
    elif graded:
        answer_file = pass_dir / graded[0]
        answer_file.parent.mkdir(parents=True, exist_ok=True)
        answer_file.write_text(reply_text)

    try:
        end_result = command_end(node, workdir, index, concurrent=True, task=task)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"[:200]
        return None, None, reason

    error_text = end_result.get("error_text")
    if error_text:
        return None, None, str(error_text)[:200]
    score = end_result.get("score")
    passed = end_result.get("passed")
    if score is None:
        reason = end_result.get("error", "scorer returned no score")
        return None, None, str(reason)[:200]
    return score, passed, ""


def _resolve_cases(
    cases_dir: Path | None, item_id: str,
) -> dict[str, Path] | None:
    """Find gold-case files under ``<cases_dir>/<item_id>/<case>/<files>``.

    Accepts case names ``gold`` and ``gold_pred``.
    """
    if cases_dir is None:
        return None
    item_dir = cases_dir / item_id
    if not item_dir.is_dir():
        return None
    for name in GOLD_CASE_NAMES:
        case_dir = item_dir / name
        if case_dir.is_dir():
            files: dict[str, Path] = {}
            for f in case_dir.rglob("*"):
                if f.is_file():
                    files[str(f.relative_to(case_dir))] = f
            if files:
                return files
    return None


def _get_reference_output(
    task: Task, item: dict[str, Any],
) -> str | Mapping[str, Path] | None:
    """Get the reference output for an item via the Dataset hook."""
    if not isinstance(task, DsTask):
        return None
    return task._dataset.reference_output(item)


def _wrap_formats(answer: str) -> list[tuple[str, str]]:
    """Wrap an answer in typical reply formats for format-fragility testing."""
    return [
        ("bare_reply", f"The answer is {answer}."),
        ("fenced", f"```\n{answer}\n```"),
        ("trailing_ws", f"{answer}  \n"),
    ]


_GARBAGE_COUNTER = 0


def _garbage_files(task: Task, tmpdir: Path) -> dict[str, Path]:
    """Generate garbage files for each graded file the task declares."""
    global _GARBAGE_COUNTER
    _GARBAGE_COUNTER += 1
    graded = getattr(task, "graded_files", None) or ("answer.txt",)
    garbage_dir = tmpdir / f"garbage_{_GARBAGE_COUNTER}"
    garbage_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    for name in graded:
        p = garbage_dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ZZZGARBAGE_XYZ_42!!!")
        result[name] = p
    return result


# ── individual checks ──────────────────────────────────────────────────

def check_reference_scoring(
    task: Task,
    items: list[tuple[int, dict[str, Any]]],
    state: dict[str, Any],
    tmpdir: Path,
    *,
    cases_dir: Path | None = None,
) -> CheckResult:
    """Check 1: reference output scores full marks; empty/garbage score zero."""
    gold_fail: list[str] = []
    empty_pass: list[str] = []
    garbage_pass: list[str] = []
    fragile_items: list[str] = []
    skipped_items: list[str] = []
    error_items: list[str] = []
    error_reasons: dict[str, str] = {}
    checked = 0

    for ds_index, item in items:
        item_id = str(item.get("id", ds_index))

        ref_output = _get_reference_output(task, item)

        case_files = _resolve_cases(cases_dir, item_id) if cases_dir else None
        if case_files:
            score, passed, err = _score_reply(
                task, item, "", tmpdir, state, ds_index, files=case_files,
            )
            if err:
                error_items.append(item_id)
                error_reasons[item_id] = err
            elif score is not None and not passed:
                gold_fail.append(item_id)
            checked += 1
            score_e, passed_e, err_e = _score_reply(
                task, item, "", tmpdir, state, ds_index,
            )
            if err_e:
                error_items.append(item_id)
                error_reasons[item_id] = err_e
            elif passed_e:
                empty_pass.append(item_id)
            g_files = _garbage_files(task, tmpdir)
            score_g, passed_g, err_g = _score_reply(
                task, item, "", tmpdir, state, ds_index, files=g_files,
            )
            if err_g:
                error_items.append(item_id)
                error_reasons[item_id] = err_g
            elif passed_g:
                garbage_pass.append(item_id)
            continue

        if isinstance(ref_output, Mapping):
            score, passed, err = _score_reply(
                task, item, "", tmpdir, state, ds_index, files=dict(ref_output),
            )
            if err:
                error_items.append(item_id)
                error_reasons[item_id] = err
            elif score is not None and not passed:
                gold_fail.append(item_id)
            checked += 1
            score_e, passed_e, err_e = _score_reply(
                task, item, "", tmpdir, state, ds_index,
            )
            if err_e:
                error_items.append(item_id)
                error_reasons[item_id] = err_e
            elif passed_e:
                empty_pass.append(item_id)
            g_files = _garbage_files(task, tmpdir)
            score_g, passed_g, err_g = _score_reply(
                task, item, "", tmpdir, state, ds_index, files=g_files,
            )
            if err_g:
                error_items.append(item_id)
                error_reasons[item_id] = err_g
            elif passed_g:
                garbage_pass.append(item_id)
            continue

        if ref_output is None:
            skipped_items.append(item_id)
            continue

        checked += 1

        score, passed, err = _score_reply(task, item, ref_output, tmpdir, state, ds_index)
        if err:
            error_items.append(item_id)
            error_reasons[item_id] = err
        elif score is not None and not passed:
            gold_fail.append(item_id)

        score_e, passed_e, err_e = _score_reply(task, item, "", tmpdir, state, ds_index)
        if err_e:
            error_items.append(item_id)
            error_reasons[item_id] = err_e
        elif passed_e:
            empty_pass.append(item_id)

        score_g, passed_g, err_g = _score_reply(
            task, item, "ZZZGARBAGE_XYZ_42!!!", tmpdir, state, ds_index,
        )
        if err_g:
            error_items.append(item_id)
            error_reasons[item_id] = err_g
        elif passed_g:
            garbage_pass.append(item_id)

        if not gold_fail or item_id not in gold_fail:
            for label, wrapped in _wrap_formats(ref_output):
                score_w, passed_w, _ = _score_reply(
                    task, item, wrapped, tmpdir, state, ds_index,
                )
                if not passed_w and passed:
                    fragile_items.append(item_id)
                    break

    if checked == 0:
        reason = "no reference output available"
        if cases_dir:
            reason += f" (cases dir: {cases_dir})"
        return CheckResult("reference_scoring", "SKIP", reason, skipped_items)

    problems: list[str] = []
    all_bad: list[str] = []
    if error_items:
        unique_errors = list(dict.fromkeys(error_items))
        problems.append(f"scorer error on {len(unique_errors)} item(s)")
        all_bad.extend(unique_errors)
    if gold_fail:
        problems.append(f"gold answer fails on {len(gold_fail)} item(s)")
        all_bad.extend(gold_fail)
    if empty_pass:
        problems.append(f"empty reply passes on {len(empty_pass)} item(s)")
        all_bad.extend(empty_pass)
    if garbage_pass:
        problems.append(f"garbage reply passes on {len(garbage_pass)} item(s)")
        all_bad.extend(garbage_pass)

    if problems:
        details: dict[str, Any] = {}
        if error_items:
            details["scorer_errors"] = error_reasons
        if gold_fail:
            details["gold_fail"] = gold_fail
        if empty_pass:
            details["empty_pass"] = empty_pass
        if garbage_pass:
            details["garbage_pass"] = garbage_pass
        return CheckResult(
            "reference_scoring", "FAIL", "; ".join(problems),
            list(dict.fromkeys(all_bad)), details,
        )

    if fragile_items:
        return CheckResult(
            "reference_scoring", "WARN",
            f"scorer is format-fragile on {len(fragile_items)} item(s): "
            "bare gold passes but typical reply formats fail (this is a warning, not a failure)",
            fragile_items,
        )

    return CheckResult("reference_scoring", "PASS", f"{checked} item(s) checked")


def check_determinism(
    task: Task,
    items: list[tuple[int, dict[str, Any]]],
    state: dict[str, Any],
    tmpdir: Path,
    *,
    task_ref: str = "",
    project: Path | None = None,
) -> CheckResult:
    """Check 2: the same output scored twice gives the same result."""
    nondeterministic: list[str] = []
    checked = 0

    for ds_index, item in items:
        item_id = str(item.get("id", ds_index))
        ref_output = _get_reference_output(task, item)
        if ref_output is None or isinstance(ref_output, Mapping):
            continue

        score1, passed1, err1 = _score_reply(task, item, ref_output, tmpdir, state, ds_index)
        fresh_task = load_task(task_ref, project=project) if task_ref else type(task)()
        score2, passed2, err2 = _score_reply(fresh_task, item, ref_output, tmpdir, state, ds_index)

        if err1 or err2:
            continue
        checked += 1
        if score1 != score2 or passed1 != passed2:
            nondeterministic.append(item_id)

    if checked == 0:
        return CheckResult(
            "scorer_determinism", "SKIP",
            "no items could be scored",
        )

    if nondeterministic:
        return CheckResult(
            "scorer_determinism", "FAIL",
            f"scorer gives different results on {len(nondeterministic)} item(s)",
            nondeterministic,
        )
    return CheckResult("scorer_determinism", "PASS", f"{checked} item(s) checked")


def check_leaks(
    task: Task,
    items: list[tuple[int, dict[str, Any]]],
) -> CheckResult:
    """Check 3: Can the answer be read from the item file nodes actually receive?

    Leak-matching rule:
    - Short or common answers (len <= 3, or in {0,1,"true","false","yes","no"}) are
      exempt to avoid false positives.
    - For multiple-choice tasks: the declared choices_field's values are exempt,
      since the right option's text is visible by design. But the correct label
      stated OUTSIDE the choices list is a leak.
    - Match by whole tokens: the answer must appear as a complete JSON value (string
      equality on a value in the visible item) or as a standalone word in a string
      value (word-boundary match), not as a substring of a longer token.
    - Structure match: if the answer is in a nested dict/list in a visible field,
      that is a leak.
    """
    import re

    leaked: list[str] = []
    checked = 0
    choices_field = getattr(task, "choices_field", None)
    if isinstance(task, DsTask):
        choices_field = getattr(task._dataset, "choices_field", None)

    for ds_index, item in items:
        item_id = str(item.get("id", ds_index))
        answer = _get_reference_output(task, item)
        if answer is None or isinstance(answer, Mapping):
            continue

        answer_str = str(answer).strip()
        checked += 1
        if len(answer_str) <= 3:
            continue
        if answer_str.lower() in {"0", "1", "true", "false", "yes", "no"}:
            continue

        visible = node_item(item, task)
        visible.pop("id", None)

        choices_values: set[str] = set()
        if choices_field and choices_field in visible:
            cv = visible[choices_field]
            if isinstance(cv, (list, tuple)):
                choices_values = {str(c).strip() for c in cv}
            elif isinstance(cv, dict):
                choices_values = {str(v).strip() for v in cv.values()}

        def _has_leak(value: Any, in_choices: bool = False) -> bool:
            if isinstance(value, str):
                val = value.strip()
                if val == answer_str:
                    if in_choices:
                        return False
                    return True
                pattern = r'(?<!\w)' + re.escape(answer_str) + r'(?!\w)'
                if re.search(pattern, val):
                    if in_choices:
                        return False
                    return True
                return False
            if isinstance(value, (int, float, bool)):
                if str(value).strip() == answer_str:
                    return not in_choices
                return False
            if isinstance(value, dict):
                return any(_has_leak(v) for v in value.values())
            if isinstance(value, (list, tuple)):
                return any(_has_leak(v) for v in value)
            return False

        for key, val in visible.items():
            in_choices = (key == choices_field)
            if in_choices and answer_str in choices_values:
                continue
            if _has_leak(val, in_choices=in_choices):
                leaked.append(item_id)
                break

    if checked == 0:
        return CheckResult("leaks", "SKIP", "no reference output available")

    if leaked:
        return CheckResult(
            "leaks", "FAIL",
            f"answer readable from visible item fields on {len(leaked)} item(s)",
            leaked,
            {"rule": (
                "Whole-token match of the gold answer in visible item fields. "
                "Short answers (<=3 chars) and common values (0/1/true/false/yes/no) "
                "are exempt. A declared choices_field is exempt (the right option's "
                "text is visible by design), but the label outside choices is a leak."
            )},
        )
    return CheckResult("leaks", "PASS")


def check_ids_and_split(
    task: Task,
    items: list[tuple[int, dict[str, Any]]],
) -> CheckResult:
    """Check 4: IDs are unique; no ID in two parts."""
    all_ids = [str(item.get("id", ds_idx)) for ds_idx, item in items]

    if not all_ids:
        return CheckResult("ids_and_split", "FAIL", "no items loaded")

    id_counts = Counter(all_ids)
    duplicates = [id_ for id_, count in id_counts.items() if count > 1]

    if duplicates:
        return CheckResult(
            "ids_and_split", "FAIL",
            f"{len(duplicates)} duplicate ID(s)",
            duplicates,
        )

    manifest = task.parts_manifest() if hasattr(task, "parts_manifest") else None
    if manifest:
        part_ids: dict[str, set[str]] = {}
        for part_name, ids in manifest.items():
            part_ids[part_name] = set(ids)

        overlap_items: list[str] = []
        parts_list = list(part_ids.keys())
        for i, p1 in enumerate(parts_list):
            for p2 in parts_list[i + 1:]:
                shared = part_ids[p1] & part_ids[p2]
                overlap_items.extend(shared)

        if overlap_items:
            return CheckResult(
                "ids_and_split", "FAIL",
                f"{len(overlap_items)} ID(s) appear in multiple parts",
                list(dict.fromkeys(overlap_items)),
            )

        details: dict[str, Any] = {
            "part_sizes": {p: len(ids) for p, ids in manifest.items()},
        }

        strat_field = (
            task._effective_stratify()
            if isinstance(task, DsTask) and hasattr(task, "_effective_stratify")
            else None
        )
        warn_msg = ""
        if strat_field:
            id_to_stratum: dict[str, str] = {}
            for ds_idx, item in items:
                id_ = str(item.get("id", ds_idx))
                val = item.get(strat_field)
                id_to_stratum[id_] = str(val) if val is not None else "__none__"

            overall = Counter(id_to_stratum.values())
            total = sum(overall.values())
            overall_pct = {k: 100.0 * v / total for k, v in overall.items()}

            strata_detail: dict[str, dict[str, int]] = {}
            skewed_parts: list[str] = []
            for part_name, pid_set in part_ids.items():
                part_counts: dict[str, int] = Counter(
                    id_to_stratum[id_] for id_ in pid_set if id_ in id_to_stratum
                )
                strata_detail[part_name] = dict(part_counts)
                part_total = sum(part_counts.values())
                if part_total > 0:
                    for stratum, cnt in part_counts.items():
                        part_pct = 100.0 * cnt / part_total
                        if abs(part_pct - overall_pct.get(stratum, 0)) > 10:
                            skewed_parts.append(part_name)
                            break

            details["strata"] = strata_detail
            if skewed_parts:
                warn_msg = (
                    f"stratum shares in {', '.join(sorted(skewed_parts))} "
                    f"differ from overall by >10pp"
                )

        msg = f"{len(all_ids)} items, {len(manifest)} parts"
        if strat_field:
            msg += f", stratified by {strat_field}"
        status = "WARN" if warn_msg else "PASS"
        if warn_msg:
            msg += f" — {warn_msg}"
        return CheckResult("ids_and_split", status, msg, details=details)

    return CheckResult(
        "ids_and_split", "PASS",
        f"{len(all_ids)} items, no split configured",
        details={"part_sizes": {"all": len(all_ids)}},
    )


def check_scorer_callable(
    task: Task,
    items: list[tuple[int, dict[str, Any]]],
    state: dict[str, Any],
    tmpdir: Path,
) -> CheckResult:
    """Check 6: score-only scorer can be called without raising."""
    if not isinstance(task, DsTask):
        return CheckResult("scorer_callable", "SKIP",
                           "only for tasks scored without an answer field")
    ds = task._dataset
    if getattr(ds, "answer", ""):
        return CheckResult("scorer_callable", "SKIP", "task has an answer field")
    if not items:
        return CheckResult("scorer_callable", "SKIP", "no items")
    ds_index, item = items[0]
    try:
        score, passed, err = _score_reply(task, item, "", tmpdir, state, ds_index)
        if err:
            return CheckResult(
                "scorer_callable", "FAIL",
                f"scorer raised on empty reply: {err}",
            )
    except Exception as exc:
        return CheckResult(
            "scorer_callable", "FAIL",
            f"scorer raised on empty reply: {exc}",
        )
    return CheckResult("scorer_callable", "PASS", "scorer ran on empty reply")


def check_label_balance(
    task: Task,
    items: list[tuple[int, dict[str, Any]]],
) -> CheckResult:
    """Check 5: label balance for classification tasks.

    Threshold: one option holds more than LABEL_IMBALANCE_RATIO (1.5) times its
    fair share.
    """
    choices_field = getattr(task, "choices_field", None)
    if isinstance(task, DsTask):
        choices_field = getattr(task._dataset, "choices_field", None)
    if not choices_field:
        return CheckResult("label_balance", "SKIP", "not a classification task")

    labels: list[str] = []
    for ds_index, item in items:
        answer = _get_reference_output(task, item)
        if answer is not None and not isinstance(answer, Mapping):
            labels.append(str(answer).strip())

    if not labels:
        return CheckResult("label_balance", "SKIP", "no labels available")

    counts = Counter(labels)
    n_labels = len(counts)
    if n_labels <= 1:
        return CheckResult(
            "label_balance", "SKIP",
            f"only {n_labels} distinct label(s)",
            details={"distribution": dict(counts)},
        )

    fair_share = len(labels) / n_labels
    threshold = fair_share * LABEL_IMBALANCE_RATIO
    skewed = {
        label: count for label, count in counts.items() if count > threshold
    }

    if skewed:
        return CheckResult(
            "label_balance", "WARN",
            f"label distribution is skewed: {dict(skewed)} "
            f"(threshold: {LABEL_IMBALANCE_RATIO}x fair share = {threshold:.1f})",
            details={
                "distribution": dict(counts),
                "threshold": f"{LABEL_IMBALANCE_RATIO}x fair share ({threshold:.1f})",
            },
        )
    return CheckResult(
        "label_balance", "PASS",
        details={"distribution": dict(counts)},
    )


# ── orchestrator ────────────────────────────────────────────────────────

def run_checks(
    task_ref: str,
    *,
    task: Task | None = None,
    items_limit: int | None = None,
    part: str | None = None,
    cases_dir: Path | None = None,
    project: Path | None = None,
) -> CheckReport:
    """Run every cheap check and return a report.

    Items are carried as ``(dataset_index, item_dict)`` tuples so that every
    check passes the true dataset index to ``command_begin``.
    """
    import sys

    t0 = time.monotonic()
    modules_before = set(sys.modules)
    path_before = list(sys.path)
    added = _project_packages(task_ref, project)
    try:
        return _run_checks(task_ref, task=task, items_limit=items_limit, part=part,
                           cases_dir=cases_dir, project=project, t0=t0)
    finally:
        if added is not None:
            from refactory_dsh import registry

            registry.uninstall_workspace(added)
            # The project's modules this check imported go too, so a later import in this
            # process finds the package again where it is, not this check's copy.
            for name in [name for name in sys.modules
                         if name.startswith("refactory_packages.") and name not in modules_before]:
                sys.modules.pop(name, None)
        sys.path[:] = path_before


def _project_packages(task_ref: str, project: Path | None) -> Path | None:
    """Make the project's packages importable for a ``module:Class`` reference, as
    `refactory run` does (`registry.install_workspace`), so a Task that lives in a package
    of the project (``refactory_packages.<name>.tasks:MyTask``) loads here too. The
    project is ``project`` when given, else the trusted one the person stands in
    (`paths.trusted_project`); an untrusted project's packages are never added. Returns
    the project whose packages this added, to take them out again, or ``None``.

    A package a model wrote (`run_confine.is_built`, or one create is building) runs only
    behind the shield, and this check runs a Task in this process: such a Task is refused,
    never imported (`shielded_package.install_guard` stops any other road to it too)."""
    if ":" not in task_ref or task_ref.endswith(".toml"):
        return None
    from refactory_dsh import registry, run_confine, shielded_package
    from refactory_dsh.paths import trusted_project

    shielded_package.install_guard()
    if project is not None:
        from refactory_dsh import trust

        if not trust.is_trusted(Path(project)):
            raise TaskError(f"the project {project} is not trusted, so its package code does "
                            f"not run here; `refactory trust {project}` trusts it")
    found = project if project is not None else trusted_project()
    added = None
    if found is not None:
        import refactory_packages

        root = registry.workspace_root(Path(found))
        before = list(refactory_packages.__path__)
        if registry.install_workspace(Path(found)) is not None \
                and str(root.resolve()) not in before:
            added = Path(found)
    parts = task_ref.partition(":")[0].split(".")
    if len(parts) < 2 or parts[0] != "refactory_packages":
        return added
    import refactory_packages

    name = parts[1]
    folder = next((Path(entry) / name for entry in refactory_packages.__path__
                   if (Path(entry) / name / "__init__.py").is_file()), None)
    if folder is None:
        if added is not None:
            registry.uninstall_workspace(added)
        where = registry.workspace_root(Path(found) if found is not None else Path.cwd())
        raise TaskError(f"No package `{name}` found in {where}. Run from your project or "
                        "pass --project DIR.")
    if run_confine.is_built(folder) or shielded_package.wanted(folder):
        if added is not None:
            registry.uninstall_workspace(added)
        raise TaskError(f"This Task is part of a package refactory runs walled off, so task "
                        f"check won't load it here. Create's package check ran this mode with "
                        f"its Task; `refactory run {name}/<mode>` runs it safely.")
    return added


def _run_checks(task_ref: str, *, task: Task | None, items_limit: int | None,
                part: str | None, cases_dir: Path | None, project: Path | None,
                t0: float) -> CheckReport:
    if task_ref.endswith(".toml"):
        card_path = Path(task_ref)
        if not card_path.is_absolute():
            base = project if project is not None else Path.cwd()
            card_path = (base / card_path).resolve()
            task_ref = str(card_path)
    if task is None:
        task = load_task(task_ref, project=project)
    state = _build_graph(task_ref)

    all_items: list[tuple[int, dict[str, Any]]] = list(enumerate(_all_items(task)))
    items = all_items

    if part and hasattr(task, "parts_manifest"):
        manifest = task.parts_manifest()
        if manifest is not None:
            if part not in manifest:
                available = ", ".join(sorted(manifest))
                raise TaskError(
                    f"unknown part {part!r}; available parts: {available}"
                )
            part_id_set = set(manifest[part])
            items = [(i, it) for i, it in all_items if str(it.get("id")) in part_id_set]

    if items_limit and items_limit > 0:
        items = items[:items_limit]

    report = CheckReport(task_ref=task_ref)

    with tempfile.TemporaryDirectory(prefix="task-check-") as tmpdir:
        td = Path(tmpdir)

        report.checks.append(
            check_reference_scoring(task, items, state, td, cases_dir=cases_dir)
        )
        report.checks.append(check_determinism(task, items, state, td,
                                                task_ref=task_ref, project=project))

    report.checks.append(check_leaks(task, items))
    report.checks.append(check_ids_and_split(task, all_items))
    report.checks.append(check_label_balance(task, items))

    with tempfile.TemporaryDirectory(prefix="task-check-sc-") as tmpdir2:
        report.checks.append(check_scorer_callable(task, items, state, Path(tmpdir2)))

    report.elapsed_s = round(time.monotonic() - t0, 2)
    return report


def _all_items(task: Task) -> list[dict[str, Any]]:
    """All items from a Task, without part filtering."""
    from refactory_dsh.nn.executor.items import task_items

    return task_items(task)


# ── CLI entry point ─────────────────────────────────────────────────────

def run_checks_said(*args: Any, **kwargs: Any) -> CheckReport:
    """`run_checks` for a person at a terminal: a warning the card loader or a task raises
    is said once, as a plain ``refactory: warning:`` line on stderr, never as Python's
    ``file.py:N: UserWarning: ...`` with the source line under it."""
    import sys
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            return run_checks(*args, **kwargs)
        finally:
            for message in dict.fromkeys(str(item.message) for item in caught):
                print(f"refactory: warning: {message}", file=sys.stderr)


def cli_main(argv: list[str]) -> int:
    """``refactory task check <task-ref> [--json] [--items N] [--part P] [--cases DIR]``."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="refactory task check",
        description="Check whether a task is sound before optimizing on it.",
    )
    parser.add_argument("task_ref", help="Task reference (module:Class, name, or card.toml)")
    parser.add_argument("--json", action="store_true", help="machine-readable JSON output")
    parser.add_argument("--items", type=int, default=None, metavar="N",
                        help="limit checks to N items per part")
    parser.add_argument("--part", default=None, help="select one part")
    parser.add_argument("--cases", default=None, metavar="DIR",
                        help="cases directory for file-based tasks")
    parser.add_argument("--project", default=None, help="project root")

    args = parser.parse_args(argv)

    import sys

    try:
        report = run_checks_said(
            args.task_ref,
            items_limit=args.items,
            part=args.part,
            cases_dir=Path(args.cases) if args.cases else None,
            project=Path(args.project) if args.project else None,
        )
    except TaskError as exc:
        print(f"refactory: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.render())

    return report.exit_code
