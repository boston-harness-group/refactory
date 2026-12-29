"""Computed summary for the proposer's request: aggregate tables from the run's own
records, inserted after the score/policy header.

Six tables, each stating its source:

1. **Noise**: rescore spreads -- every candidate scored more than once on the same items.
2. **Item stability**: per-item pass rates across all scorings in this run.
3. **Where points are lost**: for the candidate being edited, what its Task's grader
   reported per train item under the names the Task declares: each component's shortfall,
   each constraint broken, each limit's mean against its bound.
4. **By group**: pass rates per metadata group, when the task declares one.
5. **By step**: for the candidate being edited, where items first went wrong and where
   steps gave no answer.
6. **History by kind of change**: every evaluated candidate's edits classified, with the
   score change against its parent and the gate outcome.

Domain-free: nothing here is specific to any benchmark or task.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from .base import fmt_score


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        return "(none)"
    head = "| " + " | ".join(str(h) for h in headers) + " |"
    rule = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join([head, rule, *body])


def _cell(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text.replace("|", "\\|").replace("\n", " ")


# ── 1. noise ──────────────────────────────────────────────────────────────────


def _noise_lines(noise: Mapping[str, Any] | None) -> list[str]:
    """Rescore spreads and per-item variability, from repeated scorings."""
    if noise is None:
        return ["No repeat scoring of one graph yet; differences of a few items may be "
                "noise."]
    spreads = noise.get("spreads") or []
    if not spreads:
        return ["No repeat scoring of one graph yet; differences of a few items may be "
                "noise."]
    lines = ["Source: repeated train scorings of the same candidate graph in this run.",
             _table(["candidate", "scorings", "spread (items)"],
                    [[s["candidate"], s["epochs"], fmt_score(s["spread"])]
                     for s in spreads])]
    return lines


# ── 2. item stability ────────────────────────────────────────────────────────


def _item_stability_lines(stability: Mapping[str, Any] | None) -> list[str]:
    if stability is None:
        return []
    always = stability.get("always_pass", 0)
    never = stability.get("never_pass", 0)
    sometimes = stability.get("sometimes_pass") or []
    total = always + never + len(sometimes)
    lines = [f"Source: pass/fail of each train item across every candidate scored in "
             f"this run ({stability.get('scorings', '?')} scoring(s), {total} item(s)).",
             f"Always pass: {always}. Never pass: {never}. "
             f"Sometimes pass: {len(sometimes)}."]
    if stability.get("by_score"):
        from .request.items import VARIES_BY_SCORE

        lines.append(VARIES_BY_SCORE)
    if sometimes:
        lines.append("Items that sometimes pass are where the outcome is uncertain "
                     "(the same item passes under some candidates and fails under others):")
        lines.append(_table(
            ["item", "pass rate", "scorings"],
            [[s["item"], f"{s['pass_rate']:.0%}", s["scorings"]] for s in sometimes[:30]]))
    return lines


# ── 3. by group ───────────────────────────────────────────────────────────────


def _by_group_lines(by_group: Mapping[str, Any] | list | None) -> list[str]:
    if by_group is None:
        return []
    tables = by_group if isinstance(by_group, list) else [by_group]
    lines: list[str] = []
    for table in tables:
        if not isinstance(table, Mapping) or not table.get("groups"):
            continue
        field = table["field"]
        groups = table["groups"]
        lines.append(f"Source: pass rate per `{field}` group for the candidate being edited "
                     "and the best candidate.")
        lines.append(_table(["group", "items", "edited", "best"],
                            [[g["group"], g.get("items", ""), fmt_score(g.get("edited")),
                              fmt_score(g.get("best"))] for g in groups]))
    return lines


# ── where points are lost ─────────────────────────────────────────────────────


def _points_lost_lines(lost: Mapping[str, Any] | None) -> list[str]:
    if not lost:
        return []
    lines = [f"Source: what the grader reported for the {lost['items']} graded train item(s) "
             f"of the candidate being edited ({lost['failing']} failing)."]
    if lost.get("components"):
        lines.append(_table(
            ["component", "failing items short of 1", "short alone", "short with others",
             "mean over all items"],
            [[f"`{c['component']}`", c["short"], c.get("alone", ""), c.get("with_others", ""),
              fmt_score(c["mean"])]
             for c in lost["components"]]))
    if lost.get("constraints"):
        lines.append(_table(["constraint", "items that broke it"],
                            [[f"`{c['constraint']}`", c["items"]] for c in lost["constraints"]]))
    if lost.get("limits"):
        lines.append(_table(
            ["limit", "bound", "this candidate's mean per item", "within"],
            [[f"`{l['limit']}`", fmt_score(l["bound"]), fmt_score(l["value"]),
              "n/a" if l.get("within") is None else "yes" if l["within"] else "no"]
             for l in lost["limits"]]))
    return lines if len(lines) > 1 else []


# ── by step ───────────────────────────────────────────────────────────────────


def _by_step_lines(by_step: Mapping[str, Any] | None) -> list[str]:
    if by_step is None or not by_step.get("steps"):
        return []
    steps = by_step["steps"]
    lines = ["Source: for the candidate being edited, analyst attribution and no-answer "
             "causes per step."]
    headers = ["step", "first wrong", "no answer"]
    time_headers: list[str] = []
    if any(s.get("median_s") is not None for s in steps):
        time_headers = ["median s", "p90 s"]
    lines.append(_table(
        [*headers, *time_headers],
        [[s["step"], s.get("first_wrong", ""), s.get("no_answer", ""),
          *(([fmt_score(s.get("median_s")), fmt_score(s.get("p90_s"))]
             if time_headers else []))]
         for s in steps]))
    return lines


# ── 5. history by kind of change ──────────────────────────────────────────────


def _change_history_lines(history: Sequence[Mapping[str, Any]] | None) -> list[str]:
    if not history:
        return []
    lines = ["Source: every evaluated candidate's own edits classified by kind, with the "
             "train score change against its parent and the gate outcome.",
             _table(["kind", "count", "mean change", "best", "worst"],
                    [[h["kind"], h["count"], _signed(h.get("mean_change")),
                      _signed(h.get("best")), _signed(h.get("worst"))]
                     for h in history])]
    return lines


def _signed(value: Any) -> str:
    if value is None or not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:+.4g}"


# ── the section ───────────────────────────────────────────────────────────────


def section_lines(summary: Mapping[str, Any] | None) -> list[str]:
    """The whole computed summary section for the proposal request; nothing without data."""
    if not summary:
        return []
    lines = ["## Computed summary"]
    subsections = [
        ("### Noise (rescore spread)", _noise_lines(summary.get("noise"))),
        ("### Stability across items", _item_stability_lines(summary.get("item_stability"))),
        ("### Where points are lost", _points_lost_lines(summary.get("points_lost"))),
        ("### By group", _by_group_lines(summary.get("by_group"))),
        ("### By step", _by_step_lines(summary.get("by_step"))),
        ("### History by kind of change",
         _change_history_lines(summary.get("change_history"))),
    ]
    for heading, body in subsections:
        if body:
            lines += ["", heading, *body]
    return lines


# ── build from loop state ─────────────────────────────────────────────────────


def build_noise(records_by_epoch: Mapping[str, Mapping[int, Sequence[Mapping]]],
                train_item_records: Mapping[str, Sequence[Mapping]],
                ) -> dict[str, Any] | None:
    """Noise data from repeated scorings of the same candidate."""
    spreads = []
    for cid, epochs in records_by_epoch.items():
        if len(epochs) < 2:
            continue
        scores = []
        for records in epochs.values():
            values = [float(r["score"]) for r in records
                      if isinstance(r.get("score"), (int, float))]
            if values:
                scores.append(sum(values) / len(values))
        if len(scores) >= 2:
            spreads.append({"candidate": cid, "epochs": len(scores),
                            "spread": round(max(scores) - min(scores), 4)})
    return {"spreads": spreads} if spreads else None


def build_item_stability(train_item_records: Mapping[str, Sequence[Mapping]],
                         ) -> dict[str, Any] | None:
    """Item stability across all candidates scored in this run."""
    from .request.items import best_and_rest, graded

    item_results: dict[str, list[Mapping]] = {}
    n_scorings = 0
    for records in train_item_records.values():
        n_scorings += 1
        for r in records:
            item_id = str(r.get("id", ""))
            if not item_id:
                continue
            item_results.setdefault(item_id, []).append(r)
    if not item_results:
        return None
    always_pass = 0
    never_pass = 0
    sometimes: list[dict[str, Any]] = []
    for item_id, results in sorted(item_results.items()):
        top, rest = best_and_rest(results)  # by the score where the item scores a share
        total = len(results)
        rate = len(top) / total if total else 0
        if not rest and all(r.get("passed") for r in results):
            always_pass += 1
        elif not (top and rest):
            never_pass += 1
        else:
            sometimes.append({"item": item_id, "pass_rate": round(rate, 3),
                              "scorings": total})
    sometimes.sort(key=lambda s: abs(s["pass_rate"] - 0.5))
    return {"always_pass": always_pass, "never_pass": never_pass,
            "sometimes_pass": sometimes, "scorings": n_scorings,
            **({"by_score": True} if graded(*(r for rs in item_results.values() for r in rs))
               else {})}


def build_points_lost(item_records: Sequence[Mapping[str, Any]],
                      declared: Mapping[str, Any] | None,
                      means: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Where the edited candidate's train items lose points, counted from what its Task's
    grader reported for each (`items.make_item_record`), under the names the Task
    declares (``declared``: `objective.Declaration.to_dict`). Facts only:

    - per declared component, how many failing items fell short of 1.0 on it, and its
      mean over every graded item;
    - per declared constraint, how many items broke it;
    - per limit of the objective, the candidate's mean per item (``means``: the
      evaluation's ``metric_means``) against its bound.

    Items with no verdict report nothing and are not counted. ``None`` without a
    declaration or a graded item."""
    if not declared:
        return None
    graded = [r for r in item_records if isinstance(r.get("metrics"), Mapping)]
    if not graded:
        return None
    failing = [r for r in graded if not r.get("passed")]
    metrics = declared.get("metrics") or {}
    names = sorted({name for metric in metrics.values()
                    for name in (metric.get("components") or {})})
    # For overlap: which components each failing item is short on.
    item_short: dict[str, set[str]] = {}
    for r in failing:
        item_id = str(r.get("id", ""))
        shorts: set[str] = set()
        for name in names:
            if float((r.get("components") or {}).get(name, 1.0)) < 1.0:
                shorts.add(name)
        if shorts:
            item_short[item_id] = shorts
    components = []
    for name in names:
        values = [float(r["components"][name]) for r in graded
                  if name in (r.get("components") or {})]
        short_count = sum(1 for r in failing
                         if float((r.get("components") or {}).get(name, 1.0)) < 1.0)
        alone = sum(1 for shorts in item_short.values() if shorts == {name})
        with_others = sum(1 for shorts in item_short.values()
                         if name in shorts and len(shorts) > 1)
        components.append({
            "component": name,
            "short": short_count,
            "alone": alone,
            "with_others": with_others,
            "mean": sum(values) / len(values) if values else None})
    constraints = [{"constraint": name,
                    "items": sum(1 for r in graded
                                 if name in (r.get("constraints_broken") or ()))}
                   for name in declared.get("constraints") or {}]
    limits = []
    for name, bound in ((declared.get("objective") or {}).get("limits") or {}).items():
        value = (means or {}).get(name)
        minimize = name not in metrics or metrics[name].get("direction") == "minimize"
        limits.append({"limit": name, "bound": bound, "value": value,
                       "within": None if value is None else
                       (value <= bound if minimize else value >= bound)})
    return {"items": len(graded), "failing": len(failing), "components": components,
            "constraints": constraints, "limits": limits}


def build_by_group(item_records: Sequence[Mapping[str, Any]],
                   best_records: Sequence[Mapping[str, Any]] | None,
                   ) -> list[dict[str, Any]] | None:
    """Pass rate per metadata group for the edited and best candidate.

    Iterates all categorical item_meta fields with ≥2 distinct values, producing one
    group table per field.  Returns a list of table dicts, or None for none."""
    fields = _find_group_fields(item_records)
    if not fields:
        return None
    tables: list[dict[str, Any]] = []
    for field in fields:
        edited_groups = _group_rates(item_records, field)
        best_groups = _group_rates(best_records or [], field) if best_records else {}
        groups = []
        for name in sorted(edited_groups):
            eg = edited_groups[name]
            bg = best_groups.get(name, {})
            groups.append({"group": name, "items": eg["total"],
                           "edited": eg["rate"], "best": bg.get("rate")})
        if groups:
            tables.append({"field": field, "groups": groups})
    if not tables:
        return None
    return tables


def _find_group_fields(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Find all categorical metadata fields with ≥2 distinct values."""
    counts: dict[str, int] = {}
    for r in records:
        meta = r.get("item_meta") if isinstance(r.get("item_meta"), Mapping) else {}
        for key, value in meta.items():
            if isinstance(value, str) and value:
                counts[key] = counts.get(key, 0) + 1
    result: list[str] = []
    for field_name in sorted(counts):
        if counts[field_name] < 2:
            continue
        n_distinct = len({(r.get("item_meta") or {}).get(field_name) for r in records
                          if isinstance(r.get("item_meta"), Mapping)
                          and (r.get("item_meta") or {}).get(field_name)})
        if n_distinct < 2 or n_distinct > len(records):
            continue
        result.append(field_name)
    return result


def _find_group_field(records: Sequence[Mapping[str, Any]]) -> str | None:
    """Find a categorical metadata field (legacy single-field)."""
    fields = _find_group_fields(records)
    return fields[0] if fields else None


def _group_rates(records: Sequence[Mapping[str, Any]], field: str
                 ) -> dict[str, dict[str, Any]]:
    groups: dict[str, dict[str, Any]] = {}
    for r in records:
        meta = r.get("item_meta") if isinstance(r.get("item_meta"), Mapping) else {}
        value = meta.get(field)
        if not isinstance(value, str) or not value:
            value = "(none)"
        g = groups.setdefault(value, {"passed": 0, "total": 0})
        g["total"] += 1
        if r.get("passed"):
            g["passed"] += 1
    return {name: {**g, "rate": round(g["passed"] / g["total"], 3) if g["total"] else 0}
            for name, g in groups.items()}


def build_by_step(item_records: Sequence[Mapping[str, Any]],
                  findings: Sequence[Mapping[str, Any]] | None,
                  ) -> dict[str, Any] | None:
    """Per-step attribution from analyst findings and no-answer causes."""
    step_data: dict[str, dict[str, int]] = {}
    for r in item_records:
        for step, info in sorted((r.get("missing_steps") or {}).items()):
            if isinstance(info, dict):
                s = step_data.setdefault(step, {"first_wrong": 0, "no_answer": 0})
                s["no_answer"] += 1
    if findings:
        for f in findings:
            steps = f.get("steps") if isinstance(f.get("steps"), Mapping) else {}
            first = steps.get("first_wrong")
            if isinstance(first, str) and first:
                items = f.get("items") or []
                s = step_data.setdefault(first, {"first_wrong": 0, "no_answer": 0})
                s["first_wrong"] += len(items)
    if not step_data:
        return None
    return {"steps": [{"step": name, **counts}
                      for name, counts in sorted(step_data.items(),
                                                  key=lambda x: -(x[1]["first_wrong"]
                                                                   + x[1]["no_answer"]))]}


def build_change_history(history: Sequence[Mapping[str, Any]],
                         ) -> list[dict[str, Any]] | None:
    """Every evaluated candidate's edits classified by kind, with score change."""
    from .feedback import change_kind

    kinds: dict[str, list[float]] = {}
    for entry in history:
        edits = entry.get("edits") or entry.get("own") or []
        kind = change_kind(edits)
        score = entry.get("score")
        parent_score = entry.get("parent_score")
        if isinstance(score, (int, float)) and isinstance(parent_score, (int, float)):
            delta = score - parent_score
            kinds.setdefault(kind, []).append(delta)
        else:
            kinds.setdefault(kind, [])
    if not kinds:
        return None
    result = []
    for kind, deltas in sorted(kinds.items(), key=lambda x: -len(x[1])):
        entry: dict[str, Any] = {"kind": kind, "count": len(deltas)}
        if deltas:
            entry["mean_change"] = round(sum(deltas) / len(deltas), 4)
            entry["best"] = round(max(deltas), 4)
            entry["worst"] = round(min(deltas), 4)
        result.append(entry)
    return result or None
