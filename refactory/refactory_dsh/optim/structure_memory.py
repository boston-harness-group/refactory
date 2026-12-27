"""What a run remembers of the structural changes it tried: one entry per refused
structural proposal and per structural candidate, with what the candidate added or
removed, how far it got (trial, kept, scored) and its effect per item against its
parent. Facts from the run's own records only.

`structural_entries` is the one function both readers use: the running loop, from its
own state (`loop.context._structural_memory`), and ``memory_from``, from an earlier
run's journal (`history.structural_history_from_paths`).
"""

from __future__ import annotations

import statistics
from typing import Any, Callable, Collection, Mapping, Sequence

from refactory_dsh.optim.feedback import _node_kind, added_steps
from refactory_dsh.optim.request.items import harness_timeout
from refactory_dsh.optim.types import Candidate, Proposal, Rejection, _structural_edit

#: What a candidate's place in its run's population means, as its entry says it: a
#: structure step keeps the candidates it made; any other strategy holds every
#: installed candidate, and its val gate applies some of them.
KEPT_BY_STRUCTURE_STEP = "kept by the structure step"
IN_POPULATION = "in the population"
APPLIED_BY_GATE = "applied by the val gate"

#: The per-item comparisons of an effect that are not by pass flag (`per_item_effect`).
_BY = ("by_score", "by_mean")

#: The edit ops that remove a step, with the field naming it.
_REMOVALS = {"remove": "step", "remove_node": "id"}


def scored_items(train_records: Sequence[Mapping[str, Any]] | None,
                 val_results: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Each item a candidate was scored on: ``{"passed", "score", "part"}`` by item id.

    From its train records (the Task's own ``passed``; an item the harness timed out
    is not a score of the candidate's) and every full scoring of it on val
    (`full_scorings`; ``part_result``: ``item_scores``, and ``item_passed``, the Task's
    own flag). A val result journaled before ``item_passed`` was has no flag: ``passed``
    is ``None``, never guessed from the score. Scored once, an item with repeats passes
    when every repeat did, and its score is their mean. Scored more than once, a val
    item also says so: ``scorings`` (how many it was in), its ``score`` the mean over
    them all, ``pass_rate`` the share of them it passed (``None`` when one has no
    flag), and ``passed`` only where they agree (else ``None``)."""
    items: dict[str, dict[str, Any]] = {}
    for record in train_records or ():
        if isinstance(record.get("passed"), bool) and not harness_timeout(record):
            items[str(record.get("id"))] = {"passed": record["passed"],
                                            "score": record.get("score"), "part": "train"}
    done = full_scorings(val_results)
    seen: dict[str, list[dict[str, Any]]] = {}
    for result in done:
        flags: dict[str, list[bool]] = {}
        for item, passed, _repeat in result.get("item_passed") or ():
            flags.setdefault(str(item), []).append(bool(passed))
        scores: dict[str, list[float]] = {}
        for item, score, _repeat in result.get("item_scores") or ():
            scores.setdefault(str(item), []).append(float(score))
        for item, values in scores.items():
            seen.setdefault(item, []).append(
                {"passed": all(flags[item]) if item in flags else None,
                 "score": statistics.mean(values), "part": "val"})
    for item, each in seen.items():
        if item in items:
            continue
        if len(done) == 1:
            items[item] = each[0]
            continue
        flags_ = [one["passed"] for one in each]
        flagged = None not in flags_
        items[item] = {"passed": flags_[0] if flagged and len(set(flags_)) == 1 else None,
                       "score": statistics.mean(one["score"] for one in each), "part": "val",
                       "scorings": len(each),
                       "pass_rate": statistics.mean(map(float, flags_)) if flagged else None}
    return items


def per_item_effect(parent_items: Mapping[str, Mapping[str, Any]],
                    child_items: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A candidate against its parent, on the items both were scored on (never an item
    only one of them saw: two train minibatches differ): ``compared`` (how many, and
    ``parts``: how many from each part), and the ids ``fixed``, ``broken`` and
    ``unchanged`` by the Task's pass flag. Items with no pass flag on either side are
    compared by score instead, under ``by_score`` (``up``, ``down``, ``same``). An item
    either of them was scored on more than once (``scorings``) is compared by the mean
    over its scorings instead, under ``by_mean`` (``up``, ``down``, ``same``): the share
    of them it passed, or its mean score when a pass flag is missing. The val
    items among them are listed under ``val_items``, for `key_val_items`. With no item
    scored on both there is nothing to compare: ``parent`` then says what the parent's
    own records hold (``items``: how many it was scored on, ``mean``: their mean score),
    when they hold any."""
    shared = sorted(set(parent_items) & set(child_items))
    effect: dict[str, Any] = {"compared": len(shared), "parts": {},
                              "fixed": [], "broken": [], "unchanged": [],
                              "val_items": [item for item in shared
                                            if child_items[item].get("part") == "val"]}
    own = [float(entry["score"]) for entry in parent_items.values()
           if entry.get("score") is not None]
    if not shared and own:
        effect["parent"] = {"items": len(own), "mean": statistics.mean(own)}
    by_score: dict[str, list[str]] = {"up": [], "down": [], "same": []}
    by_mean: dict[str, list[str]] = {"up": [], "down": [], "same": []}
    for item in shared:
        parent, child = parent_items[item], child_items[item]
        part = str(child.get("part") or "")
        effect["parts"][part] = effect["parts"].get(part, 0) + 1
        if parent.get("scorings") or child.get("scorings"):
            rates = [side["pass_rate"] if side.get("scorings") else
                     None if side.get("passed") is None else float(side["passed"])
                     for side in (parent, child)]
            before, after = rates if None not in rates else (
                float(parent["score"]), float(child["score"]))
            by_mean["up" if after > before else "down" if after < before else "same"].append(item)
        elif parent.get("passed") is None or child.get("passed") is None:
            before, after = float(parent["score"]), float(child["score"])
            by_score["up" if after > before else "down" if after < before else "same"].append(item)
        elif child["passed"] and not parent["passed"]:
            effect["fixed"].append(item)
        elif parent["passed"] and not child["passed"]:
            effect["broken"].append(item)
        else:
            effect["unchanged"].append(item)
    if any(by_score.values()):
        effect["by_score"] = by_score
    if any(by_mean.values()):
        effect["by_mean"] = by_mean
    return effect


def key_val_items(entries: Sequence[Mapping[str, Any]], key: Callable[[str], str],
                  train: Collection[str] | None = None) -> list[dict[str, Any]]:
    """``entries`` as a proposer may see them: every val item of a per-item effect under
    ``key`` (the run's `loop.config.opaque_item_key`, as everywhere val items are shown)
    in place of its id, so no val item can be named or targeted; train ids stay.

    An entry of an earlier run (``run``, ``memory_from``) was scored under that run's
    split: with ``train`` (the reading run's train part), every item of it that is not
    a train item here (a val or test item here, whatever it was there) is keyed too."""
    keyed = []
    for entry in entries:
        effect = entry.get("per_item_effect")
        if effect is not None:
            val = set(effect["val_items"])
            if train is not None and entry.get("run"):
                val |= {item for name in ("fixed", "broken", "unchanged")
                        for item in effect[name] if item not in train}
                val |= {item for name in _BY for items in (effect.get(name) or {}).values()
                        for item in items if item not in train}

            def shown(items: Sequence[str]) -> list[str]:
                return [key(item) if item in val else item for item in items]

            effect = {name: value for name, value in effect.items() if name != "val_items"}
            effect.update({name: shown(effect[name]) for name in ("fixed", "broken", "unchanged")})
            for by in _BY:
                if by in effect:
                    effect[by] = {name: shown(items) for name, items in effect[by].items()}
        keyed.append({**entry, "per_item_effect": effect} if effect is not None else dict(entry))
    return keyed


def _nodes(state: Any) -> Mapping[str, Any] | None:
    """A candidate state's graph nodes, or ``None`` when it holds no readable graph (a
    state that could not be built): its steps are then not known, never a crash."""
    graph = state.get("graph") if isinstance(state, Mapping) else None
    nodes = graph.get("nodes") if isinstance(graph, Mapping) else None
    return nodes if isinstance(nodes, Mapping) else None


def _steps(edit: Any) -> list[dict[str, Any]]:
    """A proposal's edits, one or a compound proposal's list (`Proposal.steps`)."""
    return [step for step in Proposal(edit=edit).steps if isinstance(step, dict)]


def full_scorings(results: Sequence[Mapping[str, Any]] | None) -> list[Mapping[str, Any]]:
    """The full scorings among a candidate's val results: each one that finished with a
    score. One a budget stopped part-way (``budget_stopped``), or that failed (an
    ``error``, or ``exit_ok`` false), is not counted."""
    return [r for r in results or ()
            if not r.get("budget_stopped") and r.get("score") is not None
            and not r.get("error") and r.get("exit_ok") is not False]


def _val(results: Sequence[Mapping[str, Any]] | None) -> tuple[float | None, int]:
    """The mean score over a candidate's full val scorings (`full_scorings`), and how
    many there are: ``(None, 0)`` when it was not scored."""
    done = full_scorings(results)
    return (statistics.mean(float(r["score"]) for r in done) if done else None), len(done)


def structural_entries(candidates: Sequence[Candidate], rejections: Sequence[Rejection],
                       train_records: Mapping[str, Sequence[Mapping[str, Any]]],
                       part_results: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
                       trials: Mapping[str, Mapping[str, Any]], *, kept: str,
                       applied: Collection[str] = (),
                       every: bool = False) -> list[dict[str, Any]]:
    """One entry per refused structural proposal, then per structural candidate, of one
    run: ``candidates`` (its population), ``rejections``, each candidate's
    ``train_records`` and ``part_results`` (by candidate id, as the loop holds and
    journals them) and ``trials`` (its ``smoke`` records by candidate id). ``kept``
    says what being in this run's population means (`KEPT_BY_STRUCTURE_STEP` or
    `IN_POPULATION`), and ``applied`` names the candidates its val gate applied.

    A refused entry has ``edits``, ``refused`` and the whole ``refusal_text``, the
    steps its edits would remove (``removed``, kinds from the run's graphs) and
    ``repaired`` (the candidate a repair call made of it, or empty). A candidate's has
    ``candidate``, ``edits`` (its own), ``added`` and ``removed`` (``(id, kind)``
    against its parent's graph, `feedback.added_steps`; ``None`` when its parent is not
    in the run or either graph is not a readable graph), ``trial`` (the smoke outcome
    and its item count, or ``None``), ``kept`` (``kept``, or `APPLIED_BY_GATE`), ``val`` and
    ``parent_val`` (the mean over every full scoring on val, `full_scorings`; ``None``
    when not scored), ``val_scorings`` and ``parent_val_scorings`` (how many those were)
    and ``per_item_effect`` (`per_item_effect`), which is ``None`` when the candidate has
    no scored item.

    ``every`` lists the changes that are not structural too (a knob edit), the same
    way: what `optim.session_memory` matches a session's submission against."""
    by_id = {c.id: c for c in candidates}
    kinds: dict[str, str] = {}
    for candidate in candidates:
        for node_id, node in (_nodes(candidate.state) or {}).items():
            kinds.setdefault(str(node_id), _node_kind(node))

    def val_results(cid: str) -> Sequence[Mapping[str, Any]]:
        return (part_results.get(cid) or {}).get("val") or ()

    entries: list[dict[str, Any]] = []
    for rejection in rejections:
        steps = _steps(rejection.edit)
        if not every and not any(_structural_edit(step) for step in steps):
            continue
        removed = [str(step.get(_REMOVALS[step["op"]])) for step in steps
                   if step.get("op") in _REMOVALS]
        entries.append({"edits": steps, "refused": True,
                        "refusal_text": "; ".join(rejection.reasons),
                        "removed": [(step, kinds.get(step, "")) for step in removed],
                        "repaired": rejection.repaired})
    for candidate in candidates:
        if not candidate.parent if every else not candidate.is_structural():
            continue  # with ``every``: all but a seed, which is no change
        parent = by_id.get(candidate.parent or "")
        parent_state = parent.state if parent is not None else None
        readable = (parent is not None and _nodes(parent_state) is not None
                    and _nodes(candidate.state) is not None)
        trial = trials.get(candidate.id)
        own = scored_items(train_records.get(candidate.id), val_results(candidate.id))
        effect = None
        if own and parent is not None:
            effect = per_item_effect(
                scored_items(train_records.get(parent.id), val_results(parent.id)), own)
        val, scorings = _val(val_results(candidate.id))
        parent_val, parent_scorings = (_val(val_results(parent.id)) if parent is not None
                                       else (None, 0))
        entries.append({
            "candidate": candidate.id, "edits": candidate.own_edits(), "refused": False,
            # ``None``: not known (no parent in the run, or a graph that cannot be read).
            "added": added_steps(parent_state, candidate.state) if readable else None,
            "removed": added_steps(candidate.state, parent_state) if readable else None,
            "trial": ({"outcome": str(trial.get("outcome")),
                       "items": len(trial.get("items") or ())} if trial else None),
            "kept": APPLIED_BY_GATE if candidate.id in applied else kept,
            "val": val, "val_scorings": scorings,
            "parent_val": parent_val, "parent_val_scorings": parent_scorings,
            "per_item_effect": effect,
        })
    return entries
