"""What every team stage is shown of the problem: the open knobs and a candidate's train
results.

The team writes the mode's open text and code knobs (``text_knobs``), so the problem a
stage reads is those knobs -- each with its kind, the description the mode declares and
its value now, byte-exact (``evidence.exact_block``), since a build copies from it -- and
the evidence it reads is a candidate's results on train: each item's score and its
grader's text (``result_lines``), from ``Run.item_records``, which gives train records
only, never a val or test item. Domain-free: a value per knob, a score and a text per item.

A build session is also given the parent's train items in full (``item_traces``): each
one as the core's analysts read it (`optim.analysts.fit_item`: its input, each step's
output, the expected answer, the prediction, the score and the grader's reason), which is
what V17 lets an optimizer see of a train item -- GEPA's reflection shows its train
minibatch the same way, each example's inputs, outputs and feedback
(``refactory_packages/gepa/reflection.py``), and the core proposer every train item in
full. Train records only, never a val or test one.

The knobs the team writes are the mode's open text and code knobs, or those of them the
``knobs`` option names (``editable``), checked before anything is spent.

On the islands layout (akashgit/refactory#7) each island's tasks are also shown the
island's angle of attack (``framing_lines``), the swarm's island framing; a flat team has
none, and its requests do not mention one.

A build's folder also holds the files the run's Task gives a build, if it gives any
(``task_files``): task material, the same for every item, such as a problem file's FILES
(`refactory_packages.problem_files`); never an item, its answer or a score.

This module has one job: those renderings and those choices, shared by the build session
(``build.py``) and the research, strategize and review calls (``stages.py``), so each
stage reads the problem in the same words.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.optim.analysts import fit_item
from refactory_dsh.optim.base import fmt_score
from refactory_dsh.optim.evidence import clip, exact_block, quoted
from refactory_dsh.task import TaskError, load_task

#: Train items one request shows, and the characters of one item's grader text.
ITEMS_SHOWN = 20
FEEDBACK_CHARS = 400
#: Train items a build session's items file shows in full, and the characters of each.
TRACES_SHOWN = 20
TRACE_CHARS = 4000


def task_files(state: Mapping[str, Any]) -> dict[str, bytes]:
    """The files the run's Task gives a build's folder: what ``build_files()`` returns
    (file name to text or bytes) on the Task of each data node of ``state`` that defines
    it, as bytes; none from a Task that does not (every Task but a problem file's) or
    cannot be loaded here."""
    nodes = ((state.get("graph") or {}).get("nodes") or {}).values()
    refs = sorted({str(node.get("task_ref")) for node in nodes
                   if node.get("kind") == "data" and node.get("task_ref")})
    found: dict[str, bytes] = {}
    for ref in refs:
        try:
            task = load_task(ref)
        except (TaskError, ImportError):
            continue
        give = getattr(task, "build_files", None)
        for name, data in (dict(give()) if callable(give) else {}).items():
            found[str(name)] = data if isinstance(data, bytes) else str(data).encode("utf-8")
    return found


def text_knobs(state: Mapping[str, Any]) -> list[str]:
    """The knobs the team writes: every open ``str`` or ``code`` knob (one the mode does
    not declare frozen), in declared order."""
    knobs = state.get("knobs") or {}
    return [str(name) for name, entry in knobs.items()
            if (spec := (entry or {}).get("spec") or {}).get("kind") in ("str", "code")
            and not spec.get("frozen")]


def editable(state: Mapping[str, Any], option: Any = None) -> list[str]:
    """The knobs the team may edit: the open text and code knobs (``text_knobs``), or
    those of them the ``knobs`` option names (comma-separated, as a strategy option
    arrives from the command line, or a list of names), in declared order. A
    ``ValueError`` saying what is wrong when it names none, a name twice, a knob the mode
    does not declare, or one that is not an open ``str`` or ``code`` knob."""
    open_knobs = text_knobs(state)
    if option is None:
        return open_knobs
    if isinstance(option, str):
        names = [name.strip() for name in option.split(",")]
    elif isinstance(option, (list, tuple)) and all(isinstance(n, str) for n in option):
        names = [name.strip() for name in option]
    else:
        raise ValueError(f"the knobs option names knobs, comma-separated, not {option!r}")
    if not names or not all(names):
        raise ValueError(f"the knobs option {option!r} names an empty knob; it names the knobs "
                         f"the team may edit, comma-separated, of {', '.join(open_knobs)}")
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise ValueError(f"the knobs option names {', '.join(twice)} more than once")
    declared = state.get("knobs") or {}
    unknown = [name for name in names if name not in declared]
    if unknown:
        raise ValueError(f"the knobs option names {', '.join(unknown)}, which the mode does not "
                         f"declare; the team may edit {', '.join(open_knobs) or 'none'}")
    closed = [name for name in names if name not in open_knobs]
    if closed:
        said = []
        for name in closed:
            spec = (declared[name] or {}).get("spec") or {}
            said.append(f"{name} ({'frozen' if spec.get('frozen') else spec.get('kind')})")
        raise ValueError(f"the knobs option names {', '.join(said)}; the team edits open text "
                         f"or code knobs only: {', '.join(open_knobs) or 'none'}")
    return [knob for knob in open_knobs if knob in names]


def setting(state: Mapping[str, Any], knob: str) -> list[str]:
    """``knob`` of the candidate whose state this is: its kind and description, then its
    value byte-exact."""
    entry = (state.get("knobs") or {})[knob]
    spec = entry.get("spec") or {}
    kind = "Python code" if spec.get("kind") == "code" else "text"
    about = f" ({spec['description']})" if spec.get("description") else ""
    return [f"The pipeline's setting `{knob}`{about} is {kind}. Its value now:", "",
            *exact_block(entry.get("value"))]


def settings(state: Mapping[str, Any], knobs: Sequence[str]) -> list[str]:
    """Every one of ``knobs`` as ``setting`` shows it, a blank line between them."""
    lines: list[str] = []
    for knob in knobs:
        lines += ([""] if lines else []) + setting(state, knob)
    return lines


def results_summary(records: Sequence[Mapping[str, Any]]) -> str:
    """How many train items ``records`` hold and their mean score, in a phrase."""
    scores = [r["score"] for r in records
              if isinstance(r.get("score"), (int, float)) and not isinstance(r.get("score"), bool)]
    mean = fmt_score(sum(scores) / len(scores)) if scores else "n/a"
    return f"{len(records)} items, mean score {mean}"


def result_lines(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line per train item -- its id, its score and its grader's text, cut to
    ``FEEDBACK_CHARS`` -- for the first ``ITEMS_SHOWN``, then how many more there were."""
    lines = []
    for record in records[:ITEMS_SHOWN]:
        feedback = clip(record.get("fail_reason") or record.get("error_text") or "",
                        FEEDBACK_CHARS)
        lines.append(f"- {record.get('id', '?')}: score {fmt_score(record.get('score'))}"
                     + (f": {quoted(feedback)}" if feedback else ""))
    if len(records) > ITEMS_SHOWN:
        lines.append(f"- and {len(records) - ITEMS_SHOWN} more items")
    return lines


def item_traces(records: Sequence[Mapping[str, Any]]) -> str:
    """The first ``TRACES_SHOWN`` train items in full, each as the core's analysts read
    one (``fit_item``), fitted to ``TRACE_CHARS``; then how many more there were."""
    if not records:
        return "(no training results yet)"
    blocks = [fit_item(dict(record), TRACE_CHARS, room_name="this file")
              for record in records[:TRACES_SHOWN]]
    if len(records) > TRACES_SHOWN:
        blocks.append(f"(and {len(records) - TRACES_SHOWN} more items)")
    return "\n\n".join(blocks)


def framing_lines(framing: str) -> list[str]:
    """An island's angle of attack as each of its requests shows it, under the task line,
    with a blank line after it; nothing when there is none (a flat team)."""
    if not framing:
        return []
    return [f"Your island's angle of attack (the team works in islands, each on its own "
            f"angle; stay within yours): {framing}", ""]
