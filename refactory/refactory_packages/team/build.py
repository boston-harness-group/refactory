"""The build stage's session: what a builder is told.

A build is an agent session (akashgit/refactory#6): the builder works in a folder of its
own (``workdir.py``) that holds one file per knob the team may edit, with the parent's
value, and rewrites the files of the knobs it changes. Its one tool is a shell sealed to
that folder (the engine's build session, confined by ``mode_state.KnobWorkspace.session``):
it reads and writes the folder only, with no network, so what it knows of the run is what
this request and the folder say.

Ported from refactory-swarm ``src/swarm/tasks.py`` (``build_prompt``), adapted: the
artifact is the knob files, the swarm's ``evaluate`` and ``submit`` tools are gone (the
team grades what the session leaves, after it stops), and the swarm's mode texts stay:

- **fresh** (the swarm's ``new``): the files hold the seed's values; start a new line of
  attack from the strategy it follows, not a tweak of the seed.
- **refine**: the files hold the parent's values; improve it, keeping what works. The
  board's build view shows the parent's latest review.
- **crossover**: the files hold parent A's values, and ``workdir.OTHER`` parent B's, file
  for file; combine their strengths into one candidate that beats both.

Where the run's Task gives a build files of its own (``problem.task_files``), the folder
holds them, read only, under ``workdir.TASK_FILES``, and the request names them.

What it is shown is train evidence only: each parent's train score (``Candidate.score``)
and its results per train item (``problem.result_lines``), the first parent's train items
in full in ``workdir.ITEMS_FILE`` (``problem.item_traces``), and the board's build view,
which the caller gives train scores only, and, on the islands layout, the island's angle
of attack (``problem.framing_lines``). Never a val or test score or item, nor a path into
the run (V17). The reply is the build's rationale: one or two sentences, which the board
keeps.

This module has one job: the request for a mode state's build. The engine picks the
mode and parents (``bandit.py``) and runs the session; ``mode_state.KnobWorkspace`` makes
this request and the folder and reads the files back. A build's ``Parent`` is
``seams.Parent``; a workspace whose candidates live elsewhere (a git clone,
akashgit/refactory#14) writes its own request.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from refactory_dsh.optim.base import fmt_score

from refactory_packages.team.problem import framing_lines, result_lines, results_summary
from refactory_packages.team.seams import Parent
from refactory_packages.team.workdir import ITEMS_FILE, OTHER, TASK_FILE, TASK_FILES

#: The session's system prompt: the stages' framing, the builder's folder and its tool.
SYSTEM = ("You are one agent in a team of agents improving a pipeline. The team shares a "
          "board of notes, strategies, candidates and reviews. You are this build's builder: "
          "the pipeline's settings are files in your working folder, and you rewrite the "
          "ones you change, then stop; the team grades what you leave there. Your one tool "
          "is a shell in that folder, which reads and writes that folder only and has no "
          "network.")

#: What each mode asks, after the files are listed (the swarm's words).
ASKS = {
    "fresh": "Start a new line of attack from the strategy below; do not just tweak the seed.",
    "refine": "Improve this candidate. Keep what works; change what limits it.",
    "crossover": "Combine the strengths of A and B into one candidate that beats both.",
}


def request(mode: str, state: Mapping[str, Any], files: Mapping[str, str],
            parents: Sequence[Parent], board: str, *, best: Any = None,
            strategy: str | None = None, framing: str = "",
            task_files: Sequence[str] = ()) -> str:
    """The build request: ``mode`` (``ASKS``), the knob ``files`` (knob to file name) of
    the first parent, whose state is ``state``, the ``parents`` (two for a crossover),
    ``board`` (the board's build view, train scores only), ``best`` (the board's best
    train score), for a fresh build the ``strategy`` it follows, the island's
    ``framing``, if any (``problem.framing_lines``), and the names of the Task's files in
    the folder (``task_files``), if any."""
    if mode not in ASKS:
        raise ValueError(f"a build's mode is one of {', '.join(ASKS)}, not {mode!r}")
    first = parents[0]
    entries = state.get("knobs") or {}
    lines = [f"TASK: BUILD ({mode})", "", *framing_lines(framing),
             f"Your folder holds this task ({TASK_FILE}) and one file per setting of the "
             "pipeline you may rewrite. Each file is the setting's whole value, byte for "
             "byte:"]
    for knob, name in files.items():
        spec = (entries.get(knob) or {}).get("spec") or {}
        kind = "Python code" if spec.get("kind") == "code" else "text"
        about = f" ({spec['description']})" if spec.get("description") else ""
        lines.append(f"- `{name}`: the setting `{knob}`{about}, {kind}")
    if task_files:
        lines.append(f"`{TASK_FILES}/` holds the task's own files, read only (material to "
                     "read, not settings): " + ", ".join(f"`{name}`" for name in task_files)
                     + ".")
    lines.append("")
    if mode == "fresh":
        lines.append(f"They hold the seed's values (train score {fmt_score(first.score)}).")
    elif mode == "refine":
        lines.append(f"They hold the parent candidate {first.id}'s values (train score "
                     f"{fmt_score(first.score)}).")
    else:
        other = parents[1]
        lines.append(f"They hold parent A, candidate {first.id} (train score "
                     f"{fmt_score(first.score)}). Parent B, candidate {other.id} (train score "
                     f"{fmt_score(other.score)}), is in `{OTHER}/`, file for file: read it, "
                     "but write the result into the files above, which are the only ones read "
                     "back.")
    lines += [ASKS[mode], ""]
    for index, parent in enumerate(parents):
        whose = ("Its" if len(parents) == 1 else f"Parent {'AB'[index]}'s")
        if parent.records:
            lines.append(f"{whose} results on the training items it last ran "
                         f"({results_summary(parent.records)}):")
            lines += result_lines(parent.records)
        else:
            lines.append(f"{whose} candidate has no training results yet.")
        lines.append("")
    whose = "its" if len(parents) == 1 else "parent A's"
    lines += [f"`{ITEMS_FILE}` shows each of {whose} training items in full: the input, "
              "each step's output, the expected answer and the grader's reason.", ""]
    if board:
        lines += ["What the team's shared board shows this build (each score is a candidate's "
                  "mean score on the training items):", "", board, ""]
    follow = f"carries out strategy {strategy} and " if strategy else ""
    lines += [f"The best training score on the board so far: {fmt_score(best)}. Rewrite the "
              f"files of the settings you change so the pipeline {follow}scores higher on "
              "items like these: each file whole (never a diff, a placeholder or an "
              "explanation inside it), with your shell (for example `cat > file <<'EOF'` or "
              "`python3`). Leave a file as it is to keep its setting; a build that changes "
              "none builds nothing, and any other file you write is ignored. When you are "
              "done, reply with one or two sentences: what you changed and why it should "
              "score higher."]
    return "\n".join(lines)
