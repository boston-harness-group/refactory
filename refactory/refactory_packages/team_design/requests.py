"""What the team's stages are shown of a repository: the requests of a git candidate.

The team engine (``team/engine.py``) asks its workspace for each request's text; for a
mode state they are ``team/stages.py``'s and ``team/build.py``'s, and for a candidate that
is a commit (``git_workspace.py``, akashgit/refactory#14) they are these. Same stages, same
replies -- each request ends asking for the JSON object its stage's reader reads
(``stages.RESEARCH_REPLY`` ...), and a build's modes ask what the swarm's do
(``build.ASKS``) -- adapted to a repository:

- **The problem** is the brief the team builds (``Problem.brief``, quoted on a ``Brief:``
  line, so the steering block points at it rather than repeating it), the grader's test
  command, and that a candidate's score is the fraction of the tests that pass, with the
  seed's own test files and runner configuration whatever a build changes in them, and the
  approved new tests, which a build's folder holds too (``Problem.tests``): what the
  team is scored by is said, never hidden, as a test command is the train side -- but not
  how the grader counts the tests. A judge's rubric, when the grader has one, is never
  shown (the selection side).
- **A candidate** (``Shown``) is its change from the seed -- the files it changes (git's
  stat) and the diff itself, cut to ``DIFF_CHARS`` -- or, for the seed, the repository's
  files by path.
- **The evidence** is train only: a candidate's train score and train records
  (``problem.result_lines``: the command's summary and each failing test check_digest
  found) and the last ``OUTPUT_CHARS`` of the test command's own output on it. Never a
  selection score or a judge's verdict.
- **The board** is the engine's view of it (train scores only), as for a mode state.

A build is told what its folder holds (``store.clone``): the repository at its first
parent's commit, a crossover's second parent's files beside it, its task and its parent's
whole test output in ``store.SIDE``; that its change is read back as the folder's files
against its parent, text files only, never anything under ``SIDE``; and that the folder
has no network. It is not told to use git, which a sealed shell may not be able to run
(macOS's ``/usr/bin/git`` is a developer-tools shim that does not run sealed): the
request shows its parent's change from the seed itself. Its reply is the build's
rationale.

This module has one job: those texts. Choosing the stage, the call and reading the reply
are the engine's; reading the candidate and its evidence for a request is
``git_workspace.py``'s.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from refactory_dsh.optim.base import fmt_score
from refactory_dsh.optim.evidence import clip, exact_block

from refactory_packages.team.build import ASKS
from refactory_packages.team.problem import framing_lines, result_lines, results_summary
from refactory_packages.team.seams import Parent
from refactory_packages.team.stages import (
    ASSESS_REPLY, FRAME_REPLY, RESEARCH_REPLY, REVIEW_REPLY, STRATEGY_REPLY,
)
from refactory_packages.team_design.approved_tests import ApprovedTests
from refactory_packages.team_design.store import OTHER, SIDE

#: Every stage call's system prompt: the team's, for a repository.
SYSTEM = ("You are one agent in a team of agents changing a software repository to meet a "
          "brief. The team shares a board of notes, strategies, candidates and reviews. You "
          "get one task at a time together with a slice of the board. Do that task well and "
          "stop; other agents handle the other tasks. Write for the builders who will act on "
          "your output: be concrete, specific and terse. Answer with one JSON object.")
#: A build session's system prompt: the team's framing, the builder's clone and its tool.
BUILD_SYSTEM = ("You are one agent in a team of agents changing a software repository to meet "
                "a brief. The team shares a board of notes, strategies, candidates and "
                "reviews. You are this build's builder: your working folder holds the "
                "repository at the candidate you build on, and you change its files there, "
                "then stop; the team runs its tests on what you leave. Your one tool is a "
                "shell in that folder, which reads and writes that folder only and has no "
                "network.")
#: The characters of a candidate's diff a request shows, of the test command's output (its
#: last ones), and of the seed's file list.
DIFF_CHARS = 6000
OUTPUT_CHARS = 3000
FILES_CHARS = 2000
#: The files in a build's ``SIDE``: its task, and its first parent's whole test output.
TASK_FILE = "TASK.md"
OUTPUT_FILE = "test-output.txt"


@dataclass(frozen=True)
class Problem:
    """What the team builds and how it is scored: the ``brief``, the grader's test
    ``command``, the seed's ``files``, and which of them are the grader's ``tests``."""

    brief: str
    command: str
    files: Sequence[str]
    tests: ApprovedTests = field(default_factory=ApprovedTests)


@dataclass(frozen=True)
class Shown:
    """A candidate as a request shows it: its ``id``, whether it is the ``seed``, and its
    change from the seed (``stat``, ``diff``; empty for the seed)."""

    id: str
    seed: bool
    stat: str = ""
    diff: str = ""


def problem_lines(problem: Problem) -> list[str]:
    """The brief, and the test command the team is scored by, on the seed's tests and the
    approved new ones."""
    added = list(problem.tests.added)
    new = (f", with the new tests the person approved laid over them ({', '.join(added)}; "
           "every build's folder holds them too)" if added else "")
    return [f"Brief: {problem.brief.strip()}", "",
            "The team's grader runs this test command in a fresh copy of the repository at "
            "each candidate, with no network, and always with the seed's own test files and "
            f"test runner configuration ({problem.tests.describe()}){new}: what a build "
            "changes in those is set aside, never part of its candidate. A candidate's train "
            "score is the fraction of those tests that pass:", "", *exact_block(problem.command)]


def candidate_lines(shown: Shown, problem: Problem) -> list[str]:
    """``shown``'s change from the seed: the files it changes and its diff, cut; for the
    seed, the repository's files."""
    if shown.seed:
        listing = clip(", ".join(problem.files), FILES_CHARS) or "(none)"
        return [f"Candidate {shown.id} is the repository as it was (the seed), unchanged. Its "
                f"files ({len(problem.files)}): {listing}"]
    return [f"Candidate {shown.id} changes the repository (the seed) like this:", "",
            *exact_block(shown.stat.rstrip("\n")), "", "Its change, as a diff:", "",
            *exact_block(clip(shown.diff, DIFF_CHARS))]


def evidence_lines(score: Any, records: Sequence[Mapping[str, Any]], output: str, *,
                   whose: str = "Its") -> list[str]:
    """A candidate's train evidence: its score and records, and the test command's output
    on it, its last lines."""
    if not records:
        return [f"{whose} tests have not run yet."]
    tail = output.strip()
    cut = len(tail) > OUTPUT_CHARS
    return [f"{whose} test results (train score {fmt_score(score)}; "
            f"{results_summary(records)}):", *result_lines(records), "",
            "The test command's output" + (" (its last lines)" if cut else "") + ":", "",
            *exact_block(tail[-OUTPUT_CHARS:] if cut else tail)]


def research_request(problem: Problem, shown: Shown, score: Any,
                     records: Sequence[Mapping[str, Any]], output: str, board: str, *,
                     framing: str = "") -> str:
    """The research request: the problem, the candidate and its train evidence, ``board``
    (the notes already on it) and the island's ``framing``, if any."""
    lines = ["TASK: RESEARCH", "", *framing_lines(framing), *problem_lines(problem), "",
             *candidate_lines(shown, problem), "", *evidence_lines(score, records, output), "",
             board, "",
             "Write 3-6 new notes that will help the builders. Useful kinds of notes: known "
             "results and best practices for software like this (with numbers where you know "
             "them), the structure of the problem, techniques and libraries that fit it, what "
             "the tests check and why they fail (the output above shows it), pitfalls. Do not "
             "repeat the notes already on the board. Mark anything you are unsure of as "
             "uncertain. Each body at most ~120 words.",
             "",
             RESEARCH_REPLY]
    return "\n".join(lines)


def strategize_request(problem: Problem, shown: Shown, board: str, *,
                       framing: str = "") -> str:
    """The strategize request: the problem, the candidate, ``board`` (the notes, the
    strategies with their builds, the best candidates by train score) and the island's
    ``framing``, if any."""
    lines = ["TASK: STRATEGIZE", "", *framing_lines(framing), *problem_lines(problem), "",
             *candidate_lines(shown, problem), "", board, "",
             "Propose ONE new strategy that a builder can carry out in a single build, which "
             "changes the repository's files. It must be meaningfully different from the "
             "strategies above (a different idea or design, not a change of wording) and have "
             "a real chance of passing more of the tests than the best candidate while "
             "meeting the brief. `approach`: concrete steps (what to write where, and how to "
             "tell it worked), at most ~200 words. `rationale`: why it should score higher. "
             "`differs_from`: how it differs from the strategies above.",
             "",
             STRATEGY_REPLY]
    return "\n".join(lines)


def review_request(problem: Problem, shown: Shown, board: str, *, framing: str = "") -> str:
    """The review request: the problem, the candidate to review, ``board`` (its train
    score beside the board's best, how it was built and why, its train feedback, its
    latest review) and the island's ``framing``, if any."""
    lines = ["TASK: REVIEW", "", *framing_lines(framing), *problem_lines(problem), "",
             *candidate_lines(shown, problem), "", board, "",
             "Review it as a demanding expert. `diagnosis`: what limits its score and its fit "
             "to the brief (be specific: which file, which function, which failing test). "
             "`keep`: what is good and must be preserved. `next_steps`: 2-5 concrete changes, "
             "most promising first, each one a builder can try in one build.",
             "",
             REVIEW_REPLY]
    return "\n".join(lines)


def frame_request(problem: Problem, shown: Shown, score: Any,
                  records: Sequence[Mapping[str, Any]], output: str, islands: int) -> str:
    """The frame request: ``islands`` angles of attack, from the problem and the seed's
    train evidence."""
    lines = ["TASK: FRAME", "", *problem_lines(problem), "", *candidate_lines(shown, problem),
             "", *evidence_lines(score, records, output), "",
             f"Propose {islands} genuinely different angles of attack on this problem, one per "
             "island of the team. Each island's agents will research, strategize and build "
             "within their angle, so the angles should lead to different families of "
             "solutions (different designs, techniques or libraries), not variations in "
             "effort. Each description: 2-4 sentences.",
             "",
             FRAME_REPLY]
    return "\n".join(lines)


def assess_request(problem: Problem, shown: Shown, score: Any,
                   records: Sequence[Mapping[str, Any]], output: str) -> str:
    """The assess request: each stage's need rated, from the problem and the seed's train
    evidence."""
    lines = ["TASK: ASSESS", "", *problem_lines(problem), "", *candidate_lines(shown, problem),
             "", *evidence_lines(score, records, output), "",
             "A team of identical agents will work on this problem. Each free agent takes one "
             "of four stages:",
             "- research: gather known results, best practices, techniques and pitfalls into "
             "notes;",
             "- strategize: propose a genuinely different approach for builders to try;",
             "- build: change the repository into a new candidate, which the team's tests grade "
             "(this is where results come from);",
             "- review: diagnose a strong candidate and say what to fix or try next.",
             "",
             "Rate how much THIS problem needs each stage, 0-3 (0 = barely, 1 = a little, "
             "2 = normal, 3 = critical). Consider: are there known results or best practices "
             "worth looking up? How many truly different designs are plausible? How hard is "
             "it to write code that passes? How subtle are the failures, and how much would a "
             "diagnosis help the next attempt? Give a one-paragraph rationale.",
             "",
             ASSESS_REPLY]
    return "\n".join(lines)


def build_request(mode: str, problem: Problem, parents: Sequence[Parent],
                  shown: Sequence[Shown], outputs: Sequence[str], board: str, *,
                  best: Any = None, strategy: str | None = None, framing: str = "") -> str:
    """The build request: ``mode`` (``build.ASKS``), the problem, the ``parents`` (two for a
    crossover) with each one's change (``shown``) and test output (``outputs``), ``board``
    (the board's build view, train scores only), ``best`` (the board's best train score),
    for a fresh build the ``strategy`` it follows, and the island's ``framing``."""
    if mode not in ASKS:
        raise ValueError(f"a build's mode is one of {', '.join(ASKS)}, not {mode!r}")
    first = parents[0]
    what = "the repository as it was (the seed)" if shown[0].seed else f"candidate {first.id}"
    lines = [f"TASK: BUILD ({mode})", "", *framing_lines(framing),
             f"Your working folder holds the repository at {what} (train score "
             f"{fmt_score(first.score)}); what it changes from the seed is below."]
    if mode == "crossover":
        lines.append(f"Parent B, candidate {parents[1].id} (train score "
                     f"{fmt_score(parents[1].score)}), is beside it: its files are in "
                     f"`{OTHER}/`. Read them, but make the result in the folder's own files, "
                     "which are the only ones read back.")
    lines += ["", ASKS[mode], "", *problem_lines(problem), ""]
    for index, (parent, seen, output) in enumerate(zip(parents, shown, outputs)):
        whose = "Its" if len(parents) == 1 else f"Parent {'AB'[index]}'s"
        if not seen.seed:
            lines += [f"{whose} change from the seed:", "", *exact_block(seen.stat.rstrip("\n")),
                      "", *exact_block(clip(seen.diff, DIFF_CHARS)), ""]
        lines += [*evidence_lines(parent.score, parent.records, output, whose=whose), ""]
    whose = "its" if len(parents) == 1 else "parent A's"
    lines += [f"`{SIDE}/{TASK_FILE}` holds this task and `{SIDE}/{OUTPUT_FILE}` {whose} whole "
              "test output; nothing in that folder is read back.", ""]
    if board:
        lines += ["What the team's shared board shows this build (each score is a candidate's "
                  "train score, its tests' pass fraction):", "", board, ""]
    follow = f"carries out strategy {strategy}, " if strategy else ""
    lines += [f"The best train score on the board so far: {fmt_score(best)}. Change the "
              f"repository's files with your shell so that it {follow}meets the brief and "
              "passes more of the tests: edit, add or delete files, and run the tests if you "
              "like (the folder has no network, so nothing can be installed). What is read "
              "back is the folder's files against the candidate you started from, and "
              f"nothing under `{SIDE}/` is. Text files only: a binary file, a symbolic link or "
              "a changed file mode makes the build refused. A build that changes nothing "
              "builds nothing. When you are done, reply with one or two sentences: what you "
              "changed and why it should score higher."]
    return "\n".join(lines)
