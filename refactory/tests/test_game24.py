"""Tests for the Game of 24 benchmark task (refactory_packages.game24)."""
from __future__ import annotations

from typing import Any

import pytest

from refactory_dsh import nn
from refactory_dsh.task import node_item
from refactory_dsh.tasks import ScorerOutput, Verdict


# ── solver ─────────────────────────────────────────────────────────────


def test_solver_solvable_cases():
    from refactory_packages.game24.solver import solve

    sol, n = solve((4, 7, 8, 8))
    assert sol is not None
    assert n > 0


def test_solver_unsolvable():
    from refactory_packages.game24.solver import solve

    sol, n = solve((1, 1, 1, 1))
    assert sol is None
    assert n == 0


def test_solver_fractions_needed():
    """1 5 5 5 is solvable only via fraction intermediates: 5*(5−1/5)."""
    from refactory_packages.game24.solver import solve

    sol, n = solve((1, 5, 5, 5))
    assert sol is not None
    assert n > 0


def test_solver_total_solvable():
    """1362 of 1820 multisets of 4 numbers from 1..13 are solvable."""
    from refactory_packages.game24.solver import all_multisets
    from refactory_packages.game24.tasks import _ensure_solved

    # Solved once for this file: the task keeps it, and the tests after this one use it.
    solved = _ensure_solved()
    assert len(all_multisets()) == 1820
    assert len(solved) == sum(1 for _combo, _solution, count in solved if count > 0) == 1362


def test_solver_determinism():
    """The selected subset is the same across two calls."""
    from refactory_packages.game24.tasks import _select_hard

    a = _select_hard()
    b = _select_hard()
    assert [item["id"] for item in a] == [item["id"] for item in b]
    assert [item["numbers"] for item in a] == [item["numbers"] for item in b]


# ── scorer ─────────────────────────────────────────────────────────────

_ITEM_478 = {"numbers": [4, 7, 8, 8], "numbers_str": "4 7 8 8", "solution": "(7 - 8/8) * 4"}
_ITEM_338 = {"numbers": [3, 3, 8, 8], "numbers_str": "3 3 8 8", "solution": "8 / (3 - 8/3)"}


def _score(item: dict, text: str) -> Verdict:
    from refactory_packages.game24.tasks import game24_scorer

    return game24_scorer(item, ScorerOutput(reply=text, files={}))


def test_scorer_valid_answer():
    v = _score(_ITEM_478, "(7 - 8/8) * 4")
    assert v.score == 1.0 and v.passed


def test_scorer_star_notation():
    v = _score(_ITEM_478, "(7 - 8/8) * 4")
    assert v.passed


def test_scorer_unicode_times():
    v = _score(_ITEM_478, "(7 - 8÷8) × 4")
    assert v.passed


def test_scorer_x_as_times():
    v = _score(_ITEM_478, "(7 - 8/8) x 4")
    assert v.passed


def test_scorer_wrong_total():
    v = _score(_ITEM_478, "4 + 7 + 8 + 8")
    assert not v.passed
    assert "27" in v.prediction


def test_scorer_number_reused():
    v = _score(_ITEM_478, "(4 + 4) * (8 - 8)")
    assert not v.passed
    assert "numbers" in v.prediction


def test_scorer_number_missing():
    v = _score(_ITEM_478, "4 * 7 - 8")
    assert not v.passed
    assert "numbers" in v.prediction


def test_scorer_number_extra():
    v = _score(_ITEM_478, "(4 + 7 + 8 + 8) - 3")
    assert not v.passed


def test_scorer_division_by_zero():
    v = _score(_ITEM_478, "4 / (8 - 8) * 7")
    assert not v.passed
    assert "division by zero" in v.prediction


def test_scorer_fraction_intermediates():
    """8/(3−8/3) = 24 exactly, via non-integer intermediates."""
    v = _score(_ITEM_338, "8/(3-8/3)")
    assert v.score == 1.0 and v.passed


def test_scorer_malicious_import():
    v = _score(_ITEM_478, "__import__('os').system('echo pwned')")
    assert not v.passed
    assert v.score == 0.0


def test_scorer_malicious_name():
    v = _score(_ITEM_478, "exit()")
    assert not v.passed


def test_scorer_malicious_power():
    v = _score(_ITEM_478, "4 ** 7 - 8 * 8")
    assert not v.passed


def test_scorer_malicious_call():
    v = _score(_ITEM_478, "int(24)")
    assert not v.passed


def test_scorer_empty():
    v = _score(_ITEM_478, "")
    assert not v.passed
    assert "empty" in v.prediction


def test_scorer_answer_prefix():
    v = _score(_ITEM_478, "Answer: (7 - 8/8) * 4")
    assert v.passed


def test_scorer_the_answer_is():
    v = _score(_ITEM_478, "The answer is (7 - 8/8) * 4.")
    assert v.passed


def test_scorer_backticks():
    v = _score(_ITEM_478, "`(7 - 8/8) * 4`")
    assert v.passed


def test_scorer_fenced_code_block():
    text = "Here is my solution:\n```\n(7 - 8/8) * 4\n```"
    v = _score(_ITEM_478, text)
    assert v.passed


def test_scorer_eq24_suffix():
    v = _score(_ITEM_478, "(7 - 8/8) * 4 = 24")
    assert v.passed


def test_scorer_trailing_period():
    v = _score(_ITEM_478, "(7 - 8/8) * 4.")
    assert v.passed


def test_scorer_dollar_wrapped():
    v = _score(_ITEM_478, "$(7 - 8/8) * 4$")
    assert v.passed


def test_scorer_multiline_last_line():
    v = _score(_ITEM_478, "Let me think...\n\n(7 - 8/8) * 4")
    assert v.passed


def test_scorer_prose_with_numbers_rejected():
    v = _score(_ITEM_478, "I think we should use 4 and 7 and 8")
    assert not v.passed


# ── task ───────────────────────────────────────────────────────────────


def test_task_inputs_exclude_solution():
    """The item file nodes actually receive must not contain the solution."""
    from refactory_packages.game24.tasks import Game24Task

    task = Game24Task()
    instances = task.instances()
    for inst in instances:
        item = {"id": inst.id, **inst.metadata}
        visible = node_item(item, task)
        assert "solution" not in visible, f"solution leaked in item {inst.id}"
        assert "num_solutions" not in visible
        assert "numbers" in visible
        assert "numbers_str" in visible


def test_task_splits_disjoint():
    from refactory_packages.game24.tasks import Game24Task

    task = Game24Task()
    manifest = task.parts_manifest()
    assert manifest is not None
    train = set(manifest["train"])
    val = set(manifest["val"])
    test = set(manifest["test"])
    assert len(train) == 30
    assert len(val) == 30
    assert len(test) == 60
    assert not (train & val)
    assert not (train & test)
    assert not (val & test)
    assert len(train | val | test) == 120


# ── task check ─────────────────────────────────────────────────────────


def test_task_check():
    from refactory_dsh.task_check import run_checks

    report = run_checks("refactory_packages.game24.tasks:Game24Task")
    for check in report.checks:
        assert check.status in ("PASS", "SKIP"), (
            f"check {check.name!r} {check.status}: {check.message}"
        )


# ── mode validates ─────────────────────────────────────────────────────


def test_mode_validates():
    from refactory_packages.game24.mode import Solve

    mode = Solve()
    state = mode.state_dict()
    errors = nn.validate_state(state)
    assert not errors, errors


# ── end-to-end walker ──────────────────────────────────────────────────


class _FakeModel:
    def __init__(self, answer: str = "ok") -> None:
        self.answer = answer
        self.prompts: list[str] = []
        self._tool_policy = ""

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        self.prompts.append(prompt)
        return self.answer

    def with_tool_policy(self, policy: str) -> _FakeModel:
        import copy
        c = copy.copy(self)
        c._tool_policy = policy
        return c


class _SolverModel:
    """Returns the canonical solution for each puzzle by reading the prompt."""

    def __init__(self) -> None:
        from refactory_packages.game24.tasks import Game24Task

        task = Game24Task()
        self._solutions = {}
        for inst in task.instances():
            self._solutions[inst.metadata["numbers_str"]] = inst.metadata["solution"]
        self._tool_policy = ""

    def complete(self, prompt: str, *, system: str = "", **kwargs: Any) -> str:
        for nums_str, sol in self._solutions.items():
            if nums_str in prompt:
                return sol
        return "0"

    def with_tool_policy(self, policy: str) -> _SolverModel:
        import copy
        c = copy.copy(self)
        c._tool_policy = policy
        return c


@pytest.fixture
def ten_items(monkeypatch) -> None:
    """The task cut to its first ten puzzles, so a run walks ten items and not all 120;
    the test below takes every puzzle."""
    from refactory_packages.game24 import tasks

    items = tasks._select_hard()[:10]
    monkeypatch.setattr(tasks, "_select_hard", lambda: items)


def test_every_puzzle_is_asked_and_scored(tmp_path):
    """All 120, through the mode's own prepare step, prompt and scorer in this process:
    the numbers are in the prompt, the solution scores 1 and a wrong expression 0."""
    from refactory_dsh.nn.executor import RunContext, render
    from refactory_packages.game24 import ops
    from refactory_packages.game24.mode import Solve
    from refactory_packages.game24.tasks import Game24Task

    task, model = Game24Task(), _SolverModel()
    solve = Solve().graph().nodes["solve"]
    knobs = {name: knob.default for name, knob in Solve.declare().items()}
    scores = []
    for inst in task.instances():
        item = {"id": inst.id, **inst.metadata}
        ctx = RunContext(tmp_path, knobs=knobs)
        ctx.write_json("current_item.json", node_item(item, task))
        ctx.facts.update(ops.prepare(ctx))
        prompt = render(solve.prompt_template, ctx)
        assert item["numbers_str"] in prompt, inst.id
        scores.append([_score(item, reply).score
                       for reply in (model.complete(prompt), "1 + 2 + 3")])
    assert scores == [[1.0, 0.0]] * 120


def test_walker_correct_answer(tmp_path, ten_items):
    """A known-good expression scores 1.0."""
    from refactory_packages.game24.mode import Solve

    mode = Solve()
    model = _SolverModel()
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error
    scores = [e["score"] for e in result.facts.get("item_scores", [])]
    assert scores == [1.0] * 10, f"not all scores 1.0: {scores}"


def test_walker_wrong_answer(tmp_path, ten_items):
    """A wrong expression scores 0.0."""
    from refactory_packages.game24.mode import Solve

    mode = Solve()
    model = _FakeModel("1 + 2 + 3")
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error
    scores = [e["score"] for e in result.facts.get("item_scores", [])]
    assert scores == [0.0] * 10, f"unexpected non-zero scores: {scores}"


def test_scorer_wrong_numbers_reach_24():
    """3*8=24 but uses wrong numbers for [4,7,8,8] — scorer must reject."""
    v = _score(_ITEM_478, "3 * 8")
    assert not v.passed
    assert "numbers" in v.prediction


def test_scorer_fraction_intermediates_exact():
    """8/(3−8/3) must score 1.0; a float-arithmetic scorer would fail."""
    v = _score(_ITEM_338, "8 / (3 - 8/3)")
    assert v.score == 1.0 and v.passed


def test_scorer_float_literal_rejected():
    v = _score(_ITEM_478, "(7 - 8.5/8.5) * 4")
    assert not v.passed


def test_scorer_float_zero_rejected():
    v = _score(_ITEM_338, "8.0 * 3")
    assert not v.passed


def test_scorer_scientific_notation_rejected():
    v = _score(_ITEM_478, "1e1 + 7 + 4 + 8 - 8")
    assert not v.passed


def test_scorer_name_node_rejected():
    """Name nodes must not be silently accepted (even if result is correct)."""
    v = _score(_ITEM_478, "4 * (7 - 8/8) + a")
    assert not v.passed


def test_scorer_bare_name_rejected():
    v = _score(_ITEM_478, "x * 24")
    assert not v.passed


def test_scorer_x_normalize_preserves_words():
    """x between operands is ×, but inside words like 'max' is not."""
    v = _score(_ITEM_478, "(7 - 8/8) x 4")
    assert v.passed
    from refactory_packages.game24.tasks import _normalize
    assert "max" in _normalize("max(1,2)")


# ── tool_policy ──────────────────────────────────────────────────────


def test_solve_node_has_no_tools():
    """The solve node has tool_policy='none' — the solver has no tools."""
    from refactory_packages.game24.mode import Solve

    mode = Solve()
    graph = mode.build()
    solve = graph.nodes["solve"]
    assert solve.tool_policy == "none"


def test_walker_runs_with_tool_policy_none(tmp_path, ten_items):
    """Walker evaluation works with tool_policy='none' on the solve node."""
    from refactory_packages.game24.mode import Solve

    mode = Solve()
    model = _SolverModel()
    result = mode.evaluate(tmp_path, model=model)
    assert result.exit_ok, result.error


def test_spine_reserves_tool_markup_retry_for_no_tools():
    """The spine reserves an extra session for a no-tools step that may write
    tool-call markup (`node_retry.refuses_tool_markup`). Verify the solve node
    would trigger that reservation."""
    from refactory_dsh.node_retry import refuses_tool_markup
    from refactory_packages.game24.mode import Solve

    mode = Solve()
    graph = mode.build()
    solve = graph.nodes["solve"]
    assert refuses_tool_markup(solve.tool_policy, solve.keeps_tool_markup)
