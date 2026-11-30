"""Reproduce, then fix: the person's test decides both.

    prepare (the test must fail by assertion) -> emit -> materialise -> judge --proceed--> report
                                                  ^                       |
                                                  +-------- reloop -------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.fix_repro.ops"


class Fix(nn.Mode):
    """Change the code until a test that fails today passes, and the suite with it."""

    name = "fix"
    description = "reproduce a failing test in a copy of the repository, then fix the code until it passes"
    unscored_reason = "judged by whether the reproduced test and the suite pass after the fix, which its gate requires"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "test": nn.Knob("", "str", frozen=True, required=True,
                            description="the failing test, as a pytest node id, e.g. tests/test_calc.py::test_add"),
            "suite": nn.Knob("tests", "str", frozen=True,
                             description="the tests that must still pass after the fix"),
            "attempts": nn.Knob(3, "int", lo=1, hi=5, description="how many fixes may be tried"),
            **repo_change.knobs(),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            knobs=("test", "suite", *repo_change.knob_names()),
            writes=("feedback.txt", "reproduced.json", "study.md"),
            produces=("name", "test", "suite", "feedback", *repo_change.produces()),
            notes="refuse a missing or empty repository; the test must fail by assertion before any change",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "This test fails on the code as it is: {{test}}\n"
                "What it said:\n{{feedback}}\n\n"
                "Change the code so it passes, with the smallest change that does it. Do not "
                "change, skip or delete the test, and "
                "keep the other tests in {{suite}} passing.\n\n"
                "`study.md` in the run directory lists the repository's files; read the code "
                "you rely on rather than guessing.\n\n"
                "{{emit_scope}}\n\n"
                "Write the blocks into emit.txt and return a one-line message.\n"
            ),
            reads=("feedback.txt", "study.md"),
            writes=("emit.txt",),
            produces=("emit",),
            route={"max_completion_tokens": 16000},
            notes="write the fix as blocks in emit.txt",
        ))
        graph.add(repo_change.materialise_node())
        graph.add(nn.Node(
            "judge", "gate", evaluator=f"{OPS}:judge",
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "attempts_used", "verdict"),
            max_iterations=8,
            notes="the test and the suite must pass, nothing crashed, and the test left as it was",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the fix back as result/changes.patch and result/files/",
        ))
        graph.connect("prepare", "emit")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "judge")
        graph.connect("judge", "emit", condition="reloop")
        graph.connect("judge", "report", condition="proceed")
        return graph
