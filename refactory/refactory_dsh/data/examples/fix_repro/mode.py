"""Reproduce, then fix: the person's test decides both, before and after.

    prepare (the test, on the copy as it is) -> reproduced --honest--> honest
                                                    | proceed
                                                    v
                                 emit -> materialise -> judge --proceed--> report
                                  ^                      |
                                  +------- reloop -------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.fix_repro.ops"


class Fix(nn.Mode):
    """Change the code until a test that fails today passes, and the suite with it."""

    name = "fix"
    description = "reproduce a failing test in a copy of the repository, then fix the code until it passes"
    # As computed by `score`: 1 for the claim verdict ``resolved`` (`ops.check`: the
    # test failed before, and after the fix it and the rest of the suite pass), else 0.
    metrics = {"resolved": nn.Metric(
        "1 when the test failed on the code as it was and, after the fix, it and the "
        "rest of the suite pass; 0 otherwise, the honest \"nothing to fix\" included",
        "maximize")}
    #: Source files only: tests, conftest.py and pytest's configuration are refused by the
    #: judge (`ops.protected`), so a fix cannot pass by changing what checks it.
    output_scope = ("*.py",)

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
            writes=("feedback.txt", "study.md"),
            produces=("name", "test", "suite", "feedback", "claim_holds", *repo_change.produces()),
            notes="refuse a missing or empty repository; run the test on the copy before any change",
        ))
        graph.add(nn.Node(
            "reproduced", "gate", evaluator=f"{OPS}:reproduced", max_iterations=1,
            notes="go on only when the test failed by its assertion; else the honest result",
        ))
        graph.add(nn.Node(
            "honest", "op", call=f"{OPS}:honest",
            writes=("result.json",), produces=("claim_verdict",),
            notes="the test already passes: nothing to fix, no change, no model call",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "This test fails on the code as it is: {{test}}\n"
                "What it said:\n{{feedback}}\n\n"
                "Change the source code so it passes, with the smallest change that does it. "
                "Change no test file, no conftest.py and no pytest configuration: a change to "
                "any of them is refused. Keep the other tests in {{suite}} passing.\n\n"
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
            produces=("feedback", "verdict", "claim_verdict"),
            max_iterations=8,
            notes="source files only changed; the test and the suite pass; nothing crashed",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the fix back as result/changes.patch and result/files/",
        ))
        graph.connect("prepare", "reproduced")
        graph.connect("reproduced", "emit", condition="proceed")
        graph.connect("reproduced", "honest", condition="honest")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "judge")
        graph.connect("judge", "emit", condition="reloop")
        graph.connect("judge", "report", condition="proceed")
        return graph

    def score(self, run: nn.RunResult) -> float:
        """1 when the test failed before and passes after (`resolved`); 0 for the honest
        "nothing to fix", and for a run that made no claim at all."""
        return 1.0 if run.facts.get("claim_verdict") == "resolved" else 0.0
