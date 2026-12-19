"""Write a reproducing test: the model writes it, the test runs decide.

    prepare (a fix patch, when given, must apply to the copy) -> reproduced --honest--> honest
                                                                   | proceed            ^
                                                                   v                    |
                              emit -> materialise -> judge --proceed--> report          |
                               ^                       |  \\--honest--------------------+
                               +------- reloop --------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.repro_test.ops"


class WriteTest(nn.Mode):
    """One new test that fails on today's code by its own assertion, about the bug."""

    name = "write_test"
    description = "write a test that fails on today's code because of the bug, source untouched"
    # As computed by `score`: 1 for the claim verdict ``resolved`` or ``reproduced``,
    # else 0.
    metrics = {"reproduced": nn.Metric(
        "1 when the written test fails on today's code because of the bug (and, given "
        "a fix, passes on it); 0 otherwise, the honest \"not reproducible\" included",
        "maximize")}
    #: A new test file and nothing else (`ops.judge` checks the diff).
    output_scope = ("tests/", "test_*.py", "*/test_*.py")

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "bug": nn.Knob("", "str", frozen=True, required=True,
                           description="the bug the test must catch, in the person's words"),
            "test_file": nn.Knob("tests/test_repro.py", "str", frozen=True,
                                 description="the new test file, relative to the repository"),
            "fix_patch": nn.Knob("", "str", frozen=True,
                                 description="optional: a patch that fixes the bug; the test must "
                                             "then pass with it applied"),
            "attempts": nn.Knob(2, "int", lo=1, hi=5, description="how many tests may be tried"),
            **repo_change.knobs(),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            knobs=("bug", "test_file", "fix_patch", *repo_change.knob_names()),
            writes=("feedback.txt", "study.md", "fix.patch"),
            produces=("name", "bug", "test_file", "feedback", "claim_holds", *repo_change.produces()),
            notes="refuse a missing or empty repository; with a fix patch, check it applies first",
        ))
        graph.add(nn.Node(
            "reproduced", "gate", evaluator=f"{OPS}:reproduced", max_iterations=1,
            notes="a fix patch that is already in the code: the honest result, no model call",
        ))
        graph.add(nn.Node(
            "honest", "op", call=f"{OPS}:honest",
            writes=("result.json",), produces=("claim_verdict",),
            notes="the bug is not in this code: report 'not reproducible', change nothing",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "Write one pytest test that fails on the code as it is today because of this "
                "bug: {{bug}}\n"
                "Write only the new file {{test_file}}. Change no other file: the code is not "
                "to be fixed. Import the code under test from the repository and assert what "
                "the bug report says the right result is, so the test fails by its own "
                "assertion now and passes once the bug is fixed. Every assertion must be about "
                "a value the repository's code produced. An import error or a crash is not a "
                "reproduction, and neither is an import the test sets up itself: import the "
                "repository's real module. You may add the repository's own source folder to "
                "`sys.path` (a `__file__`-based path or a relative one such as `src`), but do "
                "not write `sys.modules`, install import hooks, use an `importlib` loader, or "
                "write a stub module. Never compare floats with `==`: use `pytest.approx`, or "
                "`decimal.Decimal` for money and other decimal amounts.\n\n"
                "## What the last attempt's test run said\n{{feedback}}\n\n"
                "`study.md` in the run directory lists the repository's files; read the code "
                "you rely on rather than guessing.\n\n"
                "{{emit_scope}}\n\n"
                "Write the block into emit.txt and return a one-line message.\n"
            ),
            reads=("feedback.txt", "study.md"),
            writes=("emit.txt",),
            produces=("emit",),
            route={"max_completion_tokens": 16000},
            notes="write the test as a block in emit.txt",
        ))
        graph.add(repo_change.materialise_node())
        graph.add(nn.Node(
            "judge", "gate", evaluator=f"{OPS}:judge",
            reads=("fix.patch",),
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "verdict", "claim_verdict"),
            max_iterations=6,
            notes="one new test file; its tests assert on the repository's code, fail by "
                  "assertion now, and pass with the fix when one is given",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the test back as result/changes.patch and result/files/",
        ))
        graph.connect("prepare", "reproduced")
        graph.connect("reproduced", "emit", condition="proceed")
        graph.connect("reproduced", "honest", condition="honest")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "judge")
        graph.connect("judge", "emit", condition="reloop")
        graph.connect("judge", "honest", condition="honest")
        graph.connect("judge", "report", condition="proceed")
        return graph

    def score(self, run: nn.RunResult) -> float:
        """1 when the test reproduces the bug (and, with a fix, passes on it); 0 for the
        honest "not reproducible"."""
        return 1.0 if run.facts.get("claim_verdict") in ("resolved", "reproduced") else 0.0
