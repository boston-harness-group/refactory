"""Write a reproducing test: the model writes it, the test run decides.

    prepare -> emit -> materialise -> judge --proceed--> report
                ^                       |
                +-------- reloop -------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.repro_test.ops"


class WriteTest(nn.Mode):
    """One new test that fails on today's code by its own assertion."""

    name = "write_test"
    description = "write a test that fails on today's code for the right reason, source untouched"
    unscored_reason = "judged by whether its new test fails by assertion on today's code, which its gate requires"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "bug": nn.Knob("", "str", frozen=True, required=True,
                           description="the bug the test must catch, in the person's words"),
            "test_file": nn.Knob("tests/test_repro.py", "str", frozen=True,
                                 description="the new test file, relative to the repository"),
            "attempts": nn.Knob(2, "int", lo=1, hi=5, description="how many tests may be tried"),
            **repo_change.knobs(),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            knobs=("bug", "test_file", *repo_change.knob_names()),
            writes=("feedback.txt", "study.md"),
            produces=("name", "bug", "test_file", "feedback", *repo_change.produces()),
            notes="refuse a missing or empty repository; work in the run's own copy of it",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "Write one pytest test that fails on the code as it is today because of this "
                "bug: {{bug}}\n"
                "Write only the file {{test_file}}. Change no other file: the code is not to "
                "be fixed. The test must fail by its own assertion; an import error or a "
                "crash is not a reproduction.\n\n"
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
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "attempts_used", "verdict"),
            max_iterations=6,
            notes="the new test must fail by assertion, crash nowhere, and be the only change",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the test back as result/changes.patch and result/files/",
        ))
        graph.connect("prepare", "emit")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "judge")
        graph.connect("judge", "emit", condition="reloop")
        graph.connect("judge", "report", condition="proceed")
        return graph
