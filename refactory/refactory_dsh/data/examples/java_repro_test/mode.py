"""Write a reproducing JUnit test: the model writes it, Maven's test report decides.

    prepare (a fix patch, when given, must apply to the copy) -> reproduced --honest--> honest
                                                                   | proceed            ^
                                                                   v                    |
                              emit -> materialise -> judge --proceed--> report          |
                               ^                       |  \\--honest--------------------+
                               +------- reloop --------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.java_repro_test.ops"


class WriteJUnitTest(nn.Mode):
    """One new JUnit test class that fails on today's code by its own assertion."""

    name = "write_junit_test"
    description = "write a JUnit test that fails on today's code because of the bug, source untouched"
    # As computed by `score`: 1 for the claim verdict ``resolved`` or ``reproduced``,
    # else 0.
    metrics = {"reproduced": nn.Metric(
        "1 when the written test fails on today's code because of the bug (and, given "
        "a fix, passes on it); 0 otherwise, the honest \"not reproducible\" included",
        "maximize")}
    #: A new test class and nothing else (`ops.judge` checks the diff).
    output_scope = ("src/test/java/",)

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "bug": nn.Knob("", "str", frozen=True, required=True,
                           description="the bug the test must catch, in the person's words"),
            "test_class": nn.Knob("ReproTest", "str", frozen=True,
                                  description="the new test class, by its full name "
                                              "(com.example.ReproTest); it goes under src/test/java"),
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
            knobs=("bug", "test_class", "fix_patch", *repo_change.knob_names()),
            writes=("feedback.txt", "study.md", "fix.patch"),
            produces=("name", "bug", "test_class", "test_file", "feedback", "claim_holds",
                      *repo_change.produces()),
            notes="refuse a missing or empty repository, one that is not a Maven project, and "
                  "a machine without Maven; with a fix patch, check it applies first",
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
                "Write one JUnit 5 test class that fails on the code as it is today because of "
                "this bug: {{bug}}\n"
                "Write only the new file {{test_file}}, declaring the class {{test_class}}. "
                "Change no other file: the code is not to be fixed, and neither is pom.xml. "
                "Call the project's own classes (under src/main/java) and assert what the bug "
                "report says the right result is, with JUnit's assertions "
                "(`org.junit.jupiter.api.Assertions`), so the test fails by its own assertion "
                "now and passes once the bug is fixed. A test that does not compile, or that "
                "throws anything but an assertion failure, is not a reproduction, and neither "
                "is a class of the project the test declares itself: use the real one.\n\n"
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
            notes="write the test class as a block in emit.txt",
        ))
        graph.add(repo_change.materialise_node())
        graph.add(nn.Node(
            "judge", "gate", evaluator=f"{OPS}:judge",
            reads=("fix.patch",),
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "verdict", "claim_verdict"),
            max_iterations=6,
            notes="one new test class; it uses the project's code, fails by a JUnit assertion "
                  "now, and passes with the fix when one is given",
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
