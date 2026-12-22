"""Write a check: the model writes it, two script runs decide.

    prepare (the fix patch must apply to the copy) -> reproduced --honest--> honest
                                                          | proceed
                                                          v
    emit -> materialise -> judge (defect: fails on purpose; fixed: passes) --proceed--> report
     ^                       |
     +-------- reloop -------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.check_writer.ops"


class WriteCheck(nn.Mode):
    """One check script that catches a defect and passes on its fix."""

    name = "write_check"
    description = "write a check script that fails on purpose on a defect and passes once the fix is applied"
    # As computed by `score`: 1 for the claim verdict ``resolved``, else 0.
    metrics = {"resolved": nn.Metric(
        "1 when the written check fails on the defect and passes on the fix; 0 "
        "otherwise, the honest \"not reproducible\" included", "maximize")}
    #: The new check script and nothing else (`ops.judge` checks the diff).
    output_scope = ("checks/",)

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "defect": nn.Knob("", "str", frozen=True, required=True,
                              description="the defect the check must catch, in the person's words"),
            "fix_patch": nn.Knob("", "str", frozen=True, required=True,
                                 description="a patch file that fixes the defect; the check must pass with it applied"),
            "check_file": nn.Knob("checks/check_defect.py", "str", frozen=True,
                                  description="the check script, under checks/ in the repository"),
            "attempts": nn.Knob(2, "int", lo=1, hi=5, description="how many checks may be tried"),
            **repo_change.knobs(),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            knobs=("defect", "fix_patch", "check_file", *repo_change.knob_names()),
            writes=("feedback.txt", "fix.patch", "study.md"),
            produces=("name", "defect", "check_file", "feedback", "claim_holds", *repo_change.produces()),
            notes="refuse a missing or empty repository or patch; the patch must apply before any model call",
        ))
        graph.add(nn.Node(
            "reproduced", "gate", evaluator=f"{OPS}:reproduced", max_iterations=1,
            notes="a fix already in the code: the honest result, no model call",
        ))
        graph.add(nn.Node(
            "honest", "op", call=f"{OPS}:honest",
            writes=("result.json",), produces=("claim_verdict",),
            notes="the defect is not in this code: report 'not reproducible', change nothing",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "Write a Python check script, {{check_file}}, run as `python {{check_file}}` "
                "from the repository's root. It must exit 1 on purpose (after printing what is "
                "wrong) while this defect is present, and exit 0 once it is fixed: {{defect}}\n"
                "Write only that file; do not fix the defect. A crash (an uncaught exception) "
                "is not a detection.\n\n"
                "## What the last attempt's runs said\n{{feedback}}\n\n"
                "`study.md` in the run directory lists the repository's files; read the code "
                "you rely on rather than guessing.\n\n"
                "{{emit_scope}}\n\n"
                "Write the block into emit.txt and return a one-line message.\n"
            ),
            reads=("feedback.txt", "study.md"),
            writes=("emit.txt",),
            produces=("emit",),
            route={"max_completion_tokens": 16000},
            notes="write the check as a block in emit.txt",
        ))
        graph.add(repo_change.materialise_node())
        graph.add(nn.Node(
            "judge", "gate", evaluator=f"{OPS}:judge",
            reads=("fix.patch",),
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "verdict", "claim_verdict"),
            max_iterations=6,
            notes="the check must fail on purpose on the defect and pass on the fixed copy",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the check back as result/changes.patch and result/files/",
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
        """1 when the check fails on the defect and passes on the fix (`resolved`); 0 for
        the honest "not reproducible"."""
        return 1.0 if run.facts.get("claim_verdict") == "resolved" else 0.0
