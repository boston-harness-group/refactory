"""Read, then report: the model finds, the gate checks every quote against the input.

    prepare -> emit -> materialise -> judge (every quote is in its file) --proceed--> report
                ^                       |
                +-------- reloop -------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.input_report.ops"

#: The report's stated format, in the prompt and in the README.
FORMAT = ('a JSON list, and nothing else: [{"finding": "<what it is>", "file": "<path relative '
          'to the folder>", "quote": "<text copied exactly from that file>"}]; an empty list '
          'when the folder holds nothing the question asks about')


class Report(nn.Mode):
    """Findings in the person's files, each one quoted from where it is."""

    name = "report"
    description = "answer a question about a folder of files with findings that each quote their file"
    unscored_reason = "judged by whether every finding quotes the file it names, which its gate requires"

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "question": nn.Knob("", "str", frozen=True, required=True,
                                description="what to look for, e.g. 'every TODO left in the code'"),
            "attempts": nn.Knob(2, "int", lo=1, hi=5, description="how many reports may be tried"),
            **repo_change.knobs(),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            knobs=("question", *repo_change.knob_names()),
            writes=("feedback.txt", "study.md"),
            produces=("name", "question", "feedback", "format", *repo_change.produces()),
            notes="refuse a missing or empty folder; list what the run's copy holds",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "Answer this about the files in the folder: {{question}}\n"
                "`study.md` in the run directory lists them. Read each file you cite; do not "
                "guess. Write `report.json` at the folder's root as {{format}}. Every quote is "
                "checked against its file, and a finding whose quote is not there sends the "
                "report back. Change no other file.\n\n"
                "## What the last check said\n{{feedback}}\n\n"
                "{{emit_scope}}\n\n"
                "Write the block into emit.txt and return a one-line message.\n"
            ),
            reads=("feedback.txt", "study.md"),
            writes=("emit.txt",),
            produces=("emit",),
            route={"max_completion_tokens": 16000},
            notes="write report.json as a block in emit.txt",
        ))
        graph.add(repo_change.materialise_node())
        graph.add(nn.Node(
            "judge", "gate", evaluator=f"{OPS}:judge",
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "attempts_used", "verdict"),
            max_iterations=6,
            notes="report.json is the only change, in the stated format, every quote in its file",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the report back as result/files/report.json",
        ))
        graph.connect("prepare", "emit")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "judge")
        graph.connect("judge", "emit", condition="reloop")
        graph.connect("judge", "report", condition="proceed")
        return graph
