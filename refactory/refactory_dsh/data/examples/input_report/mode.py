"""Scan, then report: a deterministic scan decides which lines the report covers, the
model says what each one is, and the gate checks every quote against the input.

    prepare (scan for the pattern) -> found --honest--> honest (nothing to report)
                                        | proceed
                                        v
             emit -> materialise -> judge (every match covered, every quote a whole line) --proceed--> report
              ^                       |
              +-------- reloop -------+
"""

from __future__ import annotations

from refactory_dsh import nn, repo_change

OPS = "refactory_packages.input_report.ops"

#: The report's stated format, in the prompt and in the README.
FORMAT = ('a JSON list, and nothing else: [{"finding": "<what it is>", "file": "<path relative '
          'to the folder>", "quote": "<a whole line copied exactly from that file>"}]')


class Report(nn.Mode):
    """Findings in the person's files, every matching line covered and quoted whole."""

    name = "report"
    description = "report every line of a folder that matches a pattern, each finding quoting its line"
    # As computed by `score`: 1 for the claim verdict ``reported`` (`ops`: every finding
    # quotes a whole line of its file, and no matching line is left unquoted), else 0.
    metrics = {"reported": nn.Metric(
        "1 when the report quotes every line that matches the pattern and each finding "
        "quotes a whole line of its file; 0 otherwise, the honest \"nothing matches\" "
        "included", "maximize")}
    #: The report and nothing else (`ops.judge` checks the diff).
    output_scope = ("report.json",)

    @classmethod
    def declare(cls) -> dict[str, nn.Knob]:
        return {
            "question": nn.Knob("", "str", frozen=True, required=True,
                                description="what to say about each line, e.g. 'what is left to do'"),
            "pattern": nn.Knob("", "str", frozen=True, required=True,
                               description="a regular expression for the lines to report, e.g. 'TODO'"),
            "attempts": nn.Knob(2, "int", lo=1, hi=5, description="how many reports may be tried"),
            **repo_change.knobs(),
        }

    def build(self) -> nn.Graph:
        graph = nn.Graph()
        graph.add(nn.Node(
            "prepare", "op", call=f"{OPS}:prepare",
            knobs=("question", "pattern", *repo_change.knob_names()),
            writes=("feedback.txt", "study.md", "matches.json"),
            produces=("name", "question", "feedback", "format", "claim_holds", *repo_change.produces()),
            notes="refuse a missing or empty folder or a file that is not text; scan for the pattern",
        ))
        graph.add(nn.Node(
            "found", "gate", evaluator=f"{OPS}:found", max_iterations=1,
            notes="no line matches: the honest empty result, no model call",
        ))
        graph.add(nn.Node(
            "honest", "op", call=f"{OPS}:honest",
            writes=("result.json",), produces=("claim_verdict",),
            notes="nothing in the folder matches: an empty report, checked, not invented",
        ))
        graph.add(nn.Node(
            "emit", "agent",
            prompt_template=(
                "Answer this about each line listed in `matches.json` in the run directory: "
                "{{question}}\n"
                "Write `report.json` at the folder's root as {{format}}, with one finding for "
                "every line listed there. Each quote is that whole line, copied exactly. Read "
                "the files around those lines; do not guess. Every quote is checked against "
                "its file, and a listed line no finding quotes sends the report back. Change "
                "no other file.\n\n"
                "## What the last check said\n{{feedback}}\n\n"
                "{{emit_scope}}\n\n"
                "Write the block into emit.txt and return a one-line message.\n"
            ),
            reads=("feedback.txt", "study.md", "matches.json"),
            writes=("emit.txt",),
            produces=("emit",),
            route={"max_completion_tokens": 16000},
            notes="write report.json as a block in emit.txt",
        ))
        graph.add(repo_change.materialise_node())
        graph.add(nn.Node(
            "judge", "gate", evaluator=f"{OPS}:judge",
            reads=("matches.json",),
            knobs=("attempts",),
            writes=("feedback.txt", "verdict.json"),
            produces=("feedback", "verdict", "claim_verdict"),
            max_iterations=6,
            notes="report.json is the only change; every match covered; every quote a whole line",
        ))
        graph.add(nn.Node(
            "report", "op", call=f"{OPS}:report",
            writes=("result.json",),
            produces=("result",),
            notes="hand the report back as result/files/report.json",
        ))
        graph.connect("prepare", "found")
        graph.connect("found", "emit", condition="proceed")
        graph.connect("found", "honest", condition="honest")
        graph.connect("emit", "materialise")
        graph.connect("materialise", "judge")
        graph.connect("judge", "emit", condition="reloop")
        graph.connect("judge", "report", condition="proceed")
        return graph

    def score(self, run: nn.RunResult) -> float:
        """1 for a checked report with findings; 0 for the honest "nothing matches"."""
        return 1.0 if run.facts.get("claim_verdict") == "reported" else 0.0
