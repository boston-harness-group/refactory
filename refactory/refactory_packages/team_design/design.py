"""``team_design/design``: design, with a team building the first attempt from a brief and
a grader the person approves (akashgit/refactory#15).

The mode is design (``refactory_dsh.design.DesignMode``), its graph changed in three places
and nowhere else, so its front end, its gates, its build loop after the first attempt and
its delivery are design's:

- **The team's files, approved with the design.** The design step (``front_end
  .DESIGN_STEP``), the last step before the strategy gate on every path to it (the
  strategy's, a refine's and a document-only change's), also writes the team's brief
  (``team/brief.md``) and its grader (``team/grader.json``: ``{"command", "rubric"}``, the
  names the ``team_build`` op reads, ``ops.BRIEF`` and ``ops.GRADER``). Both are among the
  strategy gate's reads, so a verdict is bound to their hash as to the design's
  (``steering.Ledger.review``): a file changed after the person answered asks again.
  ``show_team`` (``gate_ops.py``) puts both on the gate's card, as the op will read them.
- **The first attempt is the team's.** ``route_build`` (``gate_ops.py``) sends the first
  arrival at the builder to the ``team_build`` op (``ops.py``), which writes the winner's
  change into ``emit.txt`` as the builder would, for ``materialise``; every later arrival
  -- a send-back, a fix-up -- goes to design's builder, ``emit``, as in design.
- **The team's knobs**, which only the op reads (``build()`` is the same graph whatever
  their values): ``team_agents``, ``team_builds``, ``team_time_s``, ``team_grade_s`` (the
  wall of one grading, where design's ``check_timeout_s`` is an inactivity limit) and
  ``team_seed``. The op's node declares none of design's, so lowering gives it the default
  timeout of an op (``lowering.DEFAULT_COMMAND_TIMEOUT_S``), which the op's envelope stays
  under.

A person runs it as design with the mode named: ``refactory design "<brief>" --check
"<command>" --mode team_design/design`` (``cli.py``), with design's flags.
"""

from __future__ import annotations

from dataclasses import replace

from refactory_dsh.design import DesignMode
from refactory_dsh.front_end import APPROVAL, DESIGN_STEP
from refactory_dsh.nn import Edge, Graph, Knob, Node

from refactory_packages.team.scheduler import MAX_AGENTS
from refactory_packages.team_design import ops

GATE_OPS = "refactory_packages.team_design.gate_ops"
#: The node that puts the team's files on the strategy gate's card.
SHOW = "show_team"
#: The gate that sends the first attempt to the team and every later one to the builder.
ROUTE = "route_build"
#: The team's node.
TEAM = "team_build"
#: The builder, design's.
BUILDER = "emit"

#: What the design step is also asked for: the team's two files.
TEAM_FILES = (
    "\n\n## The team's brief and grader\n"
    "A team of agents builds the first attempt, from two files you write beside the design; "
    "the person approves them with it.\n"
    f"- `{ops.BRIEF}`: what the team builds, in a few short paragraphs: the brief, the "
    "decisions of the design a builder needs and what is out of scope. The builders read "
    "it and the code, never design.md.\n"
    f"- `{ops.GRADER}`: `{{\"command\": \"...\", \"rubric\": \"...\", \"tests\": [...]}}`. "
    "`command` grades a build: a shell command run from the repository's root in a clone of "
    "the build, with no network, whose tests' pass fraction is the build's score; it runs "
    "the tests the brief needs (the check, `{{check}}`, unless that cannot grade a build). "
    "`tests`, optional, lists the repository's test files and folders, from its root: every "
    "build is graded with the repository's own versions of them, so they must exist now "
    "(without it, files named like tests are). `rubric`, optional, is how a judge ranks "
    "builds whose tests tie: what a better build does that the tests cannot show. The "
    "builders never see the rubric.\n"
)


class TeamDesignMode(DesignMode):
    """Design, with the first attempt built by a team (see the module docstring)."""

    description = ("design, emit and check a software artifact from a brief, with a team "
                   "building the first attempt from a brief and a grader the person approves")

    @classmethod
    def declare(cls) -> dict[str, Knob]:
        return {
            **super().declare(),
            "team_agents": Knob(ops.KNOBS["team_agents"], "int", lo=1, hi=MAX_AGENTS,
                                description="how many agents of the team work at once"),
            "team_builds": Knob(ops.KNOBS["team_builds"], "int", lo=1, hi=100,
                                description="the most builds the team's grader scores"),
            "team_time_s": Knob(ops.KNOBS["team_time_s"], "int", lo=60, hi=3600,
                                description="the team's time envelope, in seconds; never "
                                            "more than its op's timeout allows"),
            "team_grade_s": Knob(ops.KNOBS["team_grade_s"], "int", lo=10, hi=1800,
                                 description="the most one grading runs, in seconds: the "
                                             "test command on one candidate, ended at this "
                                             "wall whatever it prints"),
            "team_seed": Knob(ops.KNOBS["team_seed"], "int", lo=0, hi=2**31 - 1,
                              description="the seed of the team's draws"),
        }

    def build(self) -> Graph:
        graph = super().build()
        design = graph.nodes[DESIGN_STEP]
        graph.nodes[DESIGN_STEP] = replace(
            design, prompt_template=design.prompt_template + TEAM_FILES,
            writes=(*design.writes, ops.BRIEF, ops.GRADER))
        gate = graph.nodes[APPROVAL]
        graph.nodes[APPROVAL] = replace(
            gate, reads=(*gate.reads, ops.BRIEF, ops.GRADER),
            notes=gate.notes.replace("{{design_card}}\n\n",
                                     "{{design_card}}\n\n{{team_card}}\n\n", 1))
        graph.add(Node(
            SHOW, "op", call=f"{GATE_OPS}:show_team",
            reads=("brief.json", "design.md", ops.BRIEF, ops.GRADER), produces=("team_card",),
            notes="put the team's brief and grader on the strategy gate's card, as the team "
                  "will read them",
        ))
        graph.add(Node(
            ROUTE, "gate", evaluator=f"{GATE_OPS}:route_build",
            notes="send the first attempt to the team and every later one to the builder",
        ))
        graph.add(Node(
            TEAM, "op", call=f"{ops.__name__}:team_build",
            reads=ops.READS, writes=ops.WRITES, produces=ops.PRODUCES,
            knobs=tuple(ops.KNOBS),
            notes="a team of agents builds the first attempt, each build sealed in a clone of "
                  "its own, graded by the approved test command and judge; the winner's "
                  "change is the emission",
        ))
        # The strategy gate is reached through the card; the builder through the route.
        graph.edges = [
            Edge(e.source, SHOW, e.condition) if e.target == APPROVAL
            else Edge(e.source, ROUTE, e.condition)
            if e.target == BUILDER and e.source != "prepare_check" else e
            for e in graph.edges]
        graph.connect(SHOW, APPROVAL)
        graph.connect(ROUTE, TEAM, condition="team")
        graph.connect(ROUTE, BUILDER, condition="proceed")
        graph.connect(TEAM, "materialise")
        return graph
