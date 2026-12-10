"""V22: the plan gate checks the plan's inputs against the samples the brief names
(`create_ops.declare_sampled_inputs`, `create_ops.plan_input_problems`).

c2_rc4_1210_0550 (create bench, 2026-12-10): the plan gave the sample repo to a ``target``
knob in its ``samples`` but left ``target`` out of ``inputs``, and its other input's sample
was not one the brief names, so adoption dropped it. The smoke ran with both inputs empty
and builds 2-4 failed; no build could fix it, as the builder never changes ``brief.json``.

Code settles what the plan already says (an input it samples and declares a knob for);
what code cannot settle sends the plan back whole; a path the brief names that the plan
never references is only advice. Every brief and plan here is made up.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import c46_cases
from refactory_dsh import create_ops


@pytest.fixture
def acme(tmp_path: Path) -> Path:
    """A made-up project: a folder of invoices, a price list, and paths that are not
    samples (an output folder, a guide, a linter, a mode to copy, a package)."""
    root = tmp_path / "acme"
    for folder in ("invoices", "out/totals", "docs", "opt/lint/bin", "modes/old_totals",
                   "proj/packages/totals/modes"):
        (root / folder).mkdir(parents=True)
    (root / "invoices" / "jan.pdf").write_text("invoice")
    (root / "prices.csv").write_text("sku,price\n")
    (root / "docs" / "style.md").write_text("guide")
    return root


def _brief(root: Path, extra: str = "", **fields) -> dict:
    text = (f"a tool that totals a folder of invoices against a price list. the sample "
            f"folder is {root}/invoices and the price list is {root}/prices.csv. {extra}")
    return {"name": "totals", "brief": text, **fields}


def _plan(inputs: list[str], samples: dict[str, str], knobs: dict[str, object] | None = None,
          **extra) -> str:
    knobs = knobs if knobs is not None else {name: "" for name in inputs}
    return json.dumps({"chosen": "a", "inputs": inputs, "samples": samples,
                       "knobs": [{"name": name, "kind": "str" if isinstance(default, str)
                                  else "int", "default": default}
                                 for name, default in knobs.items()], **extra})


def _check(raw: str, brief: dict, root: Path, **kw) -> tuple[list[str], list[str]]:
    return create_ops.plan_input_problems(raw, brief, project=root, **kw)


# ── (1) what code can settle: an input the plan samples and has a knob for ───────────


def test_a_knob_the_plan_samples_but_did_not_declare_is_declared_in_code(acme):
    raw = _plan(["prices"], {"prices": f"{acme}/prices.csv", "folder": f"{acme}/invoices"},
                {"prices": "", "folder": ""})
    fixed, notes = create_ops.declare_sampled_inputs(raw, _brief(acme), project=acme)
    assert json.loads(fixed)["inputs"] == ["prices", "folder"]
    assert notes == [f"`folder` added to the plan's inputs: the plan gives it the brief's "
                     f"sample {acme}/invoices and declares a knob for it"]
    assert _check(fixed, _brief(acme), acme) == ([], [])


@pytest.mark.parametrize("why, samples, knobs, fields", [
    ("no knob takes it", {"prices": "P", "inbox": "F"}, {"prices": ""}, {}),
    ("the brief does not name the value", {"prices": "P", "folder": "/elsewhere/inv"},
     {"prices": "", "folder": ""}, {}),
    ("the person gave the inputs", {"prices": "P", "folder": "F"}, {"prices": "", "folder": ""},
     {"requires_input_source": "--input"}),
])
def test_nothing_is_declared_when_the_plan_does_not_say_it(acme, why, samples, knobs, fields):
    samples = {k: v.replace("P", f"{acme}/prices.csv").replace("F", f"{acme}/invoices")
               if v in ("P", "F") else v for k, v in samples.items()}
    raw = _plan(["prices"], samples, knobs)
    assert create_ops.declare_sampled_inputs(raw, _brief(acme, **fields), project=acme) == (raw, [])


def test_a_sample_kept_only_by_its_parent_or_already_taken_is_not_declared(acme):
    """lidar_pf_1207_1715's shape, made up: the brief names the sample folder; an input takes
    its ``invoices/``; an optional ground-truth file beside it is sampled under a knob but
    is no input. And a second knob sampling what an input already takes is no input."""
    text = f"the sample is in {acme}: invoices/ has the bills and prices.csv the prices."
    raw = _plan(["folder"], {"folder": f"{acme}/invoices", "truth": f"{acme}/prices.csv"},
                {"folder": "", "truth": ""})
    assert create_ops.declare_sampled_inputs(raw, {"name": "n", "brief": text},
                                             project=acme) == (raw, [])
    twice = _plan(["folder"], {"folder": f"{acme}/invoices", "inbox": f"{acme}/invoices",
                               "prices": f"{acme}/prices.csv"},
                  {"folder": "", "inbox": "", "prices": ""})
    fixed, _ = create_ops.declare_sampled_inputs(twice, _brief(acme), project=acme)
    assert json.loads(fixed)["inputs"] == ["folder", "prices"]
    # Two knobs sampling one untaken path: the first becomes its input, not both.
    none_yet = _plan([], {"folder": f"{acme}/invoices", "inbox": f"{acme}/invoices"},
                     {"folder": "", "inbox": ""})
    fixed, _ = create_ops.declare_sampled_inputs(none_yet, _brief(acme), project=acme)
    assert json.loads(fixed)["inputs"] == ["folder"]


# ── (3) an input the plan declares must end with a value ─────────────────────────────


def test_an_input_left_without_a_value_is_sent_back_offered_or_not(acme):
    """With a sample the brief does not name, and with no sample at all (a re-plan that
    drops the sample must not hide the empty input)."""
    brief = {"name": "n", "brief": "a tool that fixes the tax rounding in our invoices"}
    offered, _ = _check(_plan(["target"], {"target": "./examples/bills"}), brief, acme)
    dropped, _ = _check(_plan(["target"], {}), brief, acme)
    assert offered == [
        "The plan declares the input `target` but gives it no sample from the brief and no "
        "default (its sample './examples/bills' is not written that way in the brief, so it "
        "was not used), so the mode's test runs would start with `target` empty. Give "
        "`target` the value the brief names for it, copied exactly as the brief writes it, "
        "give it a default, or stop declaring it as an input."]
    assert dropped == [
        "The plan declares the input `target` but gives it no sample from the brief and no "
        "default, so the mode's test runs would start with `target` empty. Give `target` the "
        "value the brief names for it, copied exactly as the brief writes it, give it a "
        "default, or stop declaring it as an input."]


def test_an_input_with_a_value_passes(acme):
    """Its sample named in the brief, under a path the brief names, a default of its own,
    or the person's --sample for it."""
    both = {"folder": f"{acme}/invoices", "prices": f"{acme}/prices.csv"}
    assert _check(_plan(["folder", "prices"], both), _brief(acme), acme) == ([], [])
    under = {"folder": f"{acme}/invoices/2026", "prices": f"{acme}/prices.csv"}
    assert _check(_plan(["folder", "prices"], under), _brief(acme), acme) == ([], [])
    one = {"folder": f"{acme}/invoices", "prices": f"{acme}/prices.csv"}
    defaulted = _plan(["folder", "prices", "currency"], one,
                      {"folder": "", "prices": "", "currency": "EUR"})
    assert _check(defaulted, _brief(acme), acme) == ([], [])
    given = _plan(["folder", "prices", "currency"], one)
    assert _check(given, _brief(acme), acme)[0]
    assert _check(given, _brief(acme), acme, given={"currency": "EUR"}) == ([], [])


# ── (2) a named path: binding when the plan references it, else advice ───────────────


def test_a_named_path_the_plan_mentions_but_no_input_takes_is_sent_back(acme):
    raw = _plan(["folder"], {"folder": f"{acme}/invoices"},
                nodes=[{"id": "load", "notes": f"read prices from {acme}/prices.csv"}])
    problems, advisories = _check(raw, _brief(acme), acme)
    assert problems == [f"The brief names {acme}/prices.csv and the plan mentions it, but none "
                        "of the plan's inputs takes it, so the mode's test runs would not use "
                        f"it. Declare an input for it, with {acme}/prices.csv as that input's "
                        "sample."]
    assert advisories == []


def test_a_mention_in_the_samples_or_in_another_spelling_counts(acme):
    """The plan samples the path under a name no knob declares (so code cannot declare it),
    or holds the brief's ``./`` path in its absolute form (a knob's default): both are the
    plan's own."""
    raw = _plan(["folder"], {"folder": f"{acme}/invoices", "pricelist": f"{acme}/prices.csv"})
    assert _check(raw, _brief(acme), acme)[0][0].startswith(f"The brief names {acme}/prices.csv")
    text = "the invoices are in ./invoices and the prices in ./prices.csv."
    raw = _plan(["folder"], {"folder": "./invoices"},
                {"folder": "", "price_list": f"{acme}/prices.csv"})
    problems, advisories = _check(raw, {"name": "n", "brief": text}, acme)
    assert [p[:32] for p in problems] == ["The brief names ./prices.csv and"]
    assert advisories == []


def test_a_named_path_the_plan_never_mentions_is_only_advice(acme):
    problems, advisories = _check(_plan(["folder"], {"folder": f"{acme}/invoices"}),
                                  _brief(acme), acme)
    assert problems == []
    assert advisories == [f"The brief names {acme}/prices.csv, which none of the plan's inputs "
                          "takes. If the tool should run on it, declare an input for it with "
                          "that path as its sample."]


@pytest.mark.parametrize("extra", [
    "write the totals into {r}/out/totals when done.",
    "follow our style guide at {r}/docs/style.md.",
    "see [the guide]({r}/docs/style.md).",
    "lint with {r}/opt/lint/bin before finishing.",
    "run it like:\n```\npython {r}/opt/lint/bin --fix\n```",
    "model it on the existing mode in {r}/modes/old_totals.",
])
def test_a_path_that_is_no_sample_never_sends_the_plan_back(acme, extra):
    """The reviewer's ordinary briefs: an output folder, a guide, a markdown link, a tool, a
    command in a code block, a mode to model it on. The plan takes both samples."""
    both = {"folder": f"{acme}/invoices", "prices": f"{acme}/prices.csv"}
    problems, advisories = _check(_plan(["folder", "prices"], both),
                                  _brief(acme, extra.format(r=acme)), acme)
    assert problems == []
    assert len(advisories) == 1


def test_an_edit_brief_naming_its_package_is_only_advice(acme):
    brief = {"name": "n", "extends": "totals", "brief": "in ./packages/totals/modes change "
             "the rounding rule; it should round half up."}
    problems, advisories = _check(_plan([], {}), brief, acme / "proj")
    assert problems == [] and len(advisories) == 1


def test_a_sample_above_or_below_the_named_path_takes_it(acme):
    """The brief names a file inside the sample folder (and the plan mentions it): the
    folder input takes it. The brief names the folder, the input takes a file in it."""
    text = f"the sample folder is {acme}/invoices; the first invoice is {acme}/invoices/jan.pdf."
    raw = _plan(["folder"], {"folder": f"{acme}/invoices"},
                nodes=[{"id": "load", "notes": f"start from {acme}/invoices/jan.pdf"}])
    assert _check(raw, {"name": "n", "brief": text}, acme) == ([], [])
    inside = _plan(["invoice"], {"invoice": f"{acme}/invoices/jan.pdf"})
    assert _check(inside, {"name": "n", "brief": text}, acme) == ([], [])


def test_inputs_from_the_command_line_are_never_checked(acme):
    raw = _plan([], {}, nodes=[{"id": "load", "notes": f"{acme}/prices.csv"}])
    assert _check(raw, _brief(acme, requires_input_source="--input"), acme) == ([], [])
    assert _check(raw, _brief(acme), acme) != ([], [])


def test_the_words_are_plain():
    """The card says what is missing and what to declare: no rule code, no field names."""
    brief = {"name": "n", "brief": "x"}
    problems, _ = create_ops.plan_input_problems(_plan(["target"], {}), brief, project=Path("/"))
    assert problems and not any("V22" in p or "[" in p or "`samples`" in p for p in problems)


# ── which paths count ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("text", [
    "write it to /tmp alone",                      # one part only
    "use /usr/bin/python3 to run it",             # the system's
    "the old helpers are in billing/old_api.py",    # bare relative
    "see https://example.com/a/b for the spec",    # a URL
    "the report is in /no/such/place/notes.txt",      # does not exist
])
def test_paths_that_are_not_paths_here_are_not_counted(tmp_path, text):
    assert create_ops.brief_sample_paths(text, tmp_path) == []


def test_a_path_the_brief_does_not_name_whole_is_not_counted(acme):
    """Adoption keeps only a sample the brief names whole (`_named_in`), so a path inside a
    longer token could never be taken."""
    assert create_ops.brief_sample_paths(f"notes at {acme}/invoices#top", acme) == []
    assert create_ops.brief_sample_paths(f"at {acme}/invoices#top or {acme}/invoices.",
                                         acme) == [f"{acme}/invoices"]


def test_a_relative_path_resolves_against_the_project(acme):
    text = "the sample is ./invoices/jan.pdf."
    assert create_ops.brief_sample_paths(text, acme) == ["./invoices/jan.pdf"]
    taken = _plan(["invoice"], {"invoice": "./invoices/jan.pdf"})
    assert _check(taken, {"name": "n", "brief": text}, acme) == ([], [])


# ── at the gate ───────────────────────────────────────────────────────────────────────


def _gate_ctx(where: Path, raw: str, brief: dict):
    from refactory_dsh.nn import RunContext

    ctx = RunContext(where, knobs={}, facts={"name": "n", "requires_input": ""}, task={})
    ctx.write_json("brief.json", brief)
    ctx.write_text("strategy.json", raw)
    return ctx


def _on_graph(raw: str, *, fixed: bool = True) -> str:
    """A plan's inputs, samples and input knobs on c46's d2_m3 graph (clean when ``fixed``,
    else one V15 gap a repair fixes); the input knobs are read by its start node."""
    payload = json.loads(c46_cases.strategy("d2_m3", fixed=fixed))
    plan = json.loads(raw)
    payload.update(inputs=plan["inputs"], samples=plan["samples"])
    start = next(node for node in payload["nodes"] if node["id"] == payload["start"])
    for knob in plan["knobs"]:
        payload["knobs"].append(knob)
        start.setdefault("knobs", []).append(knob["name"])
    return json.dumps(payload)


@pytest.fixture
def gate(acme, monkeypatch):
    monkeypatch.setattr(create_ops, "project_for_nodes", lambda: acme)
    return acme


def test_a_forgotten_input_is_declared_at_the_gate_with_no_replan(gate, tmp_path):
    """d1_m7C's and c2_rc4's ``target``, made up: settled in code, the plan goes on."""
    raw = _on_graph(_plan(["prices"], {"prices": f"{gate}/prices.csv",
                                       "folder": f"{gate}/invoices"}, {"prices": "", "folder": ""}))
    ctx = _gate_ctx(tmp_path / "run", raw, _brief(gate))
    assert create_ops.review_design(ctx) == "proceed"
    assert "design_attempts_used" not in ctx.facts
    assert json.loads(ctx.read_text("strategy.json"))["inputs"] == ["prices", "folder"]
    assert ctx.read_json("brief.json")["samples"] == {"prices": f"{gate}/prices.csv",
                                                      "folder": f"{gate}/invoices"}
    assert "`folder` added to the plan's inputs" in ctx.facts["strategy_review_advisory"]


def test_what_code_cannot_settle_sends_the_plan_back_whole(gate, tmp_path):
    """c2_rc4's shape, made up: ``folder`` is declared in code; ``currency``'s sample is not
    one the brief names, so the plan goes back for a re-plan, never a repair, even beside a
    V15 gap a repair alone would fix."""
    plan = _plan(["currency"], {"currency": "EUR-old", "folder": f"{gate}/invoices",
                                "prices": f"{gate}/prices.csv"},
                 {"currency": "", "folder": "", "prices": ""})
    for fixed in (True, False):
        ctx = _gate_ctx(tmp_path / f"run{fixed}", _on_graph(plan, fixed=fixed), _brief(gate))
        assert create_ops.review_design(ctx) == "reloop"
        assert "strategy_repairs_used" not in ctx.facts
        assert ctx.facts["design_attempts_used"] == 1
        review = ctx.facts["design_review"]
        assert "The plan declares the input `currency` but gives it no sample" in review
        assert json.loads(ctx.read_text("strategy.json"))["inputs"] == [
            "currency", "folder", "prices"]


def test_advice_alone_never_sends_the_plan_back(gate, tmp_path):
    raw = _on_graph(_plan(["folder"], {"folder": f"{gate}/invoices"}))
    ctx = _gate_ctx(tmp_path / "run", raw, _brief(gate))
    assert create_ops.review_design(ctx) == "proceed"
    assert f"The brief names {gate}/prices.csv" in ctx.facts["strategy_review_advisory"]


def test_v22_is_not_a_graph_validator_rule():
    from refactory_dsh.nn.validate import RULES

    assert create_ops.PLAN_INPUTS_RULE == "V22"
    assert create_ops.PLAN_INPUTS_RULE not in RULES
