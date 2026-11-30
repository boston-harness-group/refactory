"""``blocking_findings`` counts live BLOCKING markers, not quoted mentions of them.

A reviewer that cites an earlier round's finding in a blockquote, inline code or a
fenced block is not raising it again; a marker in its own text, however it is
formatted, is a finding.
"""
from __future__ import annotations

from textwrap import dedent

from refactory_dsh.create_ops import blocking_findings


def test_real_blocking_finding():
    text = "## Review\nBLOCKING: the widget crashes on empty input\n"
    assert blocking_findings(text) == ["the widget crashes on empty input"]


def test_blockquoted_blocking_is_skipped():
    text = dedent("""\
        ## Overwatch
        The earlier round noted:
        > BLOCKING: the widget crashes on empty input
        This was fixed in round 2.
        VERDICT: PASS
    """)
    assert blocking_findings(text) == []


def test_inline_code_blocking_is_skipped():
    text = dedent("""\
        ## Overwatch
        The validation.txt file carried `BLOCKING: old finding` from round 1.
        This has been resolved.
        VERDICT: PASS
    """)
    assert blocking_findings(text) == []


def test_fenced_code_blocking_is_skipped():
    text = dedent("""\
        ## Review
        Previous output:
        ```
        BLOCKING: old issue
        ```
        Current status: all clear.
        VERDICT: PASS
    """)
    assert blocking_findings(text) == []
    tilde = dedent("""\
        ~~~
        BLOCKING: <path>: <description>
        ~~~
        BLOCKING: a.py: a real finding
    """)
    assert blocking_findings(tilde) == ["a.py: a real finding"]


def test_blocking_none_is_not_a_finding():
    text = "BLOCKING: none\nVERDICT: PASS\n"
    assert blocking_findings(text) == []


def test_real_finding_among_quoted():
    text = dedent("""\
        ## Review
        Previous round noted:
        > BLOCKING: old issue from round 1
        Current findings:
        BLOCKING: new widget crash on large input
        VERDICT: FAIL
    """)
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "new widget crash" in findings[0]


def test_code_formatted_marker_with_separator_is_caught():
    """`BLOCKING:` followed by finding text is a real marker."""
    text = "`BLOCKING:` the CLI crashes on an empty file\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_bold_code_formatted_marker_is_caught():
    """**`BLOCKING:`** followed by finding text is a real marker."""
    text = "**`BLOCKING:`** the CLI crashes on an empty file\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_bare_code_mention_without_separator_is_skipped():
    """`BLOCKING` without a separator is a prose mention, not a marker."""
    text = "`BLOCKING` finding. The stale reference does not change the substance.\n"
    assert blocking_findings(text) == []


def test_code_quoted_full_finding_is_skipped():
    """A full old finding inside backticks is a quotation, not live."""
    text = "The earlier review said `BLOCKING: widget crashes on empty input` but this was fixed.\n"
    assert blocking_findings(text) == []


def test_code_marker_separator_after_span_is_caught():
    """`BLOCKING`: with the separator outside the backticks is a marker."""
    text = "`BLOCKING`: the CLI crashes on an empty file\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_bold_code_marker_separator_after_span_is_caught():
    """**`BLOCKING`** — with separator after bold+code is a marker."""
    text = "**`BLOCKING`** — the CLI crashes on an empty file\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


# --- b13a: bare-space / separator case-sensitivity tests ---


def test_b8_category_line_blocking_finding_is_not_a_finding():
    """b8's review listed tests by category; 'Blocking finding:' is not a finding."""
    text = "- Blocking finding: `test_design_review_gate_reloops_on_blocking_finding`\n"
    assert blocking_findings(text) == []


def test_b8_category_line_missing_verdict_is_not_a_finding():
    """b8's '- Missing verdict: ...' does not start with BLOCKING at all."""
    text = "- Missing verdict: `test_qa_gate_fails_when_verdict_missing`\n"
    assert blocking_findings(text) == []


def test_bold_blocking_colon_is_a_finding():
    """**Blocking:** with a separator is still case-insensitive."""
    text = "**Blocking:** the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_uppercase_blocking_bare_space_is_a_finding():
    """Uppercase BLOCKING followed by bare space is a finding."""
    text = "BLOCKING the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_lowercase_blocking_bare_space_is_not_a_finding():
    """Title-case 'Blocking' followed by bare space is NOT a finding."""
    text = "Blocking the CLI crashes\n"
    assert blocking_findings(text) == []


def test_mixed_case_blocking_bare_space_is_not_a_finding():
    """Mixed-case 'BLOcking' followed by bare space is NOT a finding."""
    text = "BLOcking the CLI crashes\n"
    assert blocking_findings(text) == []


def test_separator_colon_case_insensitive():
    """Colon separator remains case-insensitive."""
    text = "Blocking: the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_separator_em_dash_case_insensitive():
    """Em-dash separator remains case-insensitive."""
    text = "blocking\u2014 the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_separator_en_dash_case_insensitive():
    """En-dash separator remains case-insensitive."""
    text = "blocking\u2013 the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_separator_hyphen_case_insensitive():
    """Hyphen separator remains case-insensitive."""
    text = "blocking- the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_quoted_lowercase_blocking_colon_not_counted():
    """Lowercase `blocking: ...` inside backticks is stripped as a mention."""
    text = "The earlier review said `blocking: widget crashes` but this was fixed.\n"
    assert blocking_findings(text) == []


def test_bold_blocking_no_separator_is_not_a_finding():
    """**Blocking** without a separator is the same false positive as b8's line."""
    text = "**Blocking** finding: `x`\n"
    assert blocking_findings(text) == []


def test_bold_uppercase_blocking_no_separator_is_a_finding():
    """**BLOCKING** without a separator is a finding (uppercase required)."""
    text = "**BLOCKING** the CLI crashes\n"
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert "the CLI crashes" in findings[0]


def test_overwatch_quoted_blocking_example_is_not_a_finding():
    """A code span quoting a test input that contains BLOCKING is not a finding."""
    text = "- `- **BLOCKING** x` tested in existing `test_create.py` via `test_a_bolded_blocking_finding_is_not_invisible_to_the_qa_gate` \u2713\n"
    assert blocking_findings(text) == []


def test_reviews_quoting_markers_are_not_findings():
    """b13a's own code review quoted the inputs it checked, some in double-backtick spans."""
    text = (
        "- `` `- **BLOCKING** x` `` \u2192 stripped (the `-` and space are non-decoration"
        " chars before BLOCKING) \u2713\n"
        "- `` `BLOCKING` `` \u2192 kept (no non-decoration char before BLOCKING) \u2713\n"
        "- `` `BLOCKING:` `` \u2192 kept (`:` appears after BLOCKING) \u2713\n"
        "- `` `**BLOCKING**` `` \u2192 kept (only `*` chars before BLOCKING) \u2713\n"
        "- `BLOCKING the CLI crashes` was the old marker\n"
        "- `**BLOCKING** x` is counted\n"
    )
    assert blocking_findings(text) == []


# ── prompt and pipeline tests ──────────────────────────────────────────────


def test_reviewer_prompts_ask_for_structured_blocking_format():
    """Every post-build reviewer prompt contains the structured BLOCKING: <path>: form."""
    from refactory_dsh.create import CreateMode
    from refactory_dsh.create_ops import MARKER_RULE
    from refactory_dsh.design import DesignMode

    create_graph = CreateMode().build()
    # Create's overwatch is design's judge since create moved onto design's loop: it writes
    # a JSON verdict (refactory_dsh.judges), so only its reviewers carry the format.
    for node_id in ("health_checker", "code_reviewer", "qa_director"):
        prompt = create_graph.nodes[node_id].prompt_template
        # MARKER_RULE quotes the form too, so look for the site's own sentence.
        assert "BLOCKING: <path>:" in prompt.replace(MARKER_RULE, ""), (
            f"CreateMode {node_id} prompt missing structured BLOCKING format"
        )
        assert "file the builder must change" in prompt, (
            f"CreateMode {node_id} prompt missing 'file the builder must change' distinction"
        )

    design_graph = DesignMode().build()
    # Design mode has no design reviewer: nothing reviews the design before the person.
    assert "design_review" not in design_graph.nodes
    # Its overwatch is a judge that writes a JSON verdict (refactory_dsh.judges), so only
    # its reviewers carry the format.
    for node_id in ("health_checker", "code_reviewer", "qa_director"):
        prompt = design_graph.nodes[node_id].prompt_template
        # MARKER_RULE quotes the form too, so look for the site's own sentence.
        assert "BLOCKING: <path>:" in prompt.replace(MARKER_RULE, ""), (
            f"DesignMode {node_id} prompt missing structured BLOCKING format"
        )
        assert "file the builder must change" in prompt, (
            f"DesignMode {node_id} prompt missing 'file the builder must change' distinction"
        )


def test_a_structured_finding_keeps_its_path_prefix():
    """The b24ar finding: ``BLOCKING: design.md: ...`` parses to the finding with its
    path still at the front, where the reviewer put it."""
    text = ("BLOCKING: design.md: All 21 site markers in design.md are wrapped "
            "in backticks instead of plain text\n")
    findings = blocking_findings(text)
    assert len(findings) == 1
    assert findings[0].startswith("design.md:")
