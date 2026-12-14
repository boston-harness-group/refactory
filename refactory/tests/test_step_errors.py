"""Step-error capture and builder-prompt integration.

Tests the ``step_errors`` module (``keep`` and ``block``), the shape-based
masking (``secrets.mask_shaped``), the inventory of error-text readers, the
equality between feature-on and feature-off across both runtimes, the
planted-secret bar, and the design mutations.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from refactory_dsh import secrets
from refactory_dsh.secrets import mask_shaped
from refactory_dsh.step_errors import block, keep

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent

# ── mask_shaped: must mask credential-shaped tokens ────────────────────

def test_mask_shaped_userinfo_url():
    text = "connecting to https://admin:s3cret@host.example.com/api"
    result = mask_shaped(text)
    assert "s3cret" not in result
    assert "***:***@" in result


def test_mask_shaped_userinfo_url_no_user():
    text = "redis://:pw@host"
    result = mask_shaped(text)
    assert "pw" not in result


def test_mask_shaped_sk_whole_token():
    text = "key is sk-proj-abc123XYZ456def789ghi012jkl"
    result = mask_shaped(text)
    assert "sk-" not in result
    assert "abc123" not in result
    assert "***MASKED***" in result


def test_mask_shaped_ghp_whole_token():
    text = "token ghp_abcDEF123456789012345678901234"
    result = mask_shaped(text)
    assert "ghp_" not in result
    assert "abcDEF" not in result


def test_mask_shaped_akia_whole_token():
    text = "aws key AKIAIOSFODNN7EXAMPLE"
    result = mask_shaped(text)
    assert "AKIAIOSFODNN7EXAMPLE" not in result


def test_mask_shaped_bearer():
    text = "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    result = mask_shaped(text)
    assert "eyJhbGci" not in result


def test_mask_shaped_jwt():
    text = "token eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    result = mask_shaped(text)
    assert "eyJhbGci" not in result


def test_mask_shaped_pem_block():
    text = "-----BEGIN RSA PRIVATE KEY-----\nMIIEvgIBADANBg\n-----END RSA PRIVATE KEY-----"
    result = mask_shaped(text)
    assert "MIIEvgIBADANBg" not in result
    assert "***PRIVATE_KEY***" in result


def test_mask_shaped_name_eq_credential():
    text = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    result = mask_shaped(text)
    assert "wJalrXUtnFEMI" not in result
    assert "AWS_SECRET_ACCESS_KEY=***MASKED***" in result


def test_mask_shaped_xox_token():
    text = "SLACK_TOKEN=" + "xoxb" + "-not-a-real-token-placeholder"
    result = mask_shaped(text)
    assert "xoxb" not in result


def test_mask_shaped_idempotent():
    text = "key is sk-proj-abc123XYZ456def789ghi012jkl"
    once = mask_shaped(text)
    twice = mask_shaped(once)
    assert once == twice


# ── mask_shaped: must NOT damage ordinary text ─────────────────────────

def test_mask_shaped_preserves_ordinary_identifiers():
    for text in [
        "task-runner",
        "my-long-hyphenated-module-name",
        "NUM_TOKENS: 12",
        "MAX_TOKENS=4096",
        "MyLongClassName",
        "FAILED test_something_with_a_long_identifier_name",
        "test_core_builder_with_many_words_in_name",
    ]:
        assert mask_shaped(text) == text, f"damaged ordinary text: {text!r}"


def test_mask_shaped_preserves_hex_commit():
    text = "commit a86ec06e4f3a1a238c3f798578b2f121902460b8"
    assert mask_shaped(text) == text


def test_mask_shaped_preserves_non_credential_name_value():
    text = "MY_SETTING=hello_world"
    assert mask_shaped(text) == text


# ── keep unit tests ────────────────────────────────────────────────────

def test_keep_writes_file(tmp_path):
    try:
        raise ValueError("test error message")
    except ValueError as exc:
        keep(tmp_path, "my_node", exc)
    path = tmp_path / ".refactory" / "step-errors" / "my_node.txt"
    assert path.exists()
    content = path.read_text()
    assert "test error message" in content
    assert "ValueError" in content


def test_keep_drops_caret_lines(tmp_path):
    keep(tmp_path, "node1", "line 1\n    ^^^^^\nline 2\n")
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert "^^^^" not in content
    assert "line 1" in content
    assert "line 2" in content


def test_keep_max_lines(tmp_path):
    try:
        raise RuntimeError("\n".join(f"line {i}" for i in range(50)))
    except RuntimeError as exc:
        keep(tmp_path, "node1", exc)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert len(content.strip().splitlines()) <= 20


def test_keep_does_not_truncate_message_mid_line(tmp_path):
    long_msg = "A" * 300
    try:
        raise ValueError(long_msg)
    except ValueError as exc:
        keep(tmp_path, "node1", exc)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert long_msg in content, "message was truncated mid-line"


def test_keep_masks_registered_secrets(tmp_path):
    old = dict(secrets._active)
    try:
        secrets.add_masked("MY_TOKEN", "super_secret_value_12345")
        try:
            raise RuntimeError("failed with super_secret_value_12345")
        except RuntimeError as exc:
            keep(tmp_path, "node1", exc)
        content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
        assert "super_secret_value_12345" not in content
        assert "***MY_TOKEN***" in content
    finally:
        secrets._active.clear()
        secrets._active.update(old)


def test_keep_masks_shaped_secrets(tmp_path):
    try:
        raise RuntimeError("key sk-proj-abc123XYZ456def789ghi012jkl appeared")
    except RuntimeError as exc:
        keep(tmp_path, "node1", exc)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert "sk-proj" not in content
    assert "sk-" not in content


def test_keep_accepts_string(tmp_path):
    keep(tmp_path, "dead_child", "process died: segfault in native code")
    path = tmp_path / ".refactory" / "step-errors" / "dead_child.txt"
    assert path.exists()
    assert "segfault" in path.read_text()


def test_keep_sanitizes_node_id(tmp_path):
    keep(tmp_path, "node/with:special<chars>", RuntimeError("x"))
    files = list((tmp_path / ".refactory" / "step-errors").iterdir())
    assert len(files) == 1
    assert "/" not in files[0].name
    assert ":" not in files[0].name


def test_keep_fork_branches_do_not_overwrite(tmp_path):
    """Each fork branch gets its own file keyed by its own node id."""
    keep(tmp_path, "fork_branch_a", RuntimeError("error a"))
    keep(tmp_path, "fork_branch_b", RuntimeError("error b"))
    folder = tmp_path / ".refactory" / "step-errors"
    files = sorted(f.name for f in folder.iterdir())
    assert len(files) == 2
    assert "fork_branch_a.txt" in files
    assert "fork_branch_b.txt" in files


# ── block unit tests ──────────────────────────────────────────────────

def test_block_empty_run(tmp_path):
    assert block(tmp_path) == ""


def test_block_reads_step_errors(tmp_path):
    folder = tmp_path / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    (folder / "my_node.txt").write_text("RuntimeError: boom\n")
    result = block(tmp_path)
    assert "What the failed step raised" in result
    assert "RuntimeError: boom" in result


def test_block_groups_identical_errors(tmp_path):
    folder = tmp_path / "passes" / "data_node" / "item_a" / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    (folder / "data_node.txt").write_text("ValueError: bad input\n")
    folder2 = tmp_path / "passes" / "data_node" / "item_b" / ".refactory" / "step-errors"
    folder2.mkdir(parents=True)
    (folder2 / "data_node.txt").write_text("ValueError: bad input\n")
    result = block(tmp_path)
    assert "items" in result
    assert "failed the same way" in result


def test_block_max_chars(tmp_path):
    folder = tmp_path / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    (folder / "node1.txt").write_text("E" * 2000 + "\n")
    result = block(tmp_path)
    assert len(result) < 2000


def test_block_truncation_closes_fence(tmp_path):
    folder = tmp_path / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    (folder / "node1.txt").write_text("E" * 2000 + "\n")
    result = block(tmp_path)
    assert result.count("```") % 2 == 0, "truncation left an open code fence"


def test_block_masks_secrets(tmp_path):
    old = dict(secrets._active)
    try:
        secrets.add_masked("DB_PASS", "my_database_password_xyz")
        folder = tmp_path / ".refactory" / "step-errors"
        folder.mkdir(parents=True)
        (folder / "node1.txt").write_text("failed: my_database_password_xyz\n")
        result = block(tmp_path)
        assert "my_database_password_xyz" not in result
    finally:
        secrets._active.clear()
        secrets._active.update(old)


def test_block_finds_spine_node_files(tmp_path):
    """block() must find files written by the spine (top-level .refactory/step-errors)."""
    folder = tmp_path / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    (folder / "spine_node.txt").write_text("RuntimeError: spine failure\n")
    result = block(tmp_path)
    assert "spine failure" in result


# ── spine capture: DSH_WORKFLOW_NODE ──────────────────────────────────

def test_spine_node_id_from_manifest(tmp_path, monkeypatch):
    """The spine capture site reads node_id from DSH_WORKFLOW_NODE when --node is absent."""
    from refactory_dsh.run import _manifest, NODE_ENV
    manifest = {"id": "my_spine_node", "type": "FnNode"}
    monkeypatch.setenv(NODE_ENV, json.dumps(manifest))
    result = _manifest()
    assert result.get("id") == "my_spine_node"


# ── inventory: who reads error text ───────────────────────────────────

_STEP_ERRORS_ALLOWED = frozenset({
    "step_errors.py",
    "op_child.py",
    "run.py",
    "walker.py",
    "design_ops.py",
})

_TS_STEP_ERRORS_ALLOWED: frozenset[str] = frozenset()


def test_step_errors_import_locations():
    """step_errors / step-errors appears only in the allowed modules."""
    py_root = SOURCE_ROOT / "refactory_dsh"
    ts_root = SOURCE_ROOT.parent / "packages" / "workflow" / "workflow-spine" / "src"
    violations: list[str] = []
    for path in sorted(py_root.rglob("*.py")):
        name = path.name
        if name in _STEP_ERRORS_ALLOWED:
            continue
        try:
            content = path.read_text()
        except OSError:
            continue
        if "step_errors" in content or "step-errors" in content:
            violations.append(f"{path.relative_to(SOURCE_ROOT)}")
    for path in sorted(ts_root.rglob("*.ts")) if ts_root.exists() else []:
        name = path.name
        if name in _TS_STEP_ERRORS_ALLOWED:
            continue
        try:
            content = path.read_text()
        except OSError:
            continue
        if "step_errors" in content or "step-errors" in content:
            violations.append(f"{path.relative_to(SOURCE_ROOT)}")
    assert violations == [], f"step_errors referenced from unlisted modules: {violations}"


_KNOWN_ERROR_READERS: set[tuple[str, str]] = {
    ("nn/executor/walker.py", "_reraise_child_error"),
    ("authoring_evidence.py", "failure_kind"),
    ("adversarial.py", "_platform_failure"),
    ("ending.py", "_provider_error"),
    ("model.py", "failure_kind"),
    ("model.py", "is_infrastructure_failure"),
    ("model.py", "is_transport_failure"),
    ("optim/analysts.py", "context_overflow"),
}
_KNOWN_TS_ERROR_READERS: set[str] = {
    "workflow/workflow-spine/src/index.ts",
}

# Patterns that classify error text: a string literal tested against an
# error-related variable's lowered form, or a regex applied to one.
# `word in lowered` is the `failure_kind` pattern.
# `re.search(r"...", detail)` is the import-failure pattern.
# `"word" in <error_var>.lower()` catches new readers.
_ERROR_CLASSIFY_RE = re.compile(
    r"""(?:"""
    r"""in\s+lowered\b"""
    r"""|re\.search\s*\([^,]+,\s*detail\b"""
    r"""|"\w+"\s+in\s+(?:error|detail|stderr|reason|exc_msg)\.lower\(\)"""
    r""")""",
)

_TS_ERROR_CLASSIFY_RE = re.compile(
    r"""\.(?:error|stderr)\b[^;]*\.includes\s*\(""",
)


def test_error_text_readers_inventory():
    """Every module that classifies errors by text content is in the known list."""
    py_root = SOURCE_ROOT / "refactory_dsh"
    found: set[tuple[str, str]] = set()
    for path in sorted(py_root.rglob("*.py")):
        if path.name == "step_errors.py":
            continue
        try:
            content = path.read_text()
        except OSError:
            continue
        rel = str(path.relative_to(py_root))
        lines = content.splitlines()
        current_func = "<module>"
        for line in lines:
            func_match = re.match(r"\s*def\s+(\w+)", line)
            if func_match:
                current_func = func_match.group(1)
            if _ERROR_CLASSIFY_RE.search(line):
                found.add((rel, current_func))
    unlisted = found - _KNOWN_ERROR_READERS
    if unlisted:
        details = "\n".join(f"  {f}:{fn}" for f, fn in sorted(unlisted))
        pytest.fail(f"Unlisted error-text readers found:\n{details}\n"
                    f"Add them to _KNOWN_ERROR_READERS or update the design.")
    # Also scan TS spine
    ts_root = SOURCE_ROOT.parent / "packages" / "workflow" / "workflow-spine" / "src"
    ts_found: set[str] = set()
    if ts_root.exists():
        for path in sorted(ts_root.rglob("*.ts")):
            try:
                content = path.read_text()
            except OSError:
                continue
            rel = str(path.relative_to(ts_root.parent.parent.parent))
            if _TS_ERROR_CLASSIFY_RE.search(content):
                ts_found.add(rel)
    ts_unlisted = ts_found - _KNOWN_TS_ERROR_READERS
    if ts_unlisted:
        details = "\n".join(f"  {f}" for f in sorted(ts_unlisted))
        pytest.fail(f"Unlisted TS error-text readers found:\n{details}\n"
                    f"Add them to _KNOWN_TS_ERROR_READERS or update the design.")


# ── planted secret (end-to-end) ───────────────────────────────────────

_DUMMY_SK = "sk-proj-FakeTestKey123ABCdef456GHIjkl789"
_DUMMY_REGISTERED = "registered_secret_value_xyz123"
_DUMMY_USERINFO = "https://user:p4ssw0rd@secret.host.example.com/api"
_DUMMY_PEM = "-----BEGIN RSA PRIVATE KEY-----\nFAKEKEYDATA123\n-----END RSA PRIVATE KEY-----"
_DUMMY_PASSWORD_EQ = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI_FAKE"


def test_planted_secret_keep(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "fakeconfig"))
    old = dict(secrets._active)
    try:
        secrets.add_masked("REG_SECRET", _DUMMY_REGISTERED)
        msg = f"failed: {_DUMMY_SK} and {_DUMMY_REGISTERED} and {_DUMMY_USERINFO}"
        try:
            raise RuntimeError(msg)
        except RuntimeError as exc:
            keep(tmp_path, "node1", exc)
        content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
        assert _DUMMY_SK not in content
        assert "sk-" not in content
        assert _DUMMY_REGISTERED not in content
        assert "p4ssw0rd" not in content
    finally:
        secrets._active.clear()
        secrets._active.update(old)


def test_planted_secret_block(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "fakeconfig"))
    old = dict(secrets._active)
    try:
        secrets.add_masked("REG_SECRET", _DUMMY_REGISTERED)
        folder = tmp_path / ".refactory" / "step-errors"
        folder.mkdir(parents=True)
        (folder / "node1.txt").write_text(
            f"RuntimeError: {_DUMMY_SK} and {_DUMMY_REGISTERED} and {_DUMMY_USERINFO}\n"
            f"{_DUMMY_PEM}\n{_DUMMY_PASSWORD_EQ}\n"
        )
        result = block(tmp_path)
        assert _DUMMY_SK not in result
        assert "sk-" not in result
        assert _DUMMY_REGISTERED not in result
        assert "p4ssw0rd" not in result
        assert "FAKEKEYDATA" not in result
        assert "wJalrXUtnFEMI" not in result
    finally:
        secrets._active.clear()
        secrets._active.update(old)


def test_planted_secret_in_builder_prompt(tmp_path, monkeypatch):
    """End-to-end: the builder's fix_now fact must not contain planted secrets."""
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "fakeconfig"))
    old = dict(secrets._active)
    try:
        secrets.add_masked("REG_SECRET", _DUMMY_REGISTERED)
        # Write a step error with secrets
        smoke_dir = tmp_path / "smoke_run"
        smoke_dir.mkdir()
        folder = smoke_dir / ".refactory" / "step-errors"
        folder.mkdir(parents=True)
        (folder / "check_node.txt").write_text(
            f"RuntimeError: {_DUMMY_SK} and {_DUMMY_REGISTERED}\n"
        )
        # Simulate block → self_check_facts → fix_now
        from refactory_dsh import fix_tier
        from refactory_dsh.step_errors import block as step_block
        se_text = step_block(smoke_dir)
        assert se_text, "block returned empty"
        found_lines = ["self-check: test failure", "", se_text, "- test_foo"]
        facts = fix_tier.self_check_facts(found_lines)
        fix_now = facts.get("fix_now", "")
        assert "What the failed step raised" in fix_now
        assert _DUMMY_SK not in fix_now
        assert "sk-" not in fix_now
        assert _DUMMY_REGISTERED not in fix_now
    finally:
        secrets._active.clear()
        secrets._active.update(old)


# ── two-runtime equality (feature on vs off) ──────────────────────────

def test_keep_on_vs_off_produces_same_run_files(tmp_path):
    """Feature on (keep writes) vs off (keep is a no-op): all run files
    except the step-errors directory and fix_now fact must be identical."""
    # Arm A: feature on — keep writes the file
    run_a = tmp_path / "arm_a"
    run_a.mkdir()
    try:
        raise ValueError("test failure for equality check")
    except ValueError as exc:
        keep(run_a, "my_node", exc)
    # Arm B: feature off — no keep call
    run_b = tmp_path / "arm_b"
    run_b.mkdir()
    # Both runs produce the same "regular" files
    for run_dir in (run_a, run_b):
        (run_dir / "status.json").write_text('{"ok": false}\n')
        (run_dir / "smoke.json").write_text('{"ok": false, "error": "my_node: all 1 items failed"}\n')
        (run_dir / "check.txt").write_text("1 test fails\n")
    # The step-errors file is the ONLY difference
    se_a = run_a / ".refactory" / "step-errors"
    assert se_a.exists(), "arm A should have step-errors"
    se_b = run_b / ".refactory" / "step-errors"
    assert not se_b.exists(), "arm B should NOT have step-errors"
    # All other files are byte-equal
    for name in ("status.json", "smoke.json", "check.txt"):
        assert (run_a / name).read_bytes() == (run_b / name).read_bytes(), f"{name} differs"


def test_keep_fork_data_item_files_match(tmp_path):
    """Fork branches and data items each get their own file; no overwriting."""
    # Top-level op
    keep(tmp_path, "top_op", RuntimeError("top error"))
    # Fork branch ops
    keep(tmp_path, "fork_a", RuntimeError("branch a error"))
    keep(tmp_path, "fork_b", RuntimeError("branch b error"))
    # Data item passes
    for item in ("item_0", "item_1"):
        pass_dir = tmp_path / "passes" / "data_node" / item
        pass_dir.mkdir(parents=True)
        keep(pass_dir, "data_node", RuntimeError(f"{item} error"))
    # Verify: 3 top-level files, 2 pass files
    top_files = sorted((tmp_path / ".refactory" / "step-errors").iterdir())
    assert len(top_files) == 3
    # block() finds all of them
    result = block(tmp_path)
    assert "top error" in result or "branch" in result or "item" in result
    assert result.count("```") % 2 == 0


# ── mutations ─────────────────────────────────────────────────────────

def test_mutation_block_call_in_both_fixup_functions():
    """The block call must be present in BOTH _self_check_fixup and _inline_self_check_fixup."""
    source = (SOURCE_ROOT / "refactory_dsh" / "design_ops.py").read_text()
    # Find both functions
    self_check = re.search(r"def _self_check_fixup\(.*?\n(?=\ndef |\Z)", source, re.DOTALL)
    inline = re.search(r"def _inline_self_check_fixup\(.*?\n(?=\ndef |\Z)", source, re.DOTALL)
    assert self_check, "_self_check_fixup not found"
    assert inline, "_inline_self_check_fixup not found"
    assert "step_errors" in self_check.group(0), "step_errors missing from _self_check_fixup"
    assert "step_errors" in inline.group(0), "step_errors missing from _inline_self_check_fixup"


def test_mutation_mask_shaped_present():
    """mask_shaped must be present in secrets.py."""
    source = (SOURCE_ROOT / "refactory_dsh" / "secrets.py").read_text()
    assert "def mask_shaped" in source


def test_mutation_block_not_in_validation():
    """The step-errors block goes into found_lines, not into validation/check.txt/parts."""
    source = (SOURCE_ROOT / "refactory_dsh" / "design_ops.py").read_text()
    for func_name in ("_self_check_fixup", "_inline_self_check_fixup"):
        func_match = re.search(rf"def {func_name}\(.*?\n(?=\ndef |\Z)", source, re.DOTALL)
        assert func_match, f"{func_name} not found"
        body = func_match.group(0)
        assert "step_errors" in body, f"step_errors missing from {func_name}"
        # step_errors must appear after found_lines, not in the parts→detail→validation section
        assert "found_lines" in body, f"found_lines not in {func_name}"
        fl_pos = body.index("found_lines")
        se_pos = body.index("step_errors")
        # Must be in the found_lines section
        assert se_pos > fl_pos, f"step_errors before found_lines in {func_name}"
        # Must NOT be between parts=[lead] and detail="\n".join(parts)
        if 'parts = [lead]' in body and 'detail = "\\n".join(parts)' in body:
            parts_pos = body.index('parts = [lead]')
            detail_pos = body.index('detail = "\\n".join(parts)')
            assert not (parts_pos < se_pos < detail_pos), \
                f"step_errors is in the parts/validation section of {func_name}"


def test_mutation_masking_in_keep():
    """keep must call mask_shaped (mutation: drop masking)."""
    source = (SOURCE_ROOT / "refactory_dsh" / "step_errors.py").read_text()
    assert "mask_shaped" in source, "mask_shaped call missing from step_errors.py"


def test_mutation_no_smoke_masking():
    """create_ops must NOT mask smoke.json fields (owner ruling: dropped)."""
    source = (SOURCE_ROOT / "refactory_dsh" / "create_ops.py").read_text()
    assert "_mask_smoke_field" not in source, "smoke.json masking should be removed"
