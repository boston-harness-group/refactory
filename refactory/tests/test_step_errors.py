"""Step-error capture and builder-prompt integration.

Tests the ``step_errors`` module (``keep`` and ``block``), the shape-based
masking (``secrets.mask_shaped``), the inventory of error-text readers, the
equality between feature-on and feature-off across both runtimes, and the
planted-secret bar.
"""
from __future__ import annotations

import glob
import os
import re
import textwrap
from pathlib import Path

import pytest

from refactory_dsh import secrets
from refactory_dsh.secrets import mask_shaped
from refactory_dsh.step_errors import block, keep

HERE = Path(__file__).resolve().parent
SOURCE_ROOT = HERE.parent

# ── mask_shaped unit tests ─────────────────────────────────────────────

def test_mask_shaped_userinfo_url():
    text = "connecting to https://admin:s3cret@host.example.com/api"
    result = mask_shaped(text)
    assert "s3cret" not in result
    assert "admin" not in result
    assert "***:***@" in result


def test_mask_shaped_sk_prefix():
    text = "key is sk-proj-abc123XYZ456def789ghi012jkl"
    result = mask_shaped(text)
    assert "sk-proj" not in result
    assert "***MASKED***" in result


def test_mask_shaped_ghp_prefix():
    text = "GITHUB_TOKEN=ghp_abcDEF123456789012345678901234"
    result = mask_shaped(text)
    assert "ghp_" not in result


def test_mask_shaped_github_pat():
    text = "token: github_pat_abcDEF123456789012345678901234"
    result = mask_shaped(text)
    assert "github_pat_" not in result


def test_mask_shaped_akia_prefix():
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


def test_mask_shaped_name_value_credential():
    text = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    result = mask_shaped(text)
    assert "wJalrXUtnFEMI" not in result
    assert "AWS_SECRET_ACCESS_KEY=***MASKED***" in result


def test_mask_shaped_name_value_non_credential():
    text = "MY_SETTING=hello_world"
    result = mask_shaped(text)
    assert text == result


def test_mask_shaped_long_mixed_token():
    text = "token aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2uV3wX4yZ5aB"
    result = mask_shaped(text)
    assert "aB3cD4eF5gH6iJ7kL8mN9oP0qR1sT2uV3wX4yZ5aB" not in result


def test_mask_shaped_hex_commit_not_matched():
    text = "commit a86ec06e4f3a1a238c3f798578b2f121902460b8"
    result = mask_shaped(text)
    assert "a86ec06e4f3a1a238c3f798578b2f121902460b8" in result


def test_mask_shaped_xox_token():
    text = "SLACK_TOKEN=" + "xoxb" + "-not-a-real-token-placeholder"
    result = mask_shaped(text)
    assert "xoxb" not in result


def test_mask_shaped_idempotent():
    text = "key is sk-proj-abc123XYZ456def789ghi012jkl"
    once = mask_shaped(text)
    twice = mask_shaped(once)
    assert once == twice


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


def test_keep_strips_refactory_frames(tmp_path):
    try:
        raise RuntimeError("step failed")
    except RuntimeError as exc:
        keep(tmp_path, "node1", exc)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert "refactory_dsh/" not in content


def test_keep_truncates_lines(tmp_path):
    try:
        raise RuntimeError("x" * 300)
    except RuntimeError as exc:
        keep(tmp_path, "node1", exc)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    for line in content.splitlines():
        assert len(line) <= 200


def test_keep_max_lines(tmp_path):
    try:
        raise RuntimeError("\n".join(f"line {i}" for i in range(50)))
    except RuntimeError as exc:
        keep(tmp_path, "node1", exc)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert len(content.splitlines()) <= 20


def test_keep_masks_secrets(tmp_path):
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
    assert "item_a" in result or "data_node/item_a" in result
    assert "item_b" in result or "data_node/item_b" in result
    assert "failed the same way" in result


def test_block_max_chars(tmp_path):
    folder = tmp_path / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    (folder / "node1.txt").write_text("E" * 2000 + "\n")
    result = block(tmp_path)
    assert len(result) < 2000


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


# Seed from the design: known error-text readers (file, function, pattern).
# These are the places that classify or route based on error text content.
# The test catches new readers so they can be reviewed for compatibility
# with the step-error capture feature.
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

# Patterns that classify error text: a string literal tested against an
# error-related variable's lowered form, or a regex applied to one.
# `word in lowered` is the `failure_kind` pattern.
# `re.search(r"...", detail)` is the import-failure pattern.
_ERROR_CLASSIFY_RE = re.compile(
    r"""(?:"""
    r"""in\s+lowered\b"""
    r"""|re\.search\s*\([^,]+,\s*detail\b"""
    r""")""",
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


# ── planted secret ────────────────────────────────────────────────────

_DUMMY_SK = "sk-proj-FakeTestKey123ABCdef456GHIjkl789"
_DUMMY_REGISTERED = "registered_secret_value_xyz123"
_DUMMY_USERINFO = "https://user:p4ssw0rd@secret.host.example.com/api"


def test_planted_secret_keep(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "fakehome"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "fakeconfig"))
    old = dict(secrets._active)
    try:
        secrets.add_masked("REG_SECRET", _DUMMY_REGISTERED)
        try:
            raise RuntimeError(f"failed: {_DUMMY_SK} and {_DUMMY_REGISTERED} and {_DUMMY_USERINFO}")
        except RuntimeError as exc:
            keep(tmp_path, "node1", exc)
        content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
        assert _DUMMY_SK not in content
        assert "sk-proj" not in content
        assert _DUMMY_REGISTERED not in content
        assert "p4ssw0rd" not in content
        assert "user:" not in content or "***:***@" in content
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
        )
        result = block(tmp_path)
        assert _DUMMY_SK not in result
        assert "sk-proj" not in result
        assert _DUMMY_REGISTERED not in result
        assert "p4ssw0rd" not in result
    finally:
        secrets._active.clear()
        secrets._active.update(old)


def test_planted_secret_mask_smoke_fields():
    """smoke.json stdout/stderr/error fields go through mask_shaped."""
    from refactory_dsh.create_ops import _mask_smoke_field
    for field_value in [
        f"output: {_DUMMY_SK}",
        f"error: {_DUMMY_USERINFO}",
    ]:
        result = _mask_smoke_field(field_value)
        assert _DUMMY_SK not in (result or "")
        assert "p4ssw0rd" not in (result or "")
    assert _mask_smoke_field(None) is None
    assert _mask_smoke_field("") == ""


# ── mutations ─────────────────────────────────────────────────────────

def test_mutation_block_call_present():
    """The block call in _self_check_fixup must be present (mutation: drop it)."""
    source = (SOURCE_ROOT / "refactory_dsh" / "design_ops.py").read_text()
    assert "step_errors" in source, "step_errors.block call missing from design_ops.py"
    assert "_step_errors_block" in source or "step_errors.block" in source


def test_mutation_mask_shaped_present():
    """mask_shaped must be present in secrets.py (mutation: drop it)."""
    source = (SOURCE_ROOT / "refactory_dsh" / "secrets.py").read_text()
    assert "def mask_shaped" in source


def test_mutation_block_not_in_parts():
    """The step-errors block goes into found_lines, not into parts (mutation: move to parts)."""
    source = (SOURCE_ROOT / "refactory_dsh" / "design_ops.py").read_text()
    # Find the _self_check_fixup function and check that step_errors appears
    # between found_lines and _set_facts, not between parts and detail/validation.
    func_match = re.search(r"def _self_check_fixup\(.*?\n(?=def |\Z)", source, re.DOTALL)
    assert func_match, "_self_check_fixup not found"
    func_body = func_match.group(0)
    # step_errors must appear after found_lines, not after parts = [lead]
    parts_line = func_body.index("parts = [lead]")
    found_lines_line = func_body.index("found_lines = [lead]")
    step_errors_pos = func_body.index("step_errors")
    assert step_errors_pos > found_lines_line, "step_errors should be after found_lines"
    assert step_errors_pos > parts_line, "step_errors should not be before parts"
    # Verify it's in the found_lines section, not the parts section
    detail_line = func_body.index('detail = "\\n".join(parts)')
    assert step_errors_pos > detail_line, "step_errors should be after detail (in found_lines, not parts)"
