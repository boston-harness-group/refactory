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
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from refactory_dsh import secrets
from refactory_dsh.paths import REPO_ROOT
from refactory_dsh.secrets import mask_shaped
from refactory_dsh.step_errors import block, clear, keep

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


def test_mask_shaped_sk_short_key():
    text = "key sk-ant-api03-abcdefghij"
    result = mask_shaped(text)
    assert "sk-" not in result
    assert "abcdefghij" not in result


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


def test_mask_shaped_pem_openssh():
    text = "-----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXk\n-----END OPENSSH PRIVATE KEY-----"
    result = mask_shaped(text)
    assert "b3BlbnNzaC1rZXk" not in result
    assert "***PRIVATE_KEY***" in result


def test_mask_shaped_pem_bare():
    text = "-----BEGIN PRIVATE KEY-----\nMIIEvgIBADANBg\n-----END PRIVATE KEY-----"
    result = mask_shaped(text)
    assert "MIIEvgIBADANBg" not in result


def test_mask_shaped_name_eq_credential():
    text = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    result = mask_shaped(text)
    assert "wJalrXUtnFEMI" not in result
    assert "AWS_SECRET_ACCESS_KEY=***MASKED***" in result


def test_mask_shaped_xox_token():
    text = "SLACK_TOKEN=" + "xoxb" + "-not-a-real-token-placeholder"
    result = mask_shaped(text)
    assert "xoxb" not in result


def test_mask_shaped_password_eq():
    for text, secret in [
        ("password=hunter2secret", "hunter2secret"),
        ("password=hunter2", "hunter2"),
        ("Password: hunter2secret", "hunter2secret"),
        ("password=hunterhunter", "hunterhunter"),
    ]:
        result = mask_shaped(text)
        assert secret not in result, f"not masked: {text!r}"


def test_mask_shaped_name_colon_credential():
    for text, secret in [
        ("OPENAI_API_KEY: zzdummyvalue12", "zzdummyvalue12"),
        ("OPENAI_API_KEY: zzdummyvalue", "zzdummyvalue"),
    ]:
        result = mask_shaped(text)
        assert secret not in result, f"not masked: {text!r}"


def test_mask_shaped_lowercase_secret_token():
    for text, secret in [
        ("secret=mysecretvalue", "mysecretvalue"),
        ("token=myapitoken99", "myapitoken99"),
    ]:
        result = mask_shaped(text)
        assert secret not in result, f"not masked: {text!r}"


def test_mask_shaped_json_credential():
    for text, secret in [
        ('"api_key": "sk-proj-abc123XYZ456"', "sk-proj-abc123"),
        ('"AWS_SECRET": "wJalrXUtnFEMI"', "wJalrXUtnFEMI"),
        ('"password": "hunter2secret"', "hunter2secret"),
    ]:
        result = mask_shaped(text)
        assert secret not in result, f"not masked: {text!r}"


def test_mask_shaped_pgp_block():
    text = "-----BEGIN PGP PRIVATE KEY BLOCK-----\nFAKEKEYDATA\n-----END PGP PRIVATE KEY BLOCK-----"
    result = mask_shaped(text)
    assert "FAKEKEYDATA" not in result
    assert "***PRIVATE_KEY***" in result


def test_mask_shaped_aws_secret_key():
    text = "AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
    result = mask_shaped(text)
    assert "wJalrXUtnFEMI" not in result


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
        "SECRET_SANTA: bob",
        "KEY: value",
        "KEYS=3",
        "TOKEN_COUNT=5",
        "PASS=1",
        "AUTHOR: jane",
        "ERROR: something failed",
        "MY_SETTING=hello_world",
    ]:
        assert mask_shaped(text) == text, f"damaged ordinary text: {text!r}"


def test_mask_shaped_preserves_hex_commit():
    text = "commit a86ec06e4f3a1a238c3f798578b2f121902460b8"
    assert mask_shaped(text) == text


def test_mask_shaped_preserves_non_credential_name_value():
    text = "MY_SETTING=hello_world"
    assert mask_shaped(text) == text


def test_mask_shaped_preserves_java_stacktrace():
    text = "at com.example.app.OrderServiceImplTest2.shouldRejectWhenInventoryIsEmpty(OrderServiceImplTest2.java:42)"
    assert mask_shaped(text) == text


def test_mask_shaped_preserves_camel_case():
    text = "MyVeryLongCamelCaseClassNameForTesting2Things_and_more"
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


def test_keep_drops_chained_tracebacks(tmp_path):
    text = (
        "Traceback (most recent call last):\n"
        "  File \"a.py\", line 1, in first\n"
        "    raise ValueError('original')\n"
        "ValueError: original\n"
        "\n"
        "During handling of the above exception, another exception occurred:\n"
        "\n"
        "Traceback (most recent call last):\n"
        "  File \"b.py\", line 2, in second\n"
        "    raise RuntimeError('wrapped')\n"
        "RuntimeError: wrapped\n"
    )
    keep(tmp_path, "node1", text)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert "wrapped" in content
    assert "original" not in content


def test_keep_drops_internal_frames(tmp_path):
    text = (
        "Traceback (most recent call last):\n"
        '  File "refactory_dsh/nn/executor/op_child.py", line 425, in _op_child_target\n'
        "    result = fn(ctx)\n"
        '  File "user_ops.py", line 5, in my_op\n'
        "    raise RuntimeError('boom')\n"
        "RuntimeError: boom\n"
    )
    keep(tmp_path, "node1", text)
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert "boom" in content
    assert "refactory_dsh" not in content
    assert "user_ops.py" in content


def test_keep_overlong_line_marker(tmp_path):
    long_msg = "A" * 600
    keep(tmp_path, "node1", f"RuntimeError: {long_msg}\n")
    content = (tmp_path / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert "more characters)" in content
    assert "RuntimeError" in content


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


def test_clear_removes_step_error_file(tmp_path):
    """clear() removes a step-error file that keep() wrote."""
    keep(tmp_path, "my_node", RuntimeError("fail"))
    path = tmp_path / ".refactory" / "step-errors" / "my_node.txt"
    assert path.exists()
    clear(tmp_path, "my_node")
    assert not path.exists()


def test_clear_noop_when_no_file(tmp_path):
    """clear() does not raise when the file does not exist."""
    clear(tmp_path, "nonexistent_node")


def test_keep_workdir_replace_uses_separator(tmp_path):
    """workdir replacement must use os.sep to avoid partial matches:
    /x/run should not turn /x/run-old/f.py into .-old/f.py."""
    from refactory_dsh.step_errors import _normalise
    workdir = str(tmp_path / "run")
    text = f'  File "{tmp_path}/run-old/f.py", line 1\nRuntimeError: x\n'
    result = _normalise(text, workdir)
    assert "run-old" in result, f"partial workdir match corrupted path: {result}"
    text2 = f'  File "{tmp_path}/run/f.py", line 1\nRuntimeError: x\n'
    result2 = _normalise(text2, workdir)
    assert f".{os.sep}f.py" in result2, f"exact workdir path not made relative: {result2}"


def test_keep_replaces_symlinked_workdir(tmp_path):
    """keep() must relativise both the raw and the resolved workdir.
    On macOS /var/folders → /private/var/folders; traceback lines using the
    raw (unresolved) path must still become relative."""
    real = tmp_path / "real" / "run"
    real.mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real")
    raw_workdir = link / "run"
    text = (
        f'  File "{raw_workdir}/src/ops.py", line 5, in my_op\n'
        f"    raise RuntimeError('boom')\n"
        f"RuntimeError: boom\n"
    )
    keep(raw_workdir, "node1", text)
    content = (raw_workdir / ".refactory" / "step-errors" / "node1.txt").read_text()
    assert str(raw_workdir) not in content, "raw workdir path not relativised"
    assert str(raw_workdir.resolve()) not in content, "resolved workdir path not relativised"
    assert f".{os.sep}src{os.sep}ops.py" in content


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


def test_block_truncation_at_line_boundary(tmp_path):
    folder = tmp_path / ".refactory" / "step-errors"
    folder.mkdir(parents=True)
    lines = "\n".join(f"line-{i:04d}-{'x' * 80}" for i in range(50))
    (folder / "node1.txt").write_text(lines + "\n")
    result = block(tmp_path)
    for line in result.splitlines():
        if line.startswith("line-"):
            assert line.startswith("line-") and line.endswith("x" * 10), \
                f"line truncated mid-way: {line!r}"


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
    "evaluate.py",  # the smoke check reads them when a run gathered no item record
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
    ("worktree.py", "commit_attempt"),
}
_KNOWN_TS_ERROR_READERS: set[str] = {
    "workflow/workflow-spine/src/index.ts",
}

_ERROR_CLASSIFY_RE = re.compile(
    r"""(?:"""
    r"""in\s+lowered\b"""
    r"""|re\.search\s*\([^,]+,\s*detail\b"""
    r"""|"\w+"\s+in\s+(?:error|detail|stderr|reason|exc_msg|message)\.lower\(\)"""
    r"""|"\w+"\s+in\s+str\(exc[^)]*\)\.lower\(\)"""
    r""")""",
)

_TS_ERROR_CLASSIFY_RE = re.compile(
    r"""\.(?:error|stderr|message)\b[^;]*\.includes\s*\(""",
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
_DUMMY_PASSWORD_COLON = "password: hunter2secret"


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
            f"{_DUMMY_PEM}\n{_DUMMY_PASSWORD_EQ}\n{_DUMMY_PASSWORD_COLON}\n"
        )
        result = block(tmp_path)
        assert _DUMMY_SK not in result
        assert "sk-" not in result
        assert _DUMMY_REGISTERED not in result
        assert "p4ssw0rd" not in result
        assert "FAKEKEYDATA" not in result
        assert "wJalrXUtnFEMI" not in result
        assert "hunter2" not in result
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
        smoke_dir = tmp_path / "smoke_run"
        smoke_dir.mkdir()
        folder = smoke_dir / ".refactory" / "step-errors"
        folder.mkdir(parents=True)
        (folder / "check_node.txt").write_text(
            f"RuntimeError: {_DUMMY_SK} and {_DUMMY_REGISTERED}\n"
        )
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


# ── behavioural guard: block must NOT enter validation/check.txt ──────

class _MockCtx:
    """Minimal mock of the graph context for testing fixup functions directly."""
    def __init__(self, workdir: Path):
        self._files: dict[str, str] = {}
        self._facts: dict[str, Any] = {"name": "test_run"}
        self.workdir = workdir

    @property
    def facts(self) -> dict[str, Any]:
        return self._facts

    def write_text(self, name: str, text: str) -> None:
        self._files[name] = text

    def append_text(self, name: str, text: str) -> None:
        self._files[name] = self._files.get(name, "") + text

    def read_text(self, name: str) -> str:
        return self._files.get(name, "")

    def read_json(self, name: str, default: Any = None) -> Any:
        raw = self._files.get(name, "")
        if not raw:
            return default
        return json.loads(raw)

    def exists(self, name: str) -> bool:
        return name in self._files

    def set_fact(self, name: str, value: Any) -> None:
        self._facts[name] = value


class _MockPrepass:
    def __init__(self, failing_ids: list[str]):
        self.failing_ids = failing_ids
        self.digest_text = "test digest"


def _make_fixup_ctx(tmp_path: Path) -> _MockCtx:
    """Create a mock ctx with a step-errors file in its smoke dir."""
    smoke_dir = tmp_path / "smoke_workdir"
    se_dir = smoke_dir / ".refactory" / "step-errors"
    se_dir.mkdir(parents=True)
    (se_dir / "start.txt").write_text("RuntimeError: boom\n")
    ctx = _MockCtx(tmp_path)
    ctx._files["smoke.json"] = json.dumps({"workdir": str(smoke_dir), "ok": False})
    return ctx


def test_fixup_inline_block_not_in_check_txt(tmp_path):
    """_inline_self_check_fixup must put step-errors into found_lines/fix_now,
    NOT into check.txt or the validation fact."""
    from refactory_dsh.design_ops import _inline_self_check_fixup
    ctx = _make_fixup_ctx(tmp_path)
    prepass = _MockPrepass(["test_foo"])
    entry = {"inherited_filtered": [], "ran": ["test_foo"], "cut": [],
             "selection": ["test_foo"], "attempt": "a1", "duration_s": 1.0,
             "failing_ids": ["test_foo"], "not_built": []}
    verdict = _inline_self_check_fixup(ctx, prepass, entry, base="ok")
    check_txt = ctx._files.get("check.txt", "")
    validation = ctx._facts.get("validation", "")
    fix_now = ctx._facts.get("fix_now", "")
    assert "What the failed step raised" not in check_txt, \
        "step-errors block leaked into check.txt"
    assert "What the failed step raised" not in validation, \
        "step-errors block leaked into validation fact"
    assert "What the failed step raised" not in verdict.reason, \
        "step-errors block leaked into verdict reason"
    assert "What the failed step raised" in fix_now, \
        "step-errors block missing from fix_now fact"


def test_fixup_non_inline_block_not_in_check_txt(tmp_path):
    """_self_check_fixup must put step-errors into found_lines/fix_now,
    NOT into check.txt or the validation fact."""
    from refactory_dsh.design_ops import _self_check_fixup
    ctx = _make_fixup_ctx(tmp_path)
    prepass = _MockPrepass(["test_foo"])
    entry = {"inherited_filtered": [], "ran": ["test_foo"], "cut": [],
             "selection": ["test_foo"], "attempt": "a1", "duration_s": 1.0,
             "failing_ids": ["test_foo"], "not_built": []}
    verdict = _self_check_fixup(ctx, prepass, entry, number=1, allowed=3,
                                run_used=1, base="ok")
    check_txt = ctx._files.get("check.txt", "")
    validation = ctx._facts.get("validation", "")
    fix_now = ctx._facts.get("fix_now", "")
    assert "What the failed step raised" not in check_txt, \
        "step-errors block leaked into check.txt"
    assert "What the failed step raised" not in validation, \
        "step-errors block leaked into validation fact"
    assert "What the failed step raised" not in verdict.reason, \
        "step-errors block leaked into verdict reason"
    assert "What the failed step raised" in fix_now, \
        "step-errors block missing from fix_now fact"


def test_fixup_review_round_skips_stale_smoke_errors(tmp_path):
    """In a fix_round=='review' self-check (structure only, no smoke run),
    the fixup must NOT show step-errors from a previous attempt's smoke."""
    from refactory_dsh.design_ops import _inline_self_check_fixup, _self_check_fixup
    ctx = _make_fixup_ctx(tmp_path / "inline")
    ctx._facts["fix_round"] = "review"
    prepass = _MockPrepass(["test_foo"])
    entry = {"inherited_filtered": [], "ran": ["test_foo"], "cut": [],
             "selection": ["test_foo"], "attempt": "a1", "duration_s": 1.0,
             "failing_ids": ["test_foo"], "not_built": []}
    verdict = _inline_self_check_fixup(ctx, prepass, entry, base="ok")
    fix_now = ctx._facts.get("fix_now", "")
    assert "What the failed step raised" not in fix_now, \
        "stale step-errors block appeared in review fix_round"

    ctx2 = _make_fixup_ctx(tmp_path / "noninline")
    ctx2._facts["fix_round"] = "review"
    verdict2 = _self_check_fixup(ctx2, prepass, entry, number=1, allowed=3,
                                  run_used=1, base="ok")
    fix_now2 = ctx2._facts.get("fix_now", "")
    assert "What the failed step raised" not in fix_now2, \
        "stale step-errors block appeared in review fix_round (non-inline)"


# ── two-runtime equality (real graph executor) ────────────────────────

NODE = shutil.which("node")
PYTHON = str(REPO_ROOT / ".venv/bin/python")
PYBIN = str(REPO_ROOT / ".venv/bin")
DRAIN = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/data-drain-agent.mts"
_HAVE_SPINE = (
    NODE is not None
    and (REPO_ROOT / "packages/workflow/workflow-spine/node_modules/@deepseek-ai/cordis").exists()
    and Path(PYTHON).exists()
)

_slow_spine = [
    pytest.mark.skipif(not _HAVE_SPINE, reason="spine needs Node + pnpm install + venv"),
    pytest.mark.slow,
]


def _run_walker(graph: Any, workdir: Path) -> None:
    from refactory_dsh.nn.executor import execute
    execute(graph, workdir, max_steps=400)


def _run_spine(graph: Any, workdir: Path, tmp: Path) -> None:
    from refactory_dsh import lowering
    workdir.mkdir(parents=True, exist_ok=True)
    state = {"graph": graph.to_state()}
    lowering.write_declarations(state, workdir)
    graph_path, _ = lowering.write_mode_graph(state, tmp / "graphs", name="se")
    responses = tmp / "responses.json"
    responses.write_text("{}")
    env = {k: v for k, v in os.environ.items() if k != "REFACTORY_WORKER_CONTEXT"}
    env.update(
        REFACTORY_WORKDIR=str(workdir),
        PYTHONPATH=f"{HERE}:{env.get('PYTHONPATH', '')}",
        PATH=f"{PYBIN}:{env.get('PATH', '')}",
    )
    subprocess.run(
        ["node", "--import", "tsx/esm", str(DRAIN), str(graph_path),
         str(workdir), f"{PYBIN}/python", "60000", str(responses)],
        capture_output=True, text=True, cwd=str(REPO_ROOT), timeout=120, env=env,
    )


def _graph_top() -> Any:
    from refactory_dsh import nn
    g = nn.Graph()
    g.add(nn.Node("start", "op", call="se_probe_ops:ok", writes=("ok.txt",)))
    g.add(nn.Node("bad", "op", call="se_probe_ops:raise_top"))
    g.connect("start", "bad")
    return g


def _graph_fork() -> Any:
    from refactory_dsh import nn
    g = nn.Graph()
    g.add(nn.Node("start", "op", call="loop_ops:noop"))
    g.add(nn.Node("fork", "fork", targets=("a", "b")))
    g.add(nn.Node("a", "op", call="se_probe_ops:ok", writes=("ok.txt",)))
    g.add(nn.Node("b", "op", call="se_probe_ops:raise_branch"))
    g.add(nn.Node("join", "join", sources=("a", "b")))
    g.add(nn.Node("end", "op", call="loop_ops:noop"))
    g.connect("start", "fork")
    g.connect("fork", "join")
    g.connect("a", "join")
    g.connect("b", "join")
    g.connect("join", "end")
    return g


def _graph_optional_fork() -> Any:
    from refactory_dsh import nn
    g = nn.Graph()
    g.add(nn.Node("start", "op", call="se_probe_ops:ok", writes=("ok.txt",)))
    g.add(nn.Node("fork", "fork", targets=("a", "opt_b"),
                  optional_targets=("opt_b",)))
    g.add(nn.Node("a", "op", call="se_probe_ops:ok", writes=("ok.txt",)))
    g.add(nn.Node("opt_b", "op", call="se_probe_ops:raise_optional"))
    g.add(nn.Node("join", "join", sources=("a", "opt_b")))
    g.add(nn.Node("end", "op", call="loop_ops:noop"))
    g.connect("start", "fork")
    g.connect("fork", "join")
    g.connect("a", "join")
    g.connect("opt_b", "join")
    g.connect("join", "end")
    return g


def _graph_flaky() -> Any:
    from refactory_dsh import nn
    g = nn.Graph()
    g.add(nn.Node("start", "op", call="se_probe_ops:ok", writes=("ok.txt",)))
    g.add(nn.Node("flaky", "op", call="se_probe_ops:raise_once", writes=("ok.txt",)))
    g.connect("start", "flaky")
    return g


def _graph_data() -> Any:
    from refactory_dsh import nn
    g = nn.Graph()
    g.add(nn.Node("data", "data",
                   subgraph_entry="process", subgraph_exit="process",
                   inline_items=({"id": "a"}, {"id": "b"})))
    g.add(nn.Node("process", "op", call="se_probe_ops:raise_item"))
    g.start = "data"
    return g


@pytest.mark.parametrize("graph_name,graph_fn", [
    ("top", _graph_top),
    ("fork", _graph_fork),
    ("optional_fork", _graph_optional_fork),
    ("data", _graph_data),
])
@pytest.mark.parametrize("runtime", ["walker", "spine"])
@pytest.mark.skipif(not _HAVE_SPINE, reason="spine needs Node + pnpm install + venv")
@pytest.mark.slow
def test_step_errors_captured_on_real_runtime(tmp_path, graph_name, graph_fn, runtime):
    """Both runtimes capture step-errors files with identical content."""
    graph = graph_fn()
    run = tmp_path / "run"
    if runtime == "walker":
        _run_walker(graph, run)
    else:
        _run_spine(graph, run, tmp_path)
    se_files = sorted(run.rglob(".refactory/step-errors/*.txt"))
    assert se_files, f"no step-errors on {runtime}/{graph_name}"
    for f in se_files:
        content = f.read_text()
        assert "refactory_dsh" not in content, "internal frames leaked"
        assert "sk-" not in content, "credential leaked"
        assert "p4ssw0rd" not in content, "credential leaked"
        assert "hunter2" not in content, "credential leaked"


@pytest.mark.skipif(not _HAVE_SPINE, reason="spine needs Node + pnpm install + venv")
@pytest.mark.slow
def test_two_runtime_step_errors_identical(tmp_path):
    """Walker and spine produce identical step-errors content for the same graph."""
    graph = _graph_top()
    walker_run = tmp_path / "walker"
    _run_walker(graph, walker_run)
    spine_run = tmp_path / "spine"
    _run_spine(graph, spine_run, tmp_path / "spine_tmp")
    wc = (walker_run / ".refactory" / "step-errors" / "bad.txt").read_text()
    sc = (spine_run / ".refactory" / "step-errors" / "bad.txt").read_text()
    assert wc == sc, f"walker vs spine differ:\nWALKER:\n{wc}\nSPINE:\n{sc}"


def test_flaky_op_recovery_clears_step_errors(tmp_path):
    """An op that fails once and succeeds on retry (enable_recovery) must NOT
    leave a step-error file behind. This was a walker/spine divergence: the
    child wrote the file on the first exception, but the walker's retry cleared
    it only after this fix."""
    from refactory_dsh.nn.executor import execute
    graph = _graph_flaky()
    run = tmp_path / "run"
    execute(graph, run, max_steps=400, enable_recovery=True)
    se_dir = run / ".refactory" / "step-errors"
    se_files = list(se_dir.glob("*.txt")) if se_dir.exists() else []
    assert not se_files, (
        f"step-error file(s) left behind after successful retry: "
        f"{[f.name for f in se_files]}"
    )
    assert (run / "ok.txt").exists(), "flaky op did not succeed on retry"


_WALKER_RUNNER = '''\
import sys, json
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from refactory_dsh import nn
from refactory_dsh.nn.executor import execute
graph_state = json.loads(sys.argv[2])
graph = nn.Graph.from_state(graph_state)
run = Path(sys.argv[3])
execute(graph, run, max_steps=400)
'''


_SPINE_RUNNER = '''\
import sys, json, os, subprocess
sys.path.insert(0, sys.argv[1])
from pathlib import Path
from refactory_dsh import lowering, nn
graph_state = json.loads(sys.argv[2])
graph = nn.Graph.from_state(graph_state)
run = Path(sys.argv[3])
run.mkdir(parents=True, exist_ok=True)
state = {"graph": graph.to_state()}
lowering.write_declarations(state, run)
tmp = Path(sys.argv[4])
graph_path, _ = lowering.write_mode_graph(state, tmp / "graphs", name="se")
responses = tmp / "responses.json"
responses.write_text("{}")
pybin = sys.argv[6]
env = {k: v for k, v in os.environ.items() if k != "REFACTORY_WORKER_CONTEXT"}
env["REFACTORY_WORKDIR"] = str(run)
env["PATH"] = os.path.dirname(pybin) + ":" + env.get("PATH", "")
subprocess.run(
    ["node", "--import", "tsx/esm", sys.argv[5], str(graph_path),
     str(run), pybin, "60000", str(responses)],
    capture_output=True, text=True, cwd=sys.argv[7], timeout=120, env=env,
)
'''


def _run_on_off(tmp_path: Path, graph: Any, runtime: str, label: str) -> tuple[Path, Path]:
    """Run graph with feature on and off, return (run_on, run_off) paths."""
    graph_json = json.dumps(graph.to_state())
    sc_dir = tmp_path / f"sitecust_{label}"
    sc_dir.mkdir(exist_ok=True)
    (sc_dir / "sitecustomize.py").write_text(
        "import refactory_dsh.step_errors as _se; _se.keep = lambda *a, **kw: None\n"
    )

    def _run_walker_sp(run_dir: Path, extra_pp: str = "") -> None:
        env = dict(os.environ)
        pp = f"{HERE}:{env.get('PYTHONPATH', '')}"
        if extra_pp:
            pp = f"{extra_pp}:{pp}"
        env["PYTHONPATH"] = pp
        subprocess.run(
            [PYTHON, "-c", _WALKER_RUNNER, str(HERE), graph_json, str(run_dir)],
            env=env, cwd=str(REPO_ROOT), timeout=120, capture_output=True, text=True,
        )

    def _run_spine_sp(run_dir: Path, extra_pp: str = "") -> None:
        env = dict(os.environ)
        pp = f"{HERE}:{env.get('PYTHONPATH', '')}"
        if extra_pp:
            pp = f"{extra_pp}:{pp}"
        env["PYTHONPATH"] = pp
        spine_tmp = tmp_path / f"spine_tmp_{label}_{run_dir.name}"
        spine_tmp.mkdir(exist_ok=True)
        subprocess.run(
            [PYTHON, "-c", _SPINE_RUNNER, str(HERE), graph_json, str(run_dir),
             str(spine_tmp), str(DRAIN), f"{PYBIN}/python", str(REPO_ROOT)],
            env=env, cwd=str(REPO_ROOT), timeout=120, capture_output=True, text=True,
        )

    runner = _run_walker_sp if runtime == "walker" else _run_spine_sp
    run_on = tmp_path / f"{label}_on"
    runner(run_on)
    run_off = tmp_path / f"{label}_off"
    runner(run_off, str(sc_dir))
    return run_on, run_off


def _files_map(root: Path) -> dict[str, str]:
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "step-errors" not in str(p.relative_to(root)):
            rel = str(p.relative_to(root))
            try:
                result[rel] = p.read_text(errors="replace")
            except Exception:
                pass
    return result


def _norm_text(text: str, *replacements: tuple[str, str]) -> str:
    import re as _re
    for old, new in replacements:
        text = text.replace(old, new)
    text = _re.sub(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?Z?", "<T>", text)
    text = _re.sub(r'"(ts|time|at|started_at|ended_at|elapsed_s|duration_s|pid|started|finished|seconds|elapsed|wall_s)": ?[-\d.e"]+', r'"\1": <N>', text)
    text = _re.sub(r"\b\d{10}\.\d+\b", "<N>", text)
    text = _re.sub(r"(pid\\?\"?: ?)\d+", r"\1<N>", text)
    text = _re.sub(r'"owner_pid":\d+', '"owner_pid":<N>', text)
    text = _re.sub(r'"graph_revision":"[0-9a-f]+"', '"graph_revision":"<H>"', text)
    return text


def _assert_on_off_equal(run_on: Path, run_off: Path) -> None:
    se_on = list(run_on.rglob(".refactory/step-errors/*.txt"))
    assert se_on, "feature-on arm must have step-errors"
    se_off = list(run_off.rglob(".refactory/step-errors/*.txt"))
    assert not se_off, "feature-off arm should not have step-errors"
    fa, fb = _files_map(run_on), _files_map(run_off)
    only_a = set(fa) - set(fb)
    only_b = set(fb) - set(fa)
    assert not only_a, f"only in on: {only_a}"
    assert not only_b, f"only in off: {only_b}"
    reps = [(str(run_on), "<R>"), (str(run_off), "<R>")]
    diffs = [k for k in sorted(set(fa) & set(fb))
             if _norm_text(fa[k], *reps) != _norm_text(fb[k], *reps)]
    assert not diffs, f"files differ between on/off: {diffs}"


@pytest.mark.parametrize("graph_name,graph_fn", [
    ("top", _graph_top),
    ("fork", _graph_fork),
    ("optional_fork", _graph_optional_fork),
    ("data", _graph_data),
])
@pytest.mark.parametrize("runtime", ["walker", "spine"])
@pytest.mark.skipif(not _HAVE_SPINE, reason="spine needs Node + pnpm install + venv")
@pytest.mark.slow
def test_feature_on_vs_off_same_non_step_error_files(tmp_path, graph_name, graph_fn, runtime):
    """With the feature on (keep writes) and off (sitecustomize disables), all run files
    except .refactory/step-errors are identical — proving the feature adds nothing else.
    Covers both runtimes with top-level, fork, optional-fork, and data-item graphs."""
    graph = graph_fn()
    run_on, run_off = _run_on_off(tmp_path, graph, runtime, f"{graph_name}_{runtime}")
    _assert_on_off_equal(run_on, run_off)


# ── crashing-first-build create test ─────────────────────────────────

OWNER = REPO_ROOT / "packages/workflow/workflow-spine/tests/fixtures/graph-owner.mjs"
REFACTORY = str(REPO_ROOT / ".venv/bin/refactory")
FAKE_DSH = HERE / "parity_dsh.py"

_HAVE_CREATE = (
    _HAVE_SPINE
    and Path(REFACTORY).exists()
    and OWNER.exists()
    and FAKE_DSH.exists()
    and (REPO_ROOT / "packages/workflow/workflow-spine/lib/index.js").exists()
)

_SK = "sk-" + "0123456789abcdef0123456789abcdef"
_SK2 = "sk-proj-" + "FakeTestKey123ABCdef456GHIjkl789"
_CRASH_MSG = (
    f"probe boom {_SK} and {_SK2} at https://user:p4ssw0rd@secret.example.com/api "
    "password=hunter2secret"
)


def _make_crash_world(base: Path, runtime: str) -> tuple[Any, dict[str, list[Any]]]:
    """Build a World whose first emit crashes and second succeeds."""
    from test_create_runtimes import (BRIEF, FILES, NAME, SCRIPT, World,
                                      render)
    bad_files = dict(FILES)
    bad_ops = FILES["ops.py"].replace(
        "def start(ctx):\n",
        f"def start(ctx):\n    raise RuntimeError({_CRASH_MSG!r})\n",
        1,
    )
    assert bad_ops != FILES["ops.py"]
    bad_files["ops.py"] = bad_ops
    crash_script = {**SCRIPT, "emit": [render(bad_files), render(FILES)]}
    world = World(base / runtime)
    (world.dsh / "scenario.json").write_text(json.dumps(crash_script))
    return world, crash_script


@pytest.mark.skipif(not _HAVE_CREATE, reason="needs spine + refactory CLI")
@pytest.mark.slow
@pytest.mark.parametrize("runtime", ["walker", "spine"])
def test_crashing_first_build_step_errors_in_next_emit(tmp_path, runtime):
    """A create run where the first build's op raises: the second emit prompt
    carries the step-errors block; check.txt and validation do not."""
    from test_create_runtimes import BRIEF, NAME
    world, _ = _make_crash_world(tmp_path, runtime)
    if runtime == "walker":
        done = world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                           "--name", NAME, "--single", "--workdir", str(world.run),
                           "--omit-steering", "--verdict", "gate_strategy=proceed"])
    else:
        done = world.call([REFACTORY, "run", BRIEF, "--mode", "create", "--headless",
                           "--name", NAME, "--single", "--workdir", str(world.run),
                           "--omit-steering"])
    calls = world.calls()
    emit_calls = [c for c in calls if c["node"] == "emit"]
    assert len(emit_calls) >= 2, (
        f"expected >=2 emit calls, got {len(emit_calls)}; "
        f"rc={done.returncode}\nstderr: {done.stderr[-3000:]}"
    )
    second_emit = emit_calls[1]
    prompt = second_emit["prompt"]
    assert "What the failed step raised" in prompt, \
        f"step-errors block missing from second emit prompt\nPrompt tail:\n{prompt[-2000:]}"
    # check.txt and validation must NOT contain the step-errors block
    check_txt = world.run / "check.txt"
    if check_txt.exists():
        assert "What the failed step raised" not in check_txt.read_text()
    validation = world.run / "validation.txt"
    if validation.exists():
        assert "What the failed step raised" not in validation.read_text()


@pytest.mark.skipif(not _HAVE_CREATE, reason="needs spine + refactory CLI")
@pytest.mark.slow
def test_crashing_first_build_planted_secret(tmp_path):
    """Secrets planted in a crashing build must not appear in the step-errors
    file or the step-errors block in the builder's next prompt."""
    from test_create_runtimes import BRIEF, NAME
    world, _ = _make_crash_world(tmp_path, "walker")
    world.call([PYTHON, "-m", "refactory_dsh.create", "--brief", BRIEF,
                "--name", NAME, "--single", "--workdir", str(world.run),
                "--omit-steering", "--verdict", "gate_strategy=proceed"])
    # Check step-errors files
    for se_file in (world.run / "smoke").rglob("step-errors/*.txt"):
        content = se_file.read_text()
        assert _SK not in content, f"sk token leaked into {se_file}"
        assert "sk-" not in content, f"sk- prefix leaked into {se_file}"
        assert "p4ssw0rd" not in content, f"password leaked into {se_file}"
        assert "hunter2" not in content, f"password value leaked into {se_file}"
    # Check the step-errors block in the second emit prompt
    calls = world.calls()
    emit_calls = [c for c in calls if c["node"] == "emit"]
    if len(emit_calls) >= 2:
        prompt = emit_calls[1]["prompt"]
        se_start = prompt.find("What the failed step raised")
        assert se_start >= 0, "step-errors block not found in second emit prompt"
        # Scope to just the step-errors block (ends at last ``` fence before next section)
        tail = prompt[se_start:]
        last_fence = tail.rfind("```", 0, 2000)
        se_end = last_fence + 3 if last_fence > 0 else 2000
        se_block = tail[:se_end]
        assert _SK not in se_block, "sk token leaked into step-errors block"
        assert "sk-" not in se_block, "sk- prefix leaked into step-errors block"
        assert "p4ssw0rd" not in se_block, "password leaked into step-errors block"
        assert "hunter2" not in se_block, "password value leaked into step-errors block"


# ── mutations ─────────────────────────────────────────────────────────

def test_mutation_block_call_in_both_fixup_functions():
    """The block call must be present in BOTH _self_check_fixup and _inline_self_check_fixup."""
    source = (SOURCE_ROOT / "refactory_dsh" / "design_ops.py").read_text()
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
        assert "found_lines" in body, f"found_lines not in {func_name}"
        fl_pos = body.index("found_lines")
        se_pos = body.index("step_errors")
        assert se_pos > fl_pos, f"step_errors before found_lines in {func_name}"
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


def test_mutation_keep_in_op_child():
    """keep must be called from op_child.py's except BaseException handler."""
    source = (SOURCE_ROOT / "refactory_dsh" / "nn" / "executor" / "op_child.py").read_text()
    assert "step_errors" in source, "step_errors import missing from op_child.py"
    match = re.search(r"except BaseException as exc:.*?(?=\n\s*(?:def |class |\Z))", source, re.DOTALL)
    assert match, "except BaseException as exc: handler not found in op_child.py"
    assert "keep" in match.group(0), "keep not called in except BaseException as exc: handler"


def test_mutation_manifest_fallback_in_run():
    """run.py's spine capture must fall back to _manifest().get('id') for the node id."""
    source = (SOURCE_ROOT / "refactory_dsh" / "run.py").read_text()
    match = re.search(r"def _run_and_report\(.*?\n(?=\ndef |\Z)", source, re.DOTALL)
    assert match, "_run_and_report not found"
    body = match.group(0)
    assert "step_errors" in body or "keep" in body, \
        "step_errors.keep call missing from _run_and_report"
    assert "_manifest" in body, \
        "_manifest() fallback missing from _run_and_report's step-errors capture"


def test_mutation_keep_in_optional_branch_path():
    """run.py's optional-branch handler must call keep before returning {}."""
    source = (SOURCE_ROOT / "refactory_dsh" / "run.py").read_text()
    match = re.search(
        r'if decl\.get\("optional"\) or fell:.*?return \{\}',
        source, re.DOTALL,
    )
    assert match, "optional-branch handler not found in run.py"
    body = match.group(0)
    assert "keep" in body or "step_errors" in body, \
        "keep call missing from optional-branch handler in run.py"


def test_mutation_dead_child_keep_in_walker():
    """walker.py's dead-child handler (EOFError/ConnectionResetError) must call keep."""
    source = (SOURCE_ROOT / "refactory_dsh" / "nn" / "executor" / "walker.py").read_text()
    match = re.search(
        r"except\s+\(EOFError,\s*ConnectionResetError\).*?(?=\n\s*(?:except |finally |else:|\Z))",
        source, re.DOTALL,
    )
    assert match, "EOFError/ConnectionResetError handler not found in walker.py"
    body = match.group(0)
    assert "keep" in body or "step_errors" in body, \
        "keep call missing from dead-child handler in walker.py"
