"""Per-package secrets opt-in: declaration, grant, masking and backstop.

A package declares ``SECRETS = ("SLACK_TOKEN",)`` beside ``PACKAGE`` in its
``__init__.py``.  At run start, the driver reads the matching values from the
launching environment and holds them in memory.  Delivery paths (ops and agent
shells) receive exactly those names; nothing else does.

Values are never written to run-config, facts, events, ``.origin.json``, the
journal or any file.  ``mask`` replaces each granted value in text before it
reaches a persistent sink.  ``sweep`` redacts any value that slipped through
at run end.
"""
from __future__ import annotations

import ast
import os
import re
import secrets as _stdlib_secrets
from pathlib import Path
from typing import Sequence

from refactory_dsh.sandbox import is_credential_name

_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")

#: The ``.origin.json`` key that records the person's approval of a package's
#: declared SECRETS names and NETWORK value.
APPROVAL_KEY = "secrets_approval"

#: Env var: colon-separated secret names the person explicitly allowed for a run.
ALLOW_SECRET_ENV = "REFACTORY_ALLOW_SECRETS"

#: The env var that carries granted secret names to the spine's op runner.
GRANTED_ENV = "REFACTORY_GRANTED_SECRETS"

#: Names-only record so a resumed run grants the same names.
SECRETS_RECORD = Path(".refactory") / "secrets.json"

#: Env var that enables dummy mode (for create's self-check).
DUMMY_ENV = "REFACTORY_SECRETS_DUMMY"

# ── reserved prefixes ────────────────────────────────────────────────────

#: Prefixes whose names are never granted: refactory's own and platform
#: credentials.  Kept here as the single list; ``is_credential_name``
#: covers most of these already, but the full set is checked explicitly.
_RESERVED_PREFIXES = (
    "ANTHROPIC_", "OPENAI_", "DEEPSEEK_", "ENMAAS_",
    "GH_", "GITHUB_", "AWS_", "AZURE_", "GOOGLE_", "CLOUDSDK_",
    "SSH_", "DSH_", "REFACTORY_", "HUGGING_FACE_",
    "GIT_", "DOCKER_",
)

_RESERVED_EXACT = frozenset({
    "HF_TOKEN", "NETRC", "KUBECONFIG",
})


def _is_reserved(name: str) -> bool:
    if name in _RESERVED_EXACT:
        return True
    for prefix in _RESERVED_PREFIXES:
        if name.startswith(prefix):
            return True
    return False


# ── declaration ──────────────────────────────────────────────────────────

def declared(root: Path | None) -> tuple[str, ...]:
    """The secret names a package in *root* declares, or ``()``."""
    if root is None:
        return ()
    try:
        tree = ast.parse((Path(root) / "__init__.py").read_text())
    except (OSError, SyntaxError):
        return ()
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "SECRETS" for t in node.targets
        ):
            names = _extract_strings(node.value)
            if names is not None:
                return tuple(names)
    return ()


def _extract_strings(node: ast.expr) -> list[str] | None:
    if isinstance(node, (ast.Tuple, ast.List)):
        result: list[str] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                result.append(elt.value)
            else:
                return None
        return result
    return None


def validate(names: Sequence[str], package: str) -> list[str]:
    """Validate declared secret names; return a list of error messages."""
    errors: list[str] = []
    for name in names:
        if not _NAME_RE.match(name):
            errors.append(f"refactory: {package} declares SECRETS name {name!r} "
                          f"which does not match {_NAME_RE.pattern}")
        elif _is_reserved(name):
            errors.append(f"refactory: {package} declares SECRETS name {name!r} "
                          f"which is a reserved platform credential")
    return errors


def check_network(root: Path | None, names: tuple[str, ...]) -> str | None:
    """Warning when SECRETS is declared without NETWORK = True."""
    if not names:
        return None
    from refactory_dsh.run_confine import declares_network
    if not declares_network(root):
        return ("refactory: SECRETS declared without NETWORK = True; the keys are useless "
                "offline (check the design's '## What the tool needs')")
    return None


# ── approval ────────────────────────────────────────────────────────────

def approval_hash(secret_names: tuple[str, ...], network: bool) -> str:
    """A short hash of the declared SECRETS names and NETWORK value."""
    import hashlib
    canonical = ":".join(sorted(secret_names)) + "|" + ("1" if network else "0")
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def read_approval(root: Path) -> str | None:
    """The recorded approval hash from ``.origin.json``, or None."""
    import json
    try:
        data = json.loads((Path(root) / ".origin.json").read_text())
    except (OSError, ValueError):
        return None
    return data.get(APPROVAL_KEY) if isinstance(data, dict) else None


def write_approval(root: Path, secret_names: tuple[str, ...], network: bool) -> None:
    """Record the approval hash in ``.origin.json``."""
    import json
    path = Path(root) / ".origin.json"
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data[APPROVAL_KEY] = approval_hash(secret_names, network)
    path.write_text(json.dumps(data, indent=2) + "\n")


def approved_access(workdir: Path) -> tuple[tuple[str, ...], bool] | None:
    """The person-approved secrets and network from the run's design contract.

    Returns ``(secret_names, network)`` from design-contract.json's top-level
    ``"access"`` field, or None when the field is absent (pre-rc7 runs, edits
    without a contract).
    """
    import json
    from refactory_dsh.package_contract import DRAFT
    path = Path(workdir) / DRAFT
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    access = data.get("access")
    if not isinstance(access, dict):
        return None
    names = tuple(sorted(str(s) for s in access.get("secrets", []) if isinstance(s, str)))
    network = bool(access.get("network", False))
    return names, network


def is_approved(root: Path | None) -> bool:
    """Whether the package's declared SECRETS and NETWORK match its recorded approval.

    True when nothing is declared (nothing to approve), when the hash matches, or
    when the package is not model-written.
    """
    if root is None:
        return True
    names = declared(root)
    from refactory_dsh.run_confine import declares_network
    network = declares_network(root)
    if not names and not network:
        return True
    recorded = read_approval(root)
    if recorded is None:
        return False
    return recorded == approval_hash(names, network)


def _allowed_by_env(names: tuple[str, ...]) -> bool:
    """Whether every name in *names* is listed in `ALLOW_SECRET_ENV`."""
    allowed = {n for n in os.environ.get(ALLOW_SECRET_ENV, "").split(":") if n}
    return all(n in allowed for n in names)


# ── grant ────────────────────────────────────────────────────────────────

_MIN_VALUE_LEN = 8


def grant(names: tuple[str, ...], environ: dict[str, str],
          package: str) -> dict[str, str]:
    """Resolve *names* from *environ*; raise on missing, empty or short values."""
    result: dict[str, str] = {}
    for name in names:
        value = environ.get(name) or ""
        if not value:
            raise RuntimeError(
                f"refactory: {name} is declared by {package} (SECRETS) "
                f"but not set in your environment")
        if len(value) < _MIN_VALUE_LEN:
            raise RuntimeError(
                f"refactory: {name} is declared by {package} (SECRETS) "
                f"but its value is shorter than {_MIN_VALUE_LEN} characters; "
                f"masking cannot protect it")
        result[name] = value
    return result


def grant_dummy(names: tuple[str, ...]) -> dict[str, str]:
    """Dummy values for self-check: ``refactory-dummy-<NAME>-<8 hex>``."""
    return {name: f"refactory-dummy-{name}-{_stdlib_secrets.token_hex(4)}"
            for name in names}


def record_names(run: Path, names: tuple[str, ...]) -> None:
    """Write a names-only record so a resumed run grants the same names."""
    path = Path(run) / SECRETS_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    path.write_text(json.dumps({"names": list(names)}) + "\n")


def recorded_names(run: Path) -> tuple[str, ...]:
    """The secret names a previous run granted, for resume."""
    import json
    path = Path(run) / SECRETS_RECORD
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return ()
    return tuple(data.get("names") or ())


# ── masking ──────────────────────────────────────────────────────────────

_active: dict[str, str] = {}


def activate(granted: dict[str, str]) -> None:
    """Set the granted values for masking in this process."""
    _active.clear()
    _active.update(granted)


def add_masked(name: str, value: str) -> None:
    """Register one additional value for masking without clearing existing state."""
    _active[name] = value


def mask(text: str) -> str:
    """Replace each granted value with ``***<NAME>***``."""
    for name, value in _active.items():
        if value and len(value) >= _MIN_VALUE_LEN:
            text = text.replace(value, f"***{name}***")
    return text


# ── shape-based masking ─────────────────────────────────────────────────

_CREDENTIAL_USERINFO_RE = re.compile(r"://[^/:@\s]*:[^/@\s]+@")
_PEM_RE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY[A-Z ]*-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY[A-Z ]*-----")
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{20,}\.eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]+")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
_GHP_RE = re.compile(r"\bghp_[A-Za-z0-9]{30,}")
_GITHUB_PAT_RE = re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}")
_AKIA_RE = re.compile(r"\bAKIA[A-Z0-9]{12,}")
_XOX_RE = re.compile(r"\bxox[bparo]-[A-Za-z0-9_-]{10,}")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9_.-]{20,}")
_PASSWORD_EQ_RE = re.compile(
    r"\b(password|passwd|api_key|apikey|secret|token)[:=]\s*(\S+)", re.IGNORECASE,
)
_NAME_EQ_VALUE_RE = re.compile(
    r"(?:^|(?<=[\s(]))([A-Z][A-Z0-9_]{2,63})=(\S+)", re.MULTILINE,
)
_NAME_COLON_VALUE_RE = re.compile(
    r"(?:^|(?<=[\s]))([A-Z][A-Z0-9_]{2,63}):\s+(\S+)", re.MULTILINE,
)
_JSON_CREDENTIAL_RE = re.compile(
    r'"([^"]*(?:key|token|secret|password|passwd|pwd)[^"]*)"\s*:\s*"([^"]{6,})"',
    re.IGNORECASE,
)


def mask_shaped(text: str) -> str:
    """Replace credential-shaped tokens with ``***MASKED***`` by pattern, not by value.

    Masks whole tokens (prefix + body together), not just the prefix.
    Does NOT mask ordinary identifiers, test ids, hyphenated names, or short values.
    """
    text = _CREDENTIAL_USERINFO_RE.sub("://***:***@", text)
    text = _PEM_RE.sub("***PRIVATE_KEY***", text)
    text = _JWT_RE.sub("***JWT***", text)
    text = _SK_RE.sub("***MASKED***", text)
    text = _GHP_RE.sub("***MASKED***", text)
    text = _GITHUB_PAT_RE.sub("***MASKED***", text)
    text = _AKIA_RE.sub("***MASKED***", text)
    text = _XOX_RE.sub("***MASKED***", text)
    text = _BEARER_RE.sub("Bearer ***MASKED***", text)

    def _mask_password_eq(m: re.Match[str]) -> str:
        value = m.group(2)
        if len(value) < 6 or value.strip().isdigit():
            return m.group(0)
        matched = m.group(0)
        sep = ":" if ":" in matched.split(value)[0] else "="
        sp = " " if sep == ":" and " " in matched.split(value)[0] else ""
        return f"{m.group(1)}{sep}{sp}***MASKED***"

    text = _PASSWORD_EQ_RE.sub(_mask_password_eq, text)

    def _mask_name_eq(m: re.Match[str]) -> str:
        name, value = m.group(1), m.group(2)
        if not is_credential_name(name) or len(value) < 8 or value.strip().isdigit():
            return m.group(0)
        return f"{name}=***MASKED***"

    text = _NAME_EQ_VALUE_RE.sub(_mask_name_eq, text)

    def _mask_name_colon(m: re.Match[str]) -> str:
        name, value = m.group(1), m.group(2)
        if not is_credential_name(name) or len(value) < 8 or value.strip().isdigit():
            return m.group(0)
        return f"{name}: ***MASKED***"

    text = _NAME_COLON_VALUE_RE.sub(_mask_name_colon, text)

    def _mask_json_credential(m: re.Match[str]) -> str:
        value = m.group(2)
        if value.strip().isdigit():
            return m.group(0)
        return f'"{m.group(1)}": "***MASKED***"'

    text = _JSON_CREDENTIAL_RE.sub(_mask_json_credential, text)
    return text


_SWEEP_MAX_BYTES = 10 * 1024 * 1024
_BINARY_PROBE = 8 * 1024


def sweep(run: Path, granted: dict[str, str]) -> list[str]:
    """Backstop: scan text files in *run* for granted values, redact in place.

    Skips files over 10 MB and binary files (a NUL byte in the first 8 KB).
    Returns a list of files that were redacted.
    """
    redacted: list[str] = []
    run = Path(run).resolve()
    for path in run.rglob("*"):
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > _SWEEP_MAX_BYTES:
            continue
        try:
            head = path.read_bytes()[:_BINARY_PROBE]
        except OSError:
            continue
        if b"\x00" in head:
            continue
        try:
            content = path.read_text(errors="surrogateescape")
        except (OSError, UnicodeDecodeError):
            continue
        changed = content
        for name, value in granted.items():
            if value and len(value) >= _MIN_VALUE_LEN and value in changed:
                changed = changed.replace(value, f"***{name}***")
        if changed is not content and changed != content:
            try:
                path.write_text(changed, errors="surrogateescape")
                redacted.append(str(path.relative_to(run)))
            except OSError:
                pass
    return redacted


# ── run start ────────────────────────────────────────────────────────────

_saved_environ: dict[str, str | None] = {}


def grant_at_start(root: Path | None, package: str,
                   environ: dict[str, str]) -> tuple[tuple[str, ...], dict[str, str]]:
    """Full grant flow at run start: validate, resolve, set env, activate masking.

    Returns ``(names, granted)`` where *granted* is ``{name: value}``.
    Raises on validation or resolution errors.

    For a model-written package whose SECRETS were not approved at install time,
    the grant is refused unless the person passes ``--allow-secret NAME`` (one per
    name) or sets ``REFACTORY_ALLOW_SECRETS=NAME1:NAME2``.  Create's own
    self-check in dummy mode is exempt.
    """
    import sys

    names = declared(root)
    if not names:
        return (), {}
    errors = validate(names, package)
    if errors:
        raise RuntimeError(errors[0])
    warning = check_network(root, names)
    if warning:
        print(warning, file=sys.stderr)
    dummy = environ.get(DUMMY_ENV) == "1"
    if not dummy:
        from refactory_dsh.run_confine import is_built
        if is_built(root) and not is_approved(root) and not _allowed_by_env(names):
            missing = sorted(names)
            raise RuntimeError(
                f"refactory: {package} declares SECRETS {missing} but they were "
                f"not approved when the package was installed. To allow them, pass "
                + " ".join(f"--allow-secret {n}" for n in missing)
                + f" or set {ALLOW_SECRET_ENV}={':'.join(missing)}")
    if dummy:
        granted = grant_dummy(names)
    else:
        granted = grant(names, environ, package)
    _saved_environ.clear()
    _saved_environ[GRANTED_ENV] = os.environ.get(GRANTED_ENV)
    for name in granted:
        _saved_environ[name] = os.environ.get(name)
    os.environ[GRANTED_ENV] = ":".join(names)
    for name, value in granted.items():
        os.environ[name] = value
    activate(granted)
    return names, granted


def cleanup() -> None:
    """Undo what ``grant_at_start`` did: restore os.environ and clear masking state."""
    for name, old in _saved_environ.items():
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old
    _saved_environ.clear()
    _active.clear()


def expected_unreachable(exc: BaseException, package_root: Path | None) -> bool:
    """Whether *exc* is an expected ``Unreachable`` for a secret this package declares.

    Returns True only when dummy mode is on, *exc* is an ``Unreachable``, and the
    secret it names is declared by the package.  Create's self-check uses this to
    accept a network failure as "not reachable, expected" rather than a bug.
    """
    from refactory_dsh.outcomes import Unreachable
    if os.environ.get(DUMMY_ENV) != "1":
        return False
    if not isinstance(exc, Unreachable):
        return False
    names = declared(package_root)
    return exc.secret_name in names
