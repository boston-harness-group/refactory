"""The sealed suite's model credentials: no test calls a paid model unless the session asks.

A test that ran an op through the walker made real model calls on a developer's machine.
The op ran in a forkserver child, which the test's stand-in for the model client never
reached, and the real client found a working route in the environment. CI has no
credentials; a developer's or an agent's machine has. A per-test ``monkeypatch.delenv``
would not have stopped it: a forkserver, or any helper a test leaves running, keeps the
environment it started with, and its children inherit that, not the test's ``os.environ``.

So the session seals them before anything starts (`seal_session`, from the first
``pytest_configure``): the provider keys and settings that DSH, and the SDKs it runs, read
are removed from the environment, and the files they fall back to with no variable set are
pointed into a folder of the session's own, where there are none. So are the homes that
keep a credential of their own: the DSH home and model home (a stored key or sign-in), and
Claude Code's and Codex's configuration (their sign-in), for code that runs outside a
test's own sealed DSH home (`conftest._sealed`): collection, a module's fixture, a marked
test. ``os.environ`` writes through to the process environment, so every process started
from then on starts without them: the xdist workers (started after ``pytest_configure``),
the forkserver the walker starts at its first op, and the children of each. Only
environment variables change: no credential file is moved, written or read.

``REFACTORY_TEST_ALLOW_MODEL=1``, set before pytest starts, is the one opt-in: the session
keeps this machine's credentials, as before, and the tests that need a real model may run
(``needs_model_credential``; ``integration``, with ``--run-integration``). Without it those
tests skip and name the flag. It is a session flag, not a per-test marker, for the
forkserver's sake.

And the session checks that the seal held (`spent_receipts`, at ``pytest_sessionfinish``).
A model client with no run directory writes its worker receipts under
``$REFACTORY_MODEL_SCRATCH/refactory-model/.refactory/workers`` (`DshModelClient.complete`),
which the seal points into its folder; one with a run directory writes them under that
directory, which in a test is under pytest's base temp. A receipt in either that a real
runtime wrote, and that spent tokens on a paid provider or on a vendor's own agent (Claude
Code, Codex), fails the session, naming the file. A test whose model calls reach a stand-in -- a fake
Agent SDK, a local endpoint -- says so (`stand_in`), and its receipts are not read; one that
stands in for a provider's endpoint on DSH may instead name a provider of its own
(`tests_support.model_home_with_a_key`'s ``fakeprov``).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import pytest

#: The session's opt-in, set before pytest starts: it keeps this machine's credentials.
ALLOW_ENV = "REFACTORY_TEST_ALLOW_MODEL"

#: The seal's folder, which the xdist workers inherit and keep.
SEAL_ENV = "REFACTORY_TEST_MODEL_SEAL"

#: The DSH homes the session started with, before the seal moved them (``os.pathsep``
#: between them): an xdist worker starts with the moved ones, so `conftest` reads the
#: person's real homes here, to keep watching them.
REAL_DSH_HOMES_ENV = "REFACTORY_TEST_REAL_DSH_HOMES"

#: What a test that needs a real model skips with, in a sealed session.
SKIP_REASON = (f"this session cannot reach a real model: the suite removes model credentials "
               f"from its environment unless {ALLOW_ENV}=1 is set before pytest starts")

#: Removed for the session: the credentials, and the settings that choose a paid route.
REMOVED = frozenset({
    # Anthropic: the tokens, and the SDK's credential profile and workload identity.
    "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_OAUTH_TOKEN", "ANTHROPIC_PROFILE",
    "ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_ORGANIZATION_ID", "ANTHROPIC_SERVICE_ACCOUNT_ID",
    "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE", "ANTHROPIC_WORKSPACE_ID",
    # Claude Code's routes and its token.
    "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_FOUNDRY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    # Google Vertex: the project and region a route reads, beside its credentials (below).
    "ANTHROPIC_VERTEX_PROJECT_ID", "CLOUD_ML_REGION", "GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    # Amazon Bedrock: each source pi-ai accepts, and a role the AWS SDK would assume.
    "AWS_PROFILE", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_CONTAINER_AUTHORIZATION_TOKEN",
    "AWS_WEB_IDENTITY_TOKEN_FILE", "AWS_ROLE_ARN",
    # The providers' tokens pi-ai reads that are not named like a key.
    "HF_TOKEN", "COPILOT_GITHUB_TOKEN",
    # A proxy that holds the key itself (`model.credential_source` counts each as configured).
    "ANTHROPIC_BASE_URL", "OPENAI_BASE_URL", "REFACTORY_MODEL_BASE_URL",
})
#: Removed too: every variable named like a provider key. pi-ai's key for each provider
#: it serves is one (``OPENAI_API_KEY``, ``DEEPSEEK_API_KEY``, ``GOOGLE_CLOUD_API_KEY`` ...),
#: and so are ``ANTHROPIC_API_KEY`` and, by convention, a declared route's ``apiKeyEnv``.
REMOVED_SUFFIX = "_API_KEY"

#: Pointed into the seal's folder, at a file that is not there or a folder with nothing in
#: it: each names where a credential is found when no variable is set at all.
ELSEWHERE = {
    # Application Default Credentials: pi-ai's Vertex check and Google's auth library read
    # the file this names first, and with it unset `run_confine.provider_settings` names
    # gcloud's default file in the person's home.
    "GOOGLE_APPLICATION_CREDENTIALS": "absent/application_default_credentials.json",
    # gcloud's configuration, where Google's auth library finds ADC with no file named.
    "CLOUDSDK_CONFIG": "gcloud",
    # The Anthropic SDK's credential profiles (``~/.config/anthropic``), which a client
    # given no key reads.
    "ANTHROPIC_CONFIG_DIR": "anthropic",
    # The AWS SDK's shared files (``~/.aws``), whose default profile it reads unasked.
    "AWS_SHARED_CREDENTIALS_FILE": "absent/aws-credentials",
    "AWS_CONFIG_FILE": "absent/aws-config",
    # The DSH home and model home: a stored key (``.credentials.yaml``, ``.env``) or a
    # provider sign-in (`run_confine.provider_settings`), and the routes they serve.
    "DSH_HOME": "dsh-home",
    "REFACTORY_MODEL_DSH_HOME": "dsh-home",
    # Claude Code's and Codex's configuration, where each keeps its sign-in.
    "CLAUDE_CONFIG_DIR": "claude",
    "CODEX_HOME": "codex",
}
#: The folders among them, made empty.
_FOLDERS = ("gcloud", "anthropic", "dsh-home", "claude", "codex")
#: Set as given: no AWS SDK asks an EC2 instance for its role.
SET = {"AWS_EC2_METADATA_DISABLED": "true"}

#: The file a test whose model calls reach a stand-in leaves in its temporary folder
#: (`stand_in`): the tripwire reads no receipt below it.
STAND_IN_MARK = ".model-stand-in"

#: The worker backends that run a vendor's own agent (`workers.capabilities`): on its
#: sign-in a call costs no dollars, and is still a model call nobody approved.
AGENT_BACKENDS = frozenset({"claude_code", "codex"})

#: The providers whose calls are paid for: those DSH's pi-ai adapter serves out of the box
#: (its ``KnownProvider``) and DSH's own DeepSeek route. A receipt naming one with tokens
#: spent is a real call.
PAID_PROVIDERS = frozenset({
    "amazon-bedrock", "ant-ling", "anthropic", "google", "google-vertex", "openai", "azure",
    "openai-codex", "radius", "typesafe", "nvidia", "deepseek", "github-copilot", "xai", "groq",
    "cerebras", "openrouter", "vercel-ai-gateway", "zai", "zai-coding-cn", "mistral", "minimax",
    "minimax-cn", "moonshotai", "moonshotai-cn", "huggingface", "fireworks", "together",
    "baseten", "opencode", "opencode-go", "kimi-coding", "meta", "cloudflare-workers-ai",
    "cloudflare-ai-gateway", "qwen-token-plan", "qwen-token-plan-cn",
    "qwen-token-plan-individual", "qwen-token-plan-individual-cn", "xiaomi",
    "xiaomi-token-plan-cn", "xiaomi-token-plan-ams", "xiaomi-token-plan-sgp",
    "deepseek-official",
})


def allowed(environ: Mapping[str, str] = os.environ) -> bool:
    """Whether the session was started with the opt-in (`ALLOW_ENV`)."""
    return environ.get(ALLOW_ENV, "").strip().lower() in ("1", "true", "yes")


def credential_names(environ: Mapping[str, str]) -> list[str]:
    """The variables the seal removes from ``environ``, by name only."""
    return sorted(name for name in environ if name in REMOVED or name.endswith(REMOVED_SUFFIX))


def seal(environ: MutableMapping[str, str], root: Path) -> list[str]:
    """Remove ``environ``'s model credentials and point what is found without one into
    ``root``: the names removed. A model client with no run directory keeps its receipts
    under ``root`` too (``REFACTORY_MODEL_SCRATCH``), where the tripwire reads them."""
    removed = credential_names(environ)
    for name in removed:
        del environ[name]
    if REAL_DSH_HOMES_ENV not in environ:
        environ[REAL_DSH_HOMES_ENV] = os.pathsep.join(
            home for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME")
            if (home := environ.get(name, "").strip()))
    for name in _FOLDERS:
        (root / name).mkdir(parents=True, exist_ok=True)
    environ.update({name: str(root / place) for name, place in ELSEWHERE.items()})
    environ.update(SET)
    environ["REFACTORY_MODEL_SCRATCH"] = str(root / "scratch")
    environ[SEAL_ENV] = str(root)
    return removed


def seal_session(environ: MutableMapping[str, str], *, worker: bool) -> tuple[Path, bool] | None:
    """Seal ``environ`` for a session, unless it opted in: the seal's folder, and whether
    this process made it (an xdist worker keeps the folder its controller made, which it
    inherited with the sealed environment). None when the session opted in."""
    if allowed(environ):
        return None
    inherited = environ.get(SEAL_ENV, "") if worker else ""
    if inherited and Path(inherited).is_dir():
        root, made = Path(inherited), False
    else:
        root, made = Path(tempfile.mkdtemp(prefix="refactory-test-seal-")), True
    seal(environ, root)
    return root, made


def _tokens(usage: Any) -> int:
    if not isinstance(usage, dict):
        return 0
    counts = [usage.get(key) for key in ("tokens", "known_tokens")]
    return max([count for count in counts if isinstance(count, int)], default=0)


def stand_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test whose model calls reach a stand-in (a fake Agent SDK, a local endpoint):
    the tripwire reads none of the receipts under ``tmp_path``, and a client with no run
    directory keeps its receipts there too, not in the session's scratch."""
    (tmp_path / STAND_IN_MARK).write_text("this test's model calls reach a stand-in\n")
    monkeypatch.setenv("REFACTORY_MODEL_SCRATCH", str(tmp_path / "model-scratch"))


def spent(receipt: Any) -> tuple[str, int] | None:
    """What a worker receipt spent tokens on, a paid provider or a vendor's own agent, and
    how many; None when it is neither, spent none, or no runtime wrote it.

    A real runtime's observer names where it got its version (``runtime.source``,
    `worker_observer.mjs`); a receipt without it is a test's own, or a worker that never
    started. The provider is the one the runtime asked (``actual_route``), the one
    requested, or a delegated session's (``sessions``); the backend the route's or the
    runtime's (`AGENT_BACKENDS`). The tokens are the receipt's total."""
    if not isinstance(receipt, dict):
        return None
    runtime = receipt.get("runtime") if isinstance(receipt.get("runtime"), dict) else {}
    if not runtime.get("source"):
        return None
    routes = [receipt.get("actual_route"), receipt.get("requested_route")]
    sessions = receipt.get("sessions")
    if isinstance(sessions, dict):
        routes += list(sessions.values())
    routes = [route for route in routes if isinstance(route, dict)]
    backends = {route.get("worker_backend") for route in routes} | {
        runtime.get("backend"), runtime.get("requested_backend")}
    used = sorted({str(route.get("provider")) for route in routes} & PAID_PROVIDERS) + [
        f"{backend} backend" for backend in sorted(AGENT_BACKENDS & backends)]
    tokens = _tokens(receipt.get("usage"))
    return (", ".join(used), tokens) if used and tokens > 0 else None


def spent_receipts(*roots: Path) -> list[tuple[Path, str, int]]:
    """Every worker receipt under ``roots`` (``.refactory/workers/*.json``) that spent
    tokens on a paid provider or a vendor's agent (`spent`), with what and how many; none
    below a stand-in's folder (`STAND_IN_MARK`)."""
    found: list[tuple[Path, str, int]] = []
    for root in roots:
        for folder, dirs, files in os.walk(root):
            if STAND_IN_MARK in files:
                dirs[:] = []
                continue
            here = Path(folder)
            if here.name != "workers" or here.parent.name != ".refactory":
                continue
            for name in sorted(files):
                if not name.endswith(".json"):
                    continue
                try:
                    receipt = json.loads((here / name).read_text())
                except (OSError, ValueError):
                    continue
                if (paid := spent(receipt)) is not None:
                    found.append((here / name, *paid))
    return found


# ── the session ───────────────────────────────────────────────────────────────────

_SEAL = pytest.StashKey[dict]()


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Seal the session before any test, worker or forkserver starts (`seal_session`)."""
    sealed = seal_session(os.environ, worker=hasattr(config, "workerinput"))
    if sealed is not None:
        config.stash[_SEAL] = {"root": sealed[0], "made": sealed[1], "spent": []}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """``--run-integration`` runs the real DSH sessions, which make real model calls: in a
    sealed session they skip and name the flag. (Without it `conftest` skips them.)"""
    if _SEAL not in config.stash or not config.getoption("--run-integration", default=False):
        return
    skip = pytest.mark.skip(reason=SKIP_REASON)
    for item in items:
        if "integration" in item.keywords and "no_integration" not in item.keywords:
            item.add_marker(skip)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """The tripwire: a sealed session in which a paid model spent tokens fails. Read where
    the seal was made (the xdist controller), after every worker has finished."""
    sealed = session.config.stash.get(_SEAL, None)
    if sealed is None or not sealed["made"]:
        return
    roots = [sealed["root"] / "scratch"]
    try:
        roots.append(session.config._tmp_path_factory.getbasetemp())
    except Exception:
        pass
    sealed["spent"] = spent_receipts(*roots)
    if sealed["spent"]:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, exitstatus: int,
                            config: pytest.Config) -> None:
    """Name each receipt the tripwire found."""
    sealed = config.stash.get(_SEAL, None)
    if not sealed or not sealed["spent"]:
        return
    terminalreporter.write_sep("=", "a sealed session made real model calls", red=True)
    for path, provider, tokens in sealed["spent"]:
        terminalreporter.write_line(f"  {path}: {provider}, {tokens} tokens")
    terminalreporter.write_line(
        f"No test may call a paid model unless the session starts with {ALLOW_ENV}=1. Find "
        "the test that built a real model client (a worker receipt's folder is its run "
        "directory) and give it a stand-in.")


def pytest_unconfigure(config: pytest.Config) -> None:
    """Remove the seal's folder, unless it holds receipts the tripwire named."""
    sealed = config.stash.get(_SEAL, None)
    if sealed is not None and sealed["made"] and not sealed["spent"]:
        shutil.rmtree(sealed["root"], ignore_errors=True)
