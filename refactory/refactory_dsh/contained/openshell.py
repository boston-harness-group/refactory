"""OpenShell integration — running the factory inside a policy-governed sandbox.

Moved from the v1 (remote-factory) tree.  See the original module docstring
in git history (v0.5.0 tag, ``v1/factory/contained/openshell.py``) for the
full design rationale.

Key points:
- The main process is an idle command, not the run.
- The run is a detached nohup process, not a tmux session (no PTY in a sandbox).
- Credentials never enter the sandbox — they attach as a gateway-held provider.
"""

from __future__ import annotations

import hashlib
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from refactory_dsh.contained.errors import ContainedError
from refactory_dsh.contained.provenance import Probe

LABEL_CONTAINED = "factory.contained"
LABEL_PROJECT = "factory.project"
LABEL_SOURCE = "factory.source"

SANDBOX_WORKSPACE = "default"

WORKSPACE_ROOT = "/workspace"

IDLE_COMMAND: tuple[str, ...] = ("sleep", "infinity")

RUN_LOG = ".factory/run.log"
RUN_PID = ".factory/run.pid"
RUN_EXIT = ".factory/run.exit"

PROVIDER_PROFILE_FILENAME = "openshell_claude_code.yaml"


def project_hash(project_path: Path) -> str:
    """Stable identifier for a project path, used as a container label value."""
    return hashlib.sha1(str(project_path).encode()).hexdigest()[:12]


def provider_profile_path() -> Path:
    """Where the shipped claude-code profile lives in this install."""
    return Path(__file__).with_name(PROVIDER_PROFILE_FILENAME)


def load_provider_profile() -> dict:
    """The shipped profile as a mapping — the expectation the verify check holds."""
    import yaml

    with open(provider_profile_path()) as f:
        return yaml.safe_load(f)


PROVIDER_FIX = (
    f"openshell profile import -f {provider_profile_path()} --global\n"
    "  openshell provider create --name claude-code --type claude-code --from-existing"
)
SDK_FIX = "uv sync --extra contained-openshell   # or: uv pip install openshell"

MAX_SANDBOX_NAME = 19

_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")


def sandbox_name(project_path: Path) -> str:
    """A container_name sibling that fits the gateway's sandbox-name rules."""
    digest = project_hash(project_path)[:6]
    stem = "".join(c if c in _NAME_CHARS else "-" for c in project_path.name.lower()).strip("-")
    stem = stem[: MAX_SANDBOX_NAME - 7].strip("-") or "factory"
    return f"{stem}-{digest}"


def validate_sandbox_name(name: str) -> str:
    """Reject a user-supplied --name the gateway would reject, naming the rule."""
    if not name:
        return name
    if len(name) > MAX_SANDBOX_NAME:
        raise ContainedError(
            f"--name {name!r} is {len(name)} characters; a sandbox name is at most "
            f"{MAX_SANDBOX_NAME} (lowercase alphanumeric and hyphens)"
        )
    illegal = {c for c in name if c not in _NAME_CHARS}
    if illegal:
        raise ContainedError(
            f"--name {name!r} contains {sorted(illegal)!r}; a sandbox name is lowercase "
            "alphanumeric and hyphens only"
        )
    return name


_EXEC_LAUNCH_FAILURE = -1


def import_sdk():
    """Import the OpenShell SDK, raising a fix-carrying error when the extra is absent."""
    try:
        import openshell  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ContainedError(
            "the openshell Python SDK is not installed; `factory contained --target openshell` "
            f"needs it.\n  {SDK_FIX}"
        ) from exc
    return openshell


def import_protos():
    """Import the generated protobuf modules the SDK's spec/policy messages live in."""
    try:
        from openshell._proto import (  # type: ignore[import-not-found]
            openshell_pb2,
            sandbox_pb2,
        )
    except ImportError as exc:
        raise ContainedError(
            "the openshell Python SDK is not installed; `factory contained --target openshell` "
            f"needs it.\n  {SDK_FIX}"
        ) from exc
    return openshell_pb2, sandbox_pb2


def connect(gateway: str | None = None):
    """Build a SandboxClient from the CLI's registered gateway state."""
    sdk = import_sdk()
    try:
        return sdk.SandboxClient.from_active_cluster(cluster=gateway)
    except sdk.SandboxError as exc:
        raise ContainedError(
            f"cannot connect to an OpenShell gateway: {exc}\n"
            "  Register and select one first:\n"
            "    openshell gateway add --name local --local\n"
            "    openshell gateway select local"
        ) from exc


# --- plan ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenShellPlan:
    """Everything needed to provision one sandbox and start the run in it."""

    name: str
    image: str
    project_dir: str
    env: dict[str, str]
    labels: dict[str, str]
    provider: str
    policy_path: Path | None
    run_command: str
    factory_command: str
    gateway: str | None = None
    warnings: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Step:
    """One provisioning action, named so a failure can say which stage broke."""

    name: str
    description: str | None = None
    argv: list[str] | None = None

    def render(self) -> str:
        import shlex as _shlex

        if self.argv is not None:
            return _shlex.join(self.argv)
        return self.description or self.name


def plan_steps(plan: OpenShellPlan, tarball: Path, probes: list[Probe]) -> list[Step]:
    """The full provisioning sequence as ordered, named steps."""
    steps = [
        Step("create", description=f"sdk: create sandbox {plan.name} from {plan.image}"),
        Step("upload", argv=build_upload_argv(plan.name, tarball)),
        Step(
            "extract",
            description=f"sdk: exec tar xzf {tarball.name} -C {WORKSPACE_ROOT}",
        ),
        Step("assert:workdir", description=f"sdk: exec pwd (expect {WORKSPACE_ROOT})"),
    ]
    for probe in probes:
        steps.append(
            Step(
                f"assert:{probe.name}",
                description=f"sdk: exec {probe.argv!r} in {plan.project_dir}",
            )
        )
    steps.append(Step("run", description=f"sdk: exec detached run launch in {plan.project_dir}"))
    return steps


# --- policy -------------------------------------------------------------------------


def build_default_policy():
    """The base sandbox policy: the security core of this target."""
    _, sandbox_pb2 = import_protos()

    endpoints = sandbox_pb2.NetworkEndpoint
    binaries = sandbox_pb2.NetworkBinary

    def _rule(name: str, hosts: list[str], binary_paths: list[str]):
        return sandbox_pb2.NetworkPolicyRule(
            name=name,
            endpoints=[
                endpoints(host=host, port=443, protocol="tcp") for host in hosts
            ],
            binaries=[binaries(path=path) for path in binary_paths],
        )

    return sandbox_pb2.SandboxPolicy(
        version=1,
        filesystem=sandbox_pb2.FilesystemPolicy(
            include_workdir=True,
            read_only=["/opt/factory"],
        ),
        process=sandbox_pb2.ProcessPolicy(run_as_user="1001", run_as_group="1001"),
        network_policies={
            "python_packages": _rule(
                "python_packages",
                ["pypi.org", "files.pythonhosted.org"],
                ["/usr/local/bin/uv", "/usr/bin/uv"],
            ),
        },
    )


_YAML_TO_PROTO_KEYS = {"filesystem_policy": "filesystem"}


def load_policy(path: Path):
    """Load a full-replacement policy from a YAML file in OpenShell's documented schema."""
    import yaml

    _, sandbox_pb2 = import_protos()
    try:
        document = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as exc:
        raise ContainedError(f"cannot read policy file {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ContainedError(
            f"policy file {path} must be a YAML mapping (an OpenShell sandbox policy)"
        )
    translated = {_YAML_TO_PROTO_KEYS.get(key, key): value for key, value in document.items()}
    from google.protobuf import json_format  # type: ignore[import-untyped]

    policy = sandbox_pb2.SandboxPolicy()
    try:
        json_format.ParseDict(translated, policy)
    except json_format.ParseError as exc:
        raise ContainedError(
            f"policy file {path} is not a valid sandbox policy: {exc}"
        ) from exc
    return policy


def build_spec(plan: OpenShellPlan, policy) -> "object":
    """Compose the SandboxSpec the sandbox is created from."""
    openshell_pb2, _ = import_protos()
    return openshell_pb2.SandboxSpec(
        environment=dict(plan.env),
        template=openshell_pb2.SandboxTemplate(image=plan.image),
        policy=policy,
        providers=[plan.provider],
        command=list(IDLE_COMMAND),
    )


# --- CLI argv (composed, never executed here) ----------------------------------------


def _cli(gateway: str | None, *rest: str) -> list[str]:
    """One openshell invocation, pinned to the gateway the user selected."""
    return ["openshell", *(["--gateway", gateway] if gateway else []), *rest]


def build_upload_argv(name: str, tarball: Path, gateway: str | None = None) -> list[str]:
    return _cli(gateway, "sandbox", "upload", name, str(tarball))


def build_download_argv(
    name: str, sandbox_path: str, dest: Path, gateway: str | None = None
) -> list[str]:
    return _cli(gateway, "sandbox", "download", name, sandbox_path, str(dest))


def build_provider_list_argv(gateway: str | None = None) -> list[str]:
    return _cli(gateway, "provider", "list", "--output", "json")


def build_profile_export_argv(profile_id: str, gateway: str | None = None) -> list[str]:
    return _cli(gateway, "profile", "export", profile_id, "--output", "json")


def build_attach_argv(name: str, gateway: str | None = None) -> list[str]:
    log, exit_code = shlex.quote(RUN_LOG), shlex.quote(RUN_EXIT)
    return _cli(
        gateway,
        "sandbox", "exec", "-n", name, "--tty", "--",
        "sh", "-lc",
        f"if [ -f {log} ]; then "
        f"[ -f {exit_code} ] && echo \"[factory exited $(cat {exit_code})]\"; "
        f"tail -n 200 -f {log}; "
        f"else exec sh -i; fi",
    )


def build_cli_binary_check_argv() -> list[str]:
    return ["openshell", "--version"]


# --- execution (the only place that touches the gateway) ------------------------------


def exec_argv(session, argv: list[str], *, workdir: str | None = None, timeout: int = 300):
    """Run one command in the sandbox through the SDK."""
    try:
        result = session.exec(list(argv), workdir=workdir, timeout_seconds=timeout)
    except Exception as exc:
        raise ContainedError(f"exec in sandbox failed: {exc}") from exc
    if result.exit_code == _EXEC_LAUNCH_FAILURE:
        raise ContainedError(
            f"could not run {argv[0]!r} in the sandbox (it did not execute at all)"
        )
    return result


def run_probes(session, plan: OpenShellPlan, probes: list[Probe]) -> None:
    """Run the provenance assertions, aborting with the probe's own hint on failure."""
    result = exec_argv(session, ["pwd"], timeout=30)
    actual = result.stdout.strip()
    if result.exit_code != 0 or actual != WORKSPACE_ROOT:
        raise ContainedError(
            f"the sandbox's working directory is {actual or 'unknown'}, expected "
            f"{WORKSPACE_ROOT}. The openshell target derives it from the runtime image's "
            f"WORKDIR; a compute driver that ignores it is not supported. "
            f"Override the image with --image or FACTORY_CONTAINED_IMAGE."
        )
    for probe in probes:
        result = exec_argv(session, probe.argv, workdir=plan.project_dir)
        if result.exit_code != 0:
            detail = (result.stderr or result.stdout or "").strip().splitlines()
            message = detail[0][:200] if detail else "no output"
            raise ContainedError(
                f"assertion {probe.name} failed in the sandbox: {message}\n  {probe.hint}"
            )


def build_run_launch(workdir: str, run_command: str) -> str:
    """Compose the shell script that starts the run as a detached, logged process."""
    inner = f"{run_command}; echo $? > {RUN_EXIT}"
    log, pid = shlex.quote(RUN_LOG), shlex.quote(RUN_PID)
    stale = " ".join(shlex.quote(artifact) for artifact in (RUN_LOG, RUN_PID, RUN_EXIT))
    return (
        f"cd {shlex.quote(workdir)} && mkdir -p .factory && rm -f {stale} && "
        f"{{ nohup sh -c {shlex.quote(inner)} > {log} 2>&1 & echo $! > {pid}; }}"
    )


def start_run(session, plan: OpenShellPlan) -> None:
    """Start the run as a detached process, per build_run_launch."""
    script = build_run_launch(plan.project_dir, plan.run_command)
    exec_argv(session, ["sh", "-lc", script], timeout=60)


def extract_tarball(session, tarball_name: str) -> None:
    """Unpack the uploaded workspace tarball into the sandbox's workspace root."""
    exec_argv(
        session,
        ["tar", "xzf", tarball_name, "-C", WORKSPACE_ROOT],
        timeout=600,
    )


def create_sandbox(client, plan: OpenShellPlan, policy, tarball: Path) -> "object":
    """Create the sandbox and wait until it is ready. Returns the SandboxSession."""
    spec = build_spec(plan, policy)
    try:
        client.create(
            workspace=SANDBOX_WORKSPACE,
            spec=spec,
            name=plan.name,
            labels=plan.labels,
        )
        client.wait_ready(name=plan.name, workspace=SANDBOX_WORKSPACE)
        return client.get_session(plan.name, workspace=SANDBOX_WORKSPACE)
    except ContainedError:
        raise
    except Exception as exc:
        raise ContainedError(f"creating sandbox {plan.name} failed: {exc}") from exc


def _phase_name(phase: int) -> str:
    return {
        0: "unknown",
        1: "provisioning",
        2: "running",
        3: "error",
        4: "deleting",
        5: "unknown",
        6: "stopping",
        7: "stopped",
        8: "starting",
        9: "completed",
    }.get(phase, "unknown")


def list_runtimes(gateway: str | None = None) -> list[dict[str, object]]:
    """Every sandbox the factory created, running or not."""
    client = connect(gateway)
    try:
        pager = client.list(
            workspace=SANDBOX_WORKSPACE,
            label_selector=f"{LABEL_CONTAINED}=true",
        )
        entries = []
        for ref in pager.all():
            labels = dict(ref.labels or {})
            entries.append(
                {
                    "name": ref.name,
                    "phase": _phase_name(ref.phase),
                    "project": labels.get(LABEL_PROJECT, ""),
                    "source": labels.get(LABEL_SOURCE, "") or None,
                    "created": None,
                    "exit_code": ref.status.exit_code if ref.status else None,
                }
            )
        return entries
    except ContainedError:
        raise
    except Exception as exc:
        raise ContainedError(f"listing sandboxes failed: {exc}") from exc


def remove_runtime(name: str, gateway: str | None = None) -> None:
    """Delete one factory-created sandbox, waiting until the deletion completes."""
    client = connect(gateway)
    try:
        client.delete(name=name, workspace=SANDBOX_WORKSPACE, allow_missing=True)
        client.wait_deleted(name=name, workspace=SANDBOX_WORKSPACE)
    except ContainedError:
        raise
    except Exception as exc:
        raise ContainedError(f"deleting sandbox {name} failed: {exc}") from exc


def cli_available() -> bool:
    """Whether the openshell CLI is on PATH."""
    import shutil

    return shutil.which("openshell") is not None


def run_cli(argv: list[str], *, timeout: int = 600) -> subprocess.CompletedProcess[str]:
    """Run one openshell CLI command."""
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
