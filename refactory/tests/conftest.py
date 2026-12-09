"""Pytest configuration for the refactory-dsh test harness."""

from __future__ import annotations

import collections
import contextlib
import os
import re
import shlex
import shutil
import statistics
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Ops declared by a mode are resolved by module name at run time, so the test ops
# have to be importable by name rather than only by path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

# The credential probe and the hook that skips the marked tests live together in
# `model_credential`, and a module imported by a test is not a plugin: its hooks are
# never called unless it is registered. Registering it here is what makes the skip
# fire, and it is also why the probe can stay deferred -- pytest calls the hook only
# at collection, and only this conftest pulls the module in.
pytest_plugins = ("model_credential", "repo_guard")

# PROMPT_MUTATE and expandable-KNOB_MUTATE shell out to `claude` by default.
# For the fast, deterministic harness we point that at /bin/true (empty output),
# which makes `default_prompt_rewriter` fall back to its deterministic prompt
# variants instead of calling a live LLM. The real DSH inner loop test runs the
# actual CEO route, so this only affects the surrogate/unit surface.
os.environ.setdefault("FACTORY_CLAUDE_BIN", "/bin/true")


@pytest.fixture(autouse=True)
def _isolate_refactory_home(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the project registry, run worktrees and new projects out of the real home.

    A design run with no target creates a project in the projects folder and a
    worktree under refactory's home (#351); a test must never leave either behind.
    """
    _isolate_home(monkeypatch, tmp_path_factory.mktemp("refactory-home"))


def _isolate_home(patch: pytest.MonkeyPatch, home: Path) -> None:
    patch.setenv("REFACTORY_HOME", str(home / "home"))
    patch.setenv("REFACTORY_PROJECTS_DIR", str(home / "projects"))
    patch.delenv("REFACTORY_PROJECT", raising=False)
    # A design run that passes delivers a pull request, and may create a repository
    # (#350), so no test may reach the person's own gh login: gh starts logged out.
    patch.setenv("GH_CONFIG_DIR", str(home / "gh"))
    for name in ("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"):
        patch.delenv(name, raising=False)
    # A prior create/edit call may have set this; a test must not inherit it.
    patch.delenv("REFACTORY_PROJECT", raising=False)
    # A person's own Claude Code choice would change every claude_code worker's route.
    patch.delenv("REFACTORY_CLAUDE_EXECUTABLE", raising=False)
    patch.delenv("REFACTORY_BACKGROUND_QUIET_S", raising=False)


@pytest.fixture(scope="session")
def _machine_shields() -> bool:
    """Whether this machine can shield a built package's code (`run_confine.code_shield`):
    bubblewrap or DSH's Landlock launcher on Linux. Probed once."""
    import sys

    if not sys.platform.startswith("linux"):
        return True  # nothing is refused elsewhere
    from refactory_dsh.paths import dsh_root
    from refactory_dsh.workspace import _sandbox_runner

    return bool(_sandbox_runner(str(Path(dsh_root()).expanduser().resolve()))[0])


@pytest.fixture(autouse=True)
def _confined_runs_on_a_machine_without_a_shield(_machine_shields: bool,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """A Linux machine with no shield refuses every run of a built package
    (`run_confine.require_shield`), which would refuse most of this suite's confined runs
    on a developer's machine. There they run opted out, as a person on such a machine
    chooses to; where a shield exists (CI) nothing is set and they run behind it. A test
    of the refusal itself removes the variable."""
    if not _machine_shields:
        from refactory_dsh.workspace import UNCONFINED_OPT_IN

        monkeypatch.setenv(*UNCONFINED_OPT_IN)


@pytest.fixture
def default_confinement(monkeypatch: pytest.MonkeyPatch) -> None:
    """The person chose nothing: no opt-out is set, whatever this machine can shield. For
    tests that state what confinement does by default with a runner they stand in for."""
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    monkeypatch.delenv(UNCONFINED_OPT_IN[0], raising=False)


@pytest.fixture(autouse=True)
def _no_real_graphify(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """A design run builds no code graph with a graphify the machine happens to have: one
    would start a real background build, and the explorer step would wait for it
    (`code_graph.await_code_graph`). A test of the build stubs graphify itself, or is
    marked ``real_graphify``."""
    if request.node.get_closest_marker("real_graphify") is None:
        monkeypatch.setenv("_REFACTORY_GRAPHIFY_BIN_OVERRIDE", "")


@pytest.fixture
def no_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default loop's smoke check (`Loop._smoke_check`) left out, for a test of a
    budget edge or a measurement order its two extra train items would only move:
    `test_checkpoint_selection` tests the check itself."""
    from refactory_dsh.loop import Loop

    monkeypatch.setattr(Loop, "_smoke_check",
                        lambda self, parent, candidate, **kw: candidate)


@pytest.fixture(autouse=True)
def _isolate_package_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that calls `install_workspace` extends `refactory_packages.__path__` with a
    temp directory; without isolation the next test on the same worker walks into it."""
    import refactory_packages

    monkeypatch.setattr(refactory_packages, "__path__", list(refactory_packages.__path__))


@pytest.fixture(autouse=True)
def _step_cgroups_released(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A sealed step a test prepared and never collected leaves no cgroup behind where the
    test runs in a delegated cgroup (`step_cgroups`): released when the test ends, while
    the test's own stand-ins (a fake cgroup tree) are still in place."""
    import step_cgroups

    made = step_cgroups.track(monkeypatch)
    yield
    step_cgroups.release(made)


@pytest.fixture(autouse=True)
def _optimizer_retries_do_not_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """An optimizer call that fails is attempted again after SkillOpt's wait (1, 2, 4 s,
    `optim.random_optimizer.retry_delay`); the suite does not sleep through it. A test of
    the waits records them by replacing ``_sleep`` itself."""
    monkeypatch.setattr("refactory_dsh.optim.random_optimizer._sleep", lambda _seconds: None)


@pytest.fixture(autouse=True)
def _no_outage_given_up_before_or_after() -> Iterator[None]:
    """A call that gave up on an outage makes later calls in the process fail at once
    (`model.NETWORK_GIVEN_UP`); no test starts with, or leaves, one given up."""
    from refactory_dsh.model import NETWORK_GIVEN_UP

    NETWORK_GIVEN_UP.clear()
    yield
    NETWORK_GIVEN_UP.clear()


@pytest.fixture(autouse=True)
def _checkout_guard_leaves_this_checkout_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The checkout guard (dm-164) never watches the checkout under test.

    Every scripted agent the suite dispatches imports refactory from it, so the guard would
    snapshot it twice per dispatch, and refuse a test for an edit made there while the suite
    runs. Through the environment, so node and worker processes the tests start inherit it;
    the guard's own tests point it at temporary checkouts instead.
    """
    from refactory_dsh import target_guard
    from refactory_dsh.paths import REPO_ROOT

    monkeypatch.setenv(target_guard.UNWATCHED_ENV, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def _fresh_example_results() -> None:
    """Each test starts with no kept example results (`code_edits.example_apply`), so a
    test that swaps an operator out never reads another test's."""
    from refactory_dsh.code_edits import clear_example_results

    clear_example_results()


@pytest.fixture(autouse=True)
def _graph_reference(request: pytest.FixtureRequest) -> Iterator[None]:
    """A test marked ``graph_reference`` may apply operators to graph data
    (`core_ops.on_graph_data`): the graph primitives are the independent reference the
    code route is checked against. Every other test plans operators on code only, as
    every run does; an operator reached with no code raises ``NoCodeToPlanOn``."""
    if request.node.get_closest_marker("graph_reference") is None:
        yield
        return
    from refactory_dsh.nn.core_ops import on_graph_data

    with on_graph_data():
        yield


@pytest.fixture(autouse=True)
def _no_state_path_in_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """The outer loop never edits graph data: in every test, while an
    ``Optimizer.attempt`` runs, editing a state (``nn.edits.apply`` /
    ``apply_many``) or loading a graph into a mode (``Mode.load_state_dict``
    with a graph) raises. The code path's own loader (``load_mode_from_source``)
    builds a mode from code, which is not a graph load. No candidate is given
    code here: a candidate without code is refused by the loop itself."""
    import contextvars
    import functools

    from refactory_dsh import code_edits
    from refactory_dsh.nn import edits as nn_edits
    from refactory_dsh.nn.mode import Mode
    from refactory_dsh.optim.base import Optimizer

    in_attempt: contextvars.ContextVar[bool] = contextvars.ContextVar("in_attempt", default=False)
    loading: contextvars.ContextVar[bool] = contextvars.ContextVar("loading", default=False)
    graph_route: contextvars.ContextVar[bool] = contextvars.ContextVar("graph_route", default=False)

    def _refuse(what: str) -> None:
        if in_attempt.get() and not loading.get() and not graph_route.get():
            raise AssertionError(f"{what} during Optimizer.attempt: the outer loop must "
                                 "patch code, never edit graph data")

    def _wrap(owner: Any, name: str, check: Any) -> None:
        orig = getattr(owner, name)

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            check(*args, **kwargs)
            return orig(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapped)

    _wrap(nn_edits, "apply", lambda *a, **k: _refuse("nn.edits.apply"))
    _wrap(nn_edits, "apply_many", lambda *a, **k: _refuse("nn.edits.apply_many"))
    _wrap(Mode, "load_state_dict",
          lambda self, state, *a, **k: _refuse("Mode.load_state_dict with a graph")
          if isinstance(state, dict) and state.get("graph") else None)

    orig_load = code_edits.load_mode_from_source

    @functools.wraps(orig_load)
    def _loading(*args: Any, **kwargs: Any) -> Any:
        token = loading.set(True)
        try:
            return orig_load(*args, **kwargs)
        finally:
            loading.reset(token)

    monkeypatch.setattr(code_edits, "load_mode_from_source", _loading)

    orig_attempt = Optimizer.attempt

    @functools.wraps(orig_attempt)
    def _attempt(self: Any, *args: Any, **kwargs: Any) -> Any:
        is_graph = getattr(getattr(self, "edit_route", None), "is_graph", False)
        token_a = in_attempt.set(True)
        token_g = graph_route.set(is_graph)
        try:
            return orig_attempt(self, *args, **kwargs)
        finally:
            graph_route.reset(token_g)
            in_attempt.reset(token_a)

    monkeypatch.setattr(Optimizer, "attempt", _attempt)


_TESTS_DIR = Path(__file__).resolve().parent


def _test_files() -> set[str]:
    return {name for name in os.listdir(_TESTS_DIR) if name != "__pycache__" and not name.startswith(".")}


_TESTS_BEFORE = pytest.StashKey[set]()


def _check_test_files(item: pytest.Item, when: str) -> None:
    before = item.stash.get(_TESTS_BEFORE, None)
    after = _test_files()
    if before is not None and after != before:
        pytest.fail(f"{_TESTS_DIR} changed {when} (this test, or a test on another worker, wrote "
                    f"into the checkout): added {sorted(after - before)}, removed "
                    f"{sorted(before - after)}", pytrace=False)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item: pytest.Item) -> None:
    """No test writes into this checkout's tests directory, not even for a moment.

    Two tests once wrote an op module here for their fixture's lifetime, which a design
    run on another worker reported as a change to its launcher checkout (CI's
    run-warning flake). The directory is listed before a test's fixtures are set up and
    compared once they are (a fixture's file is there while the test runs) and after
    teardown (whatever is left behind); the session's repository guard (`repo_guard`)
    sees the rest of the checkout. Ops a test needs are committed modules (`_ops_*.py`).
    """
    item.stash[_TESTS_BEFORE] = _test_files()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item: pytest.Item) -> None:
    _check_test_files(item, "while its fixtures were set up")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    result = yield
    _check_test_files(item, "by the time it was torn down")
    return result


# ── the sealed suite: no test reaches the person's DSH home or the real gh ──────
#
# A test resolved the person's own DSH home and touched a profile there in the middle of
# a live run's check (dm-267), and tests sent `gh api user` to the real GitHub, whose
# unauthenticated rate limit the next delivery on the machine then hit (dm-271). Both are
# now sealed off for every test: DSH_HOME points at an empty directory of the test's own,
# and the real home and the real gh are watched while the test runs.
#
# Tests that need the machine's own model credential (`needs_model_credential`) or a real
# DSH run (`integration`) keep the real DSH home: that is what they are marked for.

#: The DSH homes this session started with: the person's, before any test moved it.
_REAL_DSH_HOMES = tuple(sorted({
    form(os.path.expanduser(home))
    for home in (os.environ.get("DSH_HOME", "").strip(),
                 os.environ.get("REFACTORY_MODEL_DSH_HOME", "").strip(),
                 str(Path.home() / ".dsh"))
    if home
    for form in (os.path.abspath, os.path.realpath)
}))
_REAL_DSH_HOME_IN_TEXT = re.compile("|".join(re.escape(home) for home in _REAL_DSH_HOMES) + r"(?![\w.-])")
#: The real gh, when this machine has one.
_REAL_GH = shutil.which("gh")
_REAL_GH = os.path.realpath(_REAL_GH) if _REAL_GH else None

#: Events that name a path in their first argument, or in their first two.
_ONE_PATH = frozenset({
    "open", "os.listdir", "os.scandir", "os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.chown",
    "os.utime", "os.truncate", "shutil.rmtree", "glob.glob", "glob.glob/2",
})
_TWO_PATHS = frozenset({
    "os.rename", "os.link", "os.symlink", "shutil.copyfile", "shutil.copymode", "shutil.copystat",
    "shutil.copytree", "shutil.move",
})
_SPAWN = frozenset({"subprocess.Popen", "os.posix_spawn", "os.exec", "os.spawn", "os.system"})

#: Whether the current test is sealed, and what it reached while it was.
_SEAL: dict[str, Any] = {"home": False, "gh": False, "touched": []}


class SealBroken(PermissionError):
    """A test reached the person's DSH home or the real gh; the call is refused and the test fails."""


def _as_text(value: Any) -> str | None:
    if isinstance(value, int) or value is None:
        return None
    try:
        return os.fsdecode(os.fspath(value))
    except TypeError:
        return value if isinstance(value, str) else None


def _in_real_home(value: Any) -> bool:
    text = _as_text(value)
    if text is None:
        return False
    path = os.path.abspath(text)
    return any(path == home or path.startswith(home + os.sep) for home in _REAL_DSH_HOMES)


def _spawned(event: str, args: tuple[Any, ...]) -> tuple[list[Any], Any, dict[str, str] | None]:
    """The argv, working directory and environment a spawn event starts a child with."""
    if event == "subprocess.Popen":
        executable, argv, cwd, env = args
        argv = [argv] if isinstance(argv, (str, bytes, os.PathLike)) else list(argv or [])
        first = _as_text(argv[0]) if argv else None
        return ([executable] if executable and _as_text(executable) != first else []) + argv, cwd, env
    if event == "os.system":
        return [args[0]], None, None
    if event == "os.spawn":
        return [args[1], *list(args[2] or [])], None, args[3]
    return [args[0], *list(args[1] or [])], None, args[2]


def _less_shield_cover(argv: list[Any]) -> list[Any]:
    """``argv`` less the shield's list of paths to cover (`run_confine.shield`, the fifth
    argument after ``refactory-shield``): naming the person's DSH home there is what keeps
    the command out of it, not a use of it."""
    texts = [_as_text(part) for part in argv]
    if "refactory-shield" not in texts:
        return argv
    cover = texts.index("refactory-shield") + 5
    return [part for index, part in enumerate(argv) if index != cover]


def _runs_real_gh(argv: list[Any], env: dict[str, str] | None) -> bool:
    first = _as_text(argv[0]) if argv else None
    if not first or _REAL_GH is None:
        return False
    if os.sep not in first:
        found = shutil.which(first, path=(env if env is not None else os.environ).get("PATH"))
        first = found or first
    return os.path.realpath(first) == _REAL_GH


def _audit(event: str, args: tuple[Any, ...]) -> None:
    if not (_SEAL["home"] or _SEAL["gh"]) or (event not in _ONE_PATH and event not in _TWO_PATHS
                                              and event not in _SPAWN) or _SEAL.get("checking"):
        return
    _SEAL["checking"] = True
    try:
        _check(event, args)
    finally:
        _SEAL["checking"] = False


def _check(event: str, args: tuple[Any, ...]) -> None:
    if _SEAL["home"] and event in _ONE_PATH and args and _in_real_home(args[0]):
        reached = f"{event} {_as_text(args[0])}"
    elif _SEAL["home"] and event in _TWO_PATHS and (_in_real_home(args[0]) or _in_real_home(args[1])):
        reached = f"{event} {_as_text(args[0])} -> {_as_text(args[1])}"
    elif event in _SPAWN:
        argv, cwd, env = _spawned(event, args)
        if _SEAL["gh"] and _runs_real_gh(argv, env):
            reached = f"the real gh: {' '.join(str(_as_text(part)) for part in argv)}"
        elif _SEAL["home"] and (
            _in_real_home(cwd)
            or any(_REAL_DSH_HOME_IN_TEXT.search(_as_text(part) or "") for part in _less_shield_cover(argv))
            or any(_REAL_DSH_HOME_IN_TEXT.search(value) for name, value in
                   (env if env is not None else os.environ).items()
                   if "DSH" in name or name.startswith("REFACTORY"))
        ):
            reached = f"{event} with the real DSH home: {' '.join(str(_as_text(part)) for part in argv)}"
        else:
            return
    else:
        return
    _SEAL["touched"].append(reached)
    raise SealBroken(f"refactory tests are sealed: {reached}")


sys.addaudithook(_audit)


@pytest.fixture(scope="session")
def _real_gh_shim(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A `gh` first on PATH that refuses, and logs, every call that reaches it.

    The fake (`tests/fake_gh.py`, through the tests' own `bin` directories) is put
    before it on PATH, so only a call that would have reached the real gh lands here.
    """
    bin_dir = tmp_path_factory.mktemp("sealed-gh")
    log = bin_dir / "calls.log"
    shim = bin_dir / "gh"
    shim.write_text(
        "#!/bin/sh\n"
        f"echo \"gh $*\" >> {shlex.quote(str(log))}\n"
        "echo 'refactory tests: the real gh is sealed off; use the fake (tests/fake_gh.py)' >&2\n"
        "exit 1\n"
    )
    shim.chmod(0o755)
    return bin_dir, log


@pytest.fixture(autouse=True)
def _sealed(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    _real_gh_shim: tuple[Path, Path],
) -> Iterator[None]:
    """Give the test an empty DSH home of its own, and fail it if it reaches the real one or the real gh."""
    real_home = any(request.node.get_closest_marker(name) is not None
                    for name in ("needs_model_credential", "integration"))
    if not real_home:
        _seal_dsh_home(monkeypatch, tmp_path_factory.mktemp("dsh-home"))
    _watch(monkeypatch, _real_gh_shim, home=not real_home,
           gh=request.node.get_closest_marker("integration") is None)
    try:
        yield
    finally:
        _SEAL.update(home=False, gh=False)
    touched = _reached_outside(_real_gh_shim[1])
    if touched:
        pytest.fail("this test reached outside its sealed environment (dm-267, dm-271):\n  "
                    + "\n  ".join(touched), pytrace=False)


def _seal_dsh_home(patch: pytest.MonkeyPatch, home: Path) -> None:
    patch.setenv("DSH_HOME", str(home))
    patch.setenv("REFACTORY_MODEL_DSH_HOME", str(home))
    # Clear additional env vars that reference the real DSH home so spawned
    # subprocesses do not inherit paths the seal would catch.  DSH_PROFILE_DIR
    # and REFACTORY_WORKER_CONTEXT are set when running inside a DSH worker.
    for name in list(os.environ):
        if name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME"):
            continue  # already replaced above
        value = os.environ.get(name, "")
        if ("DSH" in name or name.startswith("REFACTORY")) and _REAL_DSH_HOMES and any(
            _REAL_DSH_HOME_IN_TEXT.search(value) for _ in [None] if value
        ):
            patch.delenv(name, raising=False)
    # Every run needs a model now, and refuses without one (dm-258). The sealed home
    # holds the choice a person who picked one in Settings → Models has, so a test
    # that starts a run starts it; a test of the refusal or of the first-run choice
    # asks for `no_model_choice`.
    from tests_support import store_model_choice

    store_model_choice(home)


def _watch(patch: pytest.MonkeyPatch, gh_shim: tuple[Path, Path], *, home: bool, gh: bool) -> None:
    """Put the gh shim first on PATH and watch the real home and gh from now on."""
    bin_dir, log = gh_shim
    patch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    _SEAL.update(home=home, gh=gh, touched=[], gh_log=log,
                 gh_logged=log.stat().st_size if log.exists() else 0)


def _reached_outside(log: Path) -> list[str]:
    """What the watch saw since `_watch`: real-home paths touched and real gh calls made."""
    touched = list(_SEAL["touched"])
    logged = _SEAL["gh_logged"]
    if log.exists() and log.stat().st_size > logged:
        with log.open() as calls:
            calls.seek(logged)
            touched += [f"the real gh: {line.strip()}" for line in calls if line.strip()]
    return list(dict.fromkeys(touched))


@pytest.fixture(scope="session")
def sealed_environment(_real_gh_shim: tuple[Path, Path]) -> Any:
    """For a fixture wider than one test (module or session scope), which is set up before
    the per-test isolation: ``with sealed_environment(root):`` gives what every test gets
    (`_isolate_refactory_home` and `_sealed`, under ``root``) and fails if the block reached
    the real home or the real gh."""
    @contextlib.contextmanager
    def sealed(root: Path) -> Iterator[None]:
        with pytest.MonkeyPatch.context() as patch:
            _isolate_home(patch, root / "refactory-home")
            (root / "dsh-home").mkdir(parents=True, exist_ok=True)
            _seal_dsh_home(patch, root / "dsh-home")
            _watch(patch, _real_gh_shim, home=True, gh=True)
            try:
                yield
            finally:
                _SEAL.update(home=False, gh=False)
            touched = _reached_outside(_real_gh_shim[1])
            if touched:
                pytest.fail("a shared fixture reached outside its sealed environment:\n  "
                            + "\n  ".join(touched), pytrace=False)

    return sealed


def _positive_seconds(value: str) -> float:
    """``--time-budget``'s type: a positive number of seconds."""
    import argparse
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {value!r}") from None
    if not seconds > 0:
        raise argparse.ArgumentTypeError(f"must be more than 0 seconds: {value!r}")
    return seconds


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="run slow tests that spawn a real DSH CEO run",
    )
    parser.addoption(
        "--run-structure-fuzz-long",
        action="store_true",
        default=False,
        help="run the long tier of the structure-edit invariant harness (thousands of "
             "edits, with spine runs); see docs/outer-loop.md",
    )
    parser.addoption(
        "--shard",
        default=None,
        metavar="I/N",
        help="run only shard I of N: test files packed by their CI durations "
             "(tests/ci_durations.json), so N parallel jobs together run every test once",
    )
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run tests marked @pytest.mark.slow (they run in nightly CI)",
    )
    parser.addoption(
        "--time-budget",
        type=_positive_seconds,
        default=None,
        metavar="SECONDS",
        help="fail any test whose call phase exceeds SECONDS unless it is marked @pytest.mark.slow "
             "(off by default; PR CI passes it in .github/workflows/ci.yml)",
    )
    parser.addoption(
        "--toolchain-gate",
        action="store_true",
        default=False,
        help=(
            "fail if a test marked `toolchain` did not run against its real "
            "external tool, and report what was verified"
        ),
    )


def _xdist_options(config: pytest.Config) -> None:
    workers = config.getoption("numprocesses", default=None)
    if workers not in (None, 0):
        dist = config.getoption("dist", default=None)
        if dist in (None, "no", "load"):
            config.option.dist = "loadscope"
        # Under --shard the collection order is longest scope first (_select_shard);
        # xdist's own reorder, by number of tests, would undo it.
        if config.option.dist == "loadscope" and _parse_shard(config) is not None:
            config.option.loadscopereorder = False


def pytest_configure(config: pytest.Config) -> None:
    _parse_shard(config)  # a malformed --shard stops here, before any collection
    # The gate reads each marked test's report in the controller, and xdist reports in
    # its workers, so under -n it would see nothing and pass a suite it never checked.
    if config.getoption("--toolchain-gate", default=False):
        workers = config.getoption("numprocesses", default=None)
        if workers not in (None, 0):
            raise pytest.UsageError(
                "--toolchain-gate runs in one process: it reads each test's report in the "
                "controller, and xdist reports in its workers. Re-run it with -n 0.")
    # Tests that share a global package registry (test_create, test_edit_design) collide
    # when pytest-xdist distributes individual test IDs from the same module across
    # workers.  ``loadscope`` keeps every test in the same module on one worker.
    _xdist_options(config)
    config.addinivalue_line(
        "markers", "integration: slow tests that spawn a real DSH CEO run"
    )
    config.addinivalue_line(
        "markers", "real_graphify: runs the machine's graphify (others never see it)"
    )
    config.addinivalue_line(
        "markers", "structure_fuzz_long: the structure-edit harness's long tier; runs only "
        "with --run-structure-fuzz-long"
    )
    config.addinivalue_line(
        "markers",
        "toolchain(name): needs a real external tool (lean, mathlib, sympy); "
        "checked by --toolchain-gate",
    )
    config.addinivalue_line(
        "markers",
        "needs_model_credential: needs a model credential the authoring sandbox "
        "accepts; the tests/model_credential.py hook skips it with a stated reason "
        "when this machine has none",
    )
    config.addinivalue_line(
        "markers",
        "no_integration: opt out of the integration skip for a test inside an "
        "integration-marked module; the test runs without --run-integration",
    )
    config.addinivalue_line(
        "markers",
        "slow: test exceeds the CI time budget and runs only in nightly",
    )
    config.addinivalue_line(
        "markers",
        "graph_reference: applies operators to graph data as the independent reference "
        "the code route is checked against (core_ops.on_graph_data); no run does",
    )


#: nodeid -> tool, for every test that declares it needs a real external tool.
#:
#: A skip is invisible: the suite goes green and says nothing about the path the
#: skipped test covered, which is how two real Lean/mathlib defects hid. The
#: marker is the one place the set is written down, and the gate below reads it,
#: so it is not a list that drifts from the tests it is about (issue #44).
_TOOLCHAIN: dict[str, str] = {}
#: nodeid -> ("passed" | "failed" | "skipped", reason)
_TOOLCHAIN_RESULT: dict[str, tuple[str, str]] = {}


#: Seconds each test file took in CI, and each test function of a long file
#: (`scripts/ci-durations.py` refreshes it), for `--shard`.
CI_DURATIONS = Path(__file__).resolve().parent / "ci_durations.json"


def _load_durations() -> dict[str, float]:
    import json

    try:
        return {str(k): float(v) for k, v in json.loads(CI_DURATIONS.read_text()).items()}
    except (OSError, ValueError):
        return {}


def _test_file(test: str) -> str:
    return test.split("::")[0].rsplit("/", 1)[-1]


def _function_key(test: str) -> str:
    """``file.py::[Class::]function``, parameter ids dropped: a test function as the
    durations file names it, the same whatever parametrizations this machine collects."""
    return "::".join([_test_file(test), *test.split("[", 1)[0].split("::")[1:]])


def _shard_plan(tests: list[str], shards: int,
                known: dict[str, float]) -> tuple[dict[str, int], dict[str, float]]:
    """Which shard (0-based) runs each test, and the seconds each is expected to take.

    The pieces are whole files, except a file the durations list function by function
    (one too long to sit on one worker), whose test functions are pieces of their own,
    each with all its parametrizations. A piece weighs what the durations file says,
    never what was collected, so a parametrization that exists on one runner and not
    another (a sandbox probe, a missing tool) cannot move any piece to another shard.
    Longest first, each piece goes to the least loaded shard, ties to the lowest. A file
    with no time counts as the median file, a listed file's function with no time as
    that file's median function. Every shard (and every xdist worker in it) computes the
    same plan, so together they run each test exactly once."""
    files_known = {k: v for k, v in known.items() if "::" not in k}
    split: dict[str, list[float]] = collections.defaultdict(list)
    for key, value in known.items():
        if "::" in key:
            split[key.split("::")[0]].append(value)
    timed = sorted(files_known.values())
    default = timed[len(timed) // 2] if timed else 1.0
    pieces: dict[str, list[str]] = {}
    size: dict[str, float] = {}
    for test in tests:
        name = _test_file(test)
        piece = _function_key(test) if name in split else name
        pieces.setdefault(piece, []).append(test)
    for piece in pieces:
        if "::" in piece:
            size[piece] = known.get(piece, statistics.median(split[piece.split("::")[0]]))
        else:
            size[piece] = files_known.get(piece, default)
    weight = {test: size[piece] / len(members)
              for piece, members in pieces.items() for test in members}
    loads = [0.0] * shards
    owner: dict[str, int] = {}
    for piece in sorted(pieces, key=lambda piece: (-size[piece], piece)):
        index = min(range(shards), key=lambda i: (loads[i], i))
        loads[index] += size[piece]
        owner.update((test, index) for test in pieces[piece])
    return owner, weight


def _longest_scope_first(tests: list[str], weight: dict[str, float]) -> list[str]:
    """``tests`` with xdist's scopes (a module's functions, or a class) longest first.

    xdist hands a free worker the next scope in collection order, so the long ones go
    out first and the short ones fill in at the end; a long file met last would run on
    after every other worker had finished. A scope keeps its tests in their order."""
    scope_seconds: collections.Counter[str] = collections.Counter()
    for test in tests:
        scope_seconds[test.rsplit("::", 1)[0]] += weight[test]
    position = {test: i for i, test in enumerate(tests)}
    return sorted(tests, key=lambda t: (-scope_seconds[t.rsplit("::", 1)[0]],
                                        t.rsplit("::", 1)[0], position[t]))


def _parse_shard(config: pytest.Config) -> tuple[int, int] | None:
    value = config.getoption("--shard", default=None)
    if not value:
        return None
    match = re.fullmatch(r"(\d+)/(\d+)", value)
    if not match or not 1 <= int(match[1]) <= int(match[2]):
        raise pytest.UsageError(f"--shard takes I/N with 1 <= I <= N, not {value!r}")
    return int(match[1]), int(match[2])


#: A test another shard runs: deselected here, but not a toolchain test that went unrun.
_OTHER_SHARD = pytest.StashKey[bool]()


def _select_shard(config: pytest.Config, items: list[pytest.Item]) -> None:
    parsed = _parse_shard(config)
    if parsed is None:
        return
    shard, shards = parsed
    owner, weight = _shard_plan([item.nodeid for item in items], shards, _load_durations())
    keep = [item for item in items if owner[item.nodeid] == shard - 1]
    dropped = [item for item in items if owner[item.nodeid] != shard - 1]
    for item in dropped:
        item.stash[_OTHER_SHARD] = True
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    order = {test: i for i, test in enumerate(
        _longest_scope_first([item.nodeid for item in keep], weight))}
    items[:] = sorted(keep, key=lambda item: order[item.nodeid])


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    _select_shard(config, items)
    for item in items:
        marker = item.get_closest_marker("toolchain")
        if marker is not None:
            _TOOLCHAIN[item.nodeid] = str(marker.args[0]) if marker.args else "unknown"
    if not config.getoption("--run-structure-fuzz-long", default=False):
        skip_long = pytest.mark.skip(
            reason="pass --run-structure-fuzz-long to run the structure-edit harness's long tier")
        for item in items:
            if "structure_fuzz_long" in item.keywords:
                item.add_marker(skip_long)
    if not config.getoption("--run-slow", default=False):
        skip_slow = pytest.mark.skip(
            reason="pass --run-slow to run slow tests; they run nightly")
        for item in items:
            if item.get_closest_marker("slow") is not None:
                item.add_marker(skip_slow)
    if config.getoption("--run-integration", default=False):
        return
    skip = pytest.mark.skip(reason="pass --run-integration to run DSH inner-loop tests")
    for item in items:
        if "integration" in item.keywords and "no_integration" not in item.keywords:
            item.add_marker(skip)


def pytest_deselected(items: list[pytest.Item]) -> None:
    """A deselected toolchain test did not run; `-k` must not hide it from the gate. One
    `--shard` leaves to another shard is not deselected from the suite."""
    for item in items:
        if item.stash.get(_OTHER_SHARD, False):
            continue
        marker = item.get_closest_marker("toolchain")
        if marker is not None:
            _TOOLCHAIN[item.nodeid] = str(marker.args[0]) if marker.args else "unknown"
            _TOOLCHAIN_RESULT[item.nodeid] = ("deselected", "")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Record what happened to each marked test, including the reason it skipped."""
    if report.nodeid not in _TOOLCHAIN:
        return
    if report.skipped:
        reason = ""
        if isinstance(report.longrepr, tuple) and len(report.longrepr) == 3:
            reason = str(report.longrepr[2])
        _TOOLCHAIN_RESULT[report.nodeid] = ("skipped", reason)
    elif report.failed:
        _TOOLCHAIN_RESULT[report.nodeid] = ("failed", "")
    elif report.when == "call" and report.passed:
        _TOOLCHAIN_RESULT[report.nodeid] = ("passed", "")


def _unverified() -> list[tuple[str, str, str, str]]:
    """Every marked test that did not pass, with its tool, outcome, and reason."""
    problems: list[tuple[str, str, str, str]] = []
    for nodeid, tool in sorted(_TOOLCHAIN.items()):
        outcome, reason = _TOOLCHAIN_RESULT.get(nodeid, ("not run", ""))
        if outcome not in ("passed", "failed"):
            problems.append((nodeid, tool, outcome, reason))
    return problems


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """The gate: a green suite that skipped a tool-dependent test is not a pass."""
    if not session.config.getoption("--toolchain-gate", default=False):
        return
    if _unverified():
        session.exitstatus = 1


def pytest_terminal_summary(
    terminalreporter: pytest.TerminalReporter, exitstatus: int, config: pytest.Config
) -> None:
    """Say which tool-dependent tests ran and which did not, whenever any are marked."""
    if not _TOOLCHAIN:
        return
    gated = config.getoption("--toolchain-gate", default=False)
    verified: dict[str, int] = {}
    for nodeid, tool in _TOOLCHAIN.items():
        if _TOOLCHAIN_RESULT.get(nodeid, ("", ""))[0] == "passed":
            verified[tool] = verified.get(tool, 0) + 1
    problems = _unverified()
    if not gated and not problems:
        return
    terminalreporter.write_sep("=", "toolchain gate")
    if verified:
        summary = ", ".join(f"{tool}: {count}" for tool, count in sorted(verified.items()))
        terminalreporter.write_line(f"verified against real tools: {summary}")
    if problems:
        terminalreporter.write_line(
            "UNVERIFIED: these tests need a real external tool and did not run:"
        )
        for nodeid, tool, outcome, reason in problems:
            terminalreporter.write_line(
                f"  [{tool}] {nodeid}: {outcome} -- {reason or 'no reason given'}"
            )
        terminalreporter.write_line(
            "a green suite here says nothing about the checker path; install the "
            "tools or accept that this machine did not verify it"
        )


# ── what a test that needs one of the sealed things is given instead ─────────────


@pytest.fixture
def fake_gh(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """`gh` as `tests/fake_gh.py`, logged out, over an empty GitHub (dm-271).

    What a test that plans a delivery reaches instead of the real GitHub: a design run
    asks gh who is logged in before it plans its pull request. Write a `login` file in
    the returned root to log it in.
    """
    from tests_support import stub

    base = tmp_path_factory.mktemp("fake-gh")
    root = base / "github"
    root.mkdir()
    stub(base / "bin", "gh", f'exec "{sys.executable}" "{Path(__file__).with_name("fake_gh.py")}" "$@"')
    monkeypatch.setenv("PATH", f"{base / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GH_ROOT", str(root))
    return root


@pytest.fixture
def no_model_choice() -> Path:
    """The test's DSH home with no model chosen: a first run on a fresh install (dm-258)."""
    from refactory_dsh import dsh_profile

    home = Path(os.environ["DSH_HOME"])
    assert os.path.realpath(home) not in _REAL_DSH_HOMES, "no_model_choice needs the sealed DSH home"
    dsh_profile.model_choice_path(home).unlink(missing_ok=True)
    return home


@pytest.fixture
def graph_profile_home(monkeypatch: pytest.MonkeyPatch) -> Path:
    """The test's DSH home with the `graph` profile install.sh leaves, linked to this checkout.

    What a test that starts the graph runtime needs, instead of the person's own profile
    (which, on a machine with several checkouts, is linked to another one).
    """
    from refactory_dsh.paths import REPO_ROOT
    from tests_support import graph_profile

    home = Path(os.environ["DSH_HOME"])
    assert os.path.realpath(home) not in _REAL_DSH_HOMES, "graph_profile_home needs the sealed DSH home"
    graph_profile(home, REPO_ROOT)
    return home


@pytest.fixture
def configured_model_home(monkeypatch: pytest.MonkeyPatch) -> Path:
    """The test's DSH home with a headless route whose key is stored, as a placeholder.

    What a test that passes the authoring credential check needs (dm-257: the check now
    reads the store), instead of the person's own credentials.
    """
    from tests_support import model_home_with_a_key

    home = Path(os.environ["DSH_HOME"])
    assert os.path.realpath(home) not in _REAL_DSH_HOMES, "configured_model_home needs the sealed DSH home"
    return model_home_with_a_key(home)


# ── per-test time budget (opt-in via --time-budget) ─────────────────────────────

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    """Fail a test whose call phase exceeds --time-budget unless it carries @pytest.mark.slow.

    The budget is off by default: design-run checks, local runs and the nightly job never
    get it. Only PR CI passes it, in ``.github/workflows/ci.yml`` (`design.CI_TIME_BUDGET_S`).
    """
    outcome = yield
    report: pytest.TestReport = outcome.get_result()
    if report.when != "call" or not report.passed:
        return
    budget = item.config.getoption("--time-budget", default=None)
    if budget is None:
        return
    if item.get_closest_marker("slow") is not None:
        return
    if report.duration > budget:
        report.outcome = "failed"
        report.longrepr = (
            f"Test took {report.duration:.1f}s, exceeding the {budget:g}s budget. "
            "Mark it @pytest.mark.slow or speed it up."
        )


# ── core_ops monkeypatch helper ──────────────────────────────────────────────


def patch_in_package(monkeypatch: pytest.MonkeyPatch, package: str, name: str,
                     value: Any) -> None:
    """Patch ``name`` on the module ``package`` and on every loaded module inside it
    that has an attribute ``name``.

    A pure-move split turns one module into a package whose submodules import each
    other's names directly, so a patch set only on the package (the old module path)
    is not seen by a caller in a submodule. Tests that sabotage a helper or constant
    to check that a safety net catches it use this, so the sabotage reaches every
    module that looks the name up. Monkeypatch undoes every patch at teardown.
    """
    import importlib
    import sys

    importlib.import_module(package)
    patched = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not (mod_name == package or mod_name.startswith(package + ".")):
            continue
        if name in getattr(mod, "__dict__", {}):
            monkeypatch.setattr(mod, name, value)
            patched.append(mod_name)
    assert patched, f"no module in {package} defines or imports {name!r}"


def patch_core_op(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    """``patch_in_package`` for ``refactory_dsh.nn.core_ops``."""
    patch_in_package(monkeypatch, "refactory_dsh.nn.core_ops", name, value)


def seed_candidate(mode: Any, mode_class: type | None = None) -> Any:
    """Create a Candidate with source from an anchorable mode."""
    import inspect

    from refactory_dsh.optim import Candidate

    cls = mode_class or type(mode)
    candidate = Candidate.from_state(mode.state_dict())
    src_path = inspect.getfile(cls)
    with open(src_path) as f:
        candidate.source = f.read()
    candidate.source_file = src_path
    candidate.class_name = cls.__name__
    mod_name = cls.__module__
    candidate.package = mod_name.rsplit(".", 1)[0] if "." in mod_name else ""
    return candidate


def adopt_as_code(state: dict[str, Any]) -> tuple[str, str, str]:
    """A test's hand-written graph as a mode's code: ``(source, class_name, package)``.

    The same conversion `refactory adopt` makes (``render_mode``, each knob's value its
    default). A test that starts from a graph literal makes it code once, here; from then
    on the candidate is that code and what it builds, never the literal."""
    from refactory_dsh.render_mode import render_build, render_declare

    source = (
        "from refactory_dsh import nn\n"
        "from refactory_dsh.nn.graph import Graph, Node\n"
        "from refactory_dsh.nn.knob import Knob\n\n\n"
        "class Adopted(nn.Mode):\n"
        '    name = "adopted"\n\n'
        f"{render_declare(state)}\n\n"
        f"{render_build(state)}\n"
    )
    return source, "Adopted", ""


def candidate_with_source(state: dict[str, Any]) -> Any:
    """A Candidate that IS code: ``state`` adopted as code (`adopt_as_code`), and the
    candidate's state what that code builds."""
    from refactory_dsh.code_edits import load_mode_from_source
    from refactory_dsh.optim import Candidate

    source, class_name, package = adopt_as_code(state)
    _, built = load_mode_from_source(source, class_name, package=package)
    candidate = Candidate.from_state(built)
    candidate.source = source
    candidate.source_file = ""
    candidate.class_name = class_name
    candidate.package = package
    return candidate