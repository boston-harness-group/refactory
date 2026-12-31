"""Git on a clone an agent session could write, run so that nothing in the clone configures it.

An agent that works in a clone (`workspace.py`, ``kind: clone``) may write the whole clone,
its ``.git`` and its ``.gitattributes`` and ``.gitmodules`` too: its sandbox lets it write
the folder. Git reads its configuration, and the programs it may start, from the git
directory it runs in, from the attributes in the tree, and from any repository nested in
the tree. Refactory runs git in the clone after the session, outside its sandbox and with
the run's own environment: to collect its change (`workspace.derive_emission`), to check its
stash (`attempt_guard.stash_refusal`), to prepare it for the next dispatch (`clones.prepare`,
`worktree.ensure_environment`) and to tell a paused step what it had changed
(`interruption.workspace_changes`). So every such command runs here, and runs:

- **with a git directory refactory made** (`held`). It is made for each use in the folder
  that holds the clone, the run's, which the session's sandbox does not reach (it is rooted
  at the clone). It holds a config refactory writes, with only the clone's settings that say
  how its files are read and its state is kept (`SETTINGS`), never one that names a program,
  another config or another folder; and a copy of the clone's state (`STATE_FILES`,
  `STATE_DIRS`, ``info/exclude``): HEAD, the index, the refs and their logs, a merge in
  progress. Each entry is opened without following a link, and a link, or a ``.git`` that is
  not a folder, is refused. Git is given that directory and the clone as its work tree, and
  reads and writes the clone's objects where they are (``GIT_OBJECT_DIRECTORY``): objects
  are data, named by their content. What git changed in the state is put back into the
  clone's ``.git`` afterwards, again without following a link, so the agent's next session
  finds its clone as git in place would have left it;
- **with no configuration from outside** that directory and its command line (`isolated`):
  not the system's or the person's config or attributes, nor settings passed down in this
  process's environment. So no filter, diff or merge driver is defined for an attribute in
  the tree to pick. Of the person's own config files only two things are carried
  (`carried`), as git's global config: their line-ending settings, and the stock git-lfs
  filter, with git-lfs named by the absolute path it resolves to outside the clone;
- **told on its command line to start no helper** (`OVERRIDES`, and `OPTIONS` for each
  subcommand): no hook, no file-system monitor, no external diff or text conversion, no
  transport, no signature check, no automatic maintenance;
- **without looking inside a nested repository**, which git does by running git there, with
  that repository's own configuration: a diff or a status records a nested repository by
  the commit it is at (``--ignore-submodules=dirty``), and `Held.add`, whose ``git add`` has
  no such option, records one with ``update-index``.

A caller that runs inside the session's own sandbox (``refactory-targeted-tests``,
`targeted_tests`) uses `in_place`: git runs in the clone's own git directory, which the
session could write anyway, with the same environment and options.
"""

from __future__ import annotations

import functools
import os
import pwd
import shlex
import shutil
import stat
import subprocess
import tempfile
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from refactory_dsh import git_exe
from refactory_dsh.git_hooks import NO_HOOKS

#: The files of a git directory that are the repository's state, copied to the git
#: directory refactory runs git through and put back when git changed them.
STATE_FILES = ("HEAD", "ORIG_HEAD", "MERGE_HEAD", "MERGE_MSG", "MERGE_MODE", "AUTO_MERGE",
               "CHERRY_PICK_HEAD", "REVERT_HEAD", "packed-refs", "index", "shallow")
#: A split index's shared part (``sharedindex.<hash>``), state as the index is.
SHARED_INDEX = "sharedindex."
#: The folders of a git directory that are state, whole: the refs, their logs, a reftable.
STATE_DIRS = ("refs", "logs", "reftable")

#: The settings of a clone's own config its git directory keeps: how git reads its files
#: (the file system's case and modes, line endings, a file of ignore patterns) and keeps its
#: state (the formats, the reflogs). None names a program to run, a config to include, or a
#: folder to work or look in.
SETTINGS = frozenset({
    "core.repositoryformatversion", "core.filemode", "core.symlinks", "core.ignorecase",
    "core.precomposeunicode", "core.logallrefupdates", "core.excludesfile", "core.autocrlf",
    "core.eol", "core.safecrlf", "core.checkstat", "core.trustctime", "core.untrackedcache",
    "core.splitindex", "core.quotepath", "extensions.objectformat", "extensions.refstorage",
    "index.version", "index.skiphash", "i18n.commitencoding", "i18n.logoutputencoding",
})

#: What the config refactory writes always says: a work tree is given, no hook runs, no
#: file-system monitor is asked.
_FIXED = (("core", "bare", "false"), ("core", "hooksPath", "/dev/null"), ("core", "fsmonitor", "false"))

#: What every git command on a clone is told, over any config: run no hook, ask no
#: file-system monitor, read no attributes file outside the tree, recurse into no
#: submodule, use no transport (no lazy fetch, no submodule's clone), check no signature,
#: start no automatic maintenance. Git passes these on to any git it starts.
OVERRIDES = (*NO_HOOKS, "-c", "core.fsmonitor=false", "-c", f"core.attributesFile={os.devnull}",
             "-c", "submodule.recurse=false", "-c", "protocol.allow=never", "-c", "log.showSignature=false",
             "-c", "gc.auto=0", "-c", "maintenance.auto=false")

#: The options each subcommand is given, after its name: a diff starts no external diff or
#: text conversion program, and a diff, a status and an index refresh never look inside a
#: nested repository's working tree (git would run git there to see whether it changed);
#: the commit one is at is still compared.
OPTIONS = {"diff": ("--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty"),
           "status": ("--ignore-submodules=dirty",),
           "update-index": ("--ignore-submodules",)}

#: The environment every git command on a clone runs with (`isolated`): no system or
#: global config, no system attributes, no object fetched on demand.
ISOLATION = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_ATTR_NOSYSTEM": "1",
             "GIT_NO_LAZY_FETCH": "1"}

#: Variables that would hand git configuration, attributes or a program from this process's
#: environment (``GIT_CONFIG_KEY_<n>`` and ``GIT_CONFIG_VALUE_<n>`` go with the count).
_OUTSIDE = ("GIT_CONFIG", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT",
            "GIT_ATTR_SOURCE", "GIT_EXTERNAL_DIFF")

#: The most a clone's config may hold; git writes nothing near it.
MAX_CONFIG_BYTES = 1 << 20

#: Variables that would send git to another git directory, objects or work tree than the
#: ones it is given.
_REDIRECTS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY",
              "GIT_ALTERNATE_OBJECT_DIRECTORIES")

#: The mode git records a nested repository under (a gitlink).
_GITLINK = "160000"

#: The line-ending settings carried from the person's own git config (`carried`). Git reads
#: them as its global config, so the clone's own (`SETTINGS`) win over them, as a
#: repository's config wins over the global one.
LINE_ENDINGS = ("core.autocrlf", "core.eol", "core.safecrlf")

#: The filter ``git lfs install`` writes into the person's config, exactly. It is carried with
#: git-lfs named by the absolute path it resolves to (`carried`); any other ``filter.lfs``
#: setting there, or a git-lfs inside the clone or its run, and none of it is.
LFS_FILTER = (("filter.lfs.clean", "git-lfs clean -- %f"), ("filter.lfs.smudge", "git-lfs smudge -- %f"),
              ("filter.lfs.process", "git-lfs filter-process"), ("filter.lfs.required", "true"))

#: The file of refactory's git directory that holds what is carried, given to git as its
#: global config.
PERSON_CONFIG = "person.gitconfig"


def isolated(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` for a git command that takes no configuration from outside its git directory
    and command line (`ISOLATION`, less `_OUTSIDE`)."""
    kept = {name: value for name, value in env.items()
            if name not in _OUTSIDE and not name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))}
    return {**kept, **ISOLATION}


def _with_options(args: tuple[str, ...]) -> list[str]:
    """``args`` with `OPTIONS` given to its subcommand, right after its name."""
    at = git_exe.subcommand_at(args)
    if at is None:
        return list(args)
    return [*args[:at + 1], *OPTIONS.get(args[at], ()), *args[at + 1:]]


@dataclass
class Held:
    """A clone and the git directory refactory runs git through for it (`held`), or none
    (`in_place`), when the caller is inside the clone's own sandbox."""

    repo: Path
    git_dir: Path | None
    ran: bool = False
    #: What is carried from the person's own config (`carried`), given as git's global config.
    person: Path | None = None

    def run(self, *args: str, env: Mapping[str, str] | None = None, timeout: float = 300,
            text: bool = False) -> subprocess.CompletedProcess:
        """``git *args`` in the clone, as `subprocess.run` returns it."""
        run_env = isolated(os.environ if env is None else env)
        if self.person is not None:
            run_env["GIT_CONFIG_GLOBAL"] = str(self.person)
        for name in _REDIRECTS:
            run_env.pop(name, None)
        command = [git_exe.program(*args, env=run_env), *OVERRIDES]
        if self.git_dir is not None:
            run_env["GIT_OBJECT_DIRECTORY"] = str(self.repo / ".git" / "objects")
            command += [f"--git-dir={self.git_dir}", f"--work-tree={self.repo}"]
            self.ran = True
        return subprocess.run([*command, "-C", str(self.repo), *_with_options(args)], capture_output=True,
                              timeout=timeout, env=run_env, text=text)

    def git(self, *args: str, env: Mapping[str, str] | None = None, literal: bool = True) -> str:
        """What ``git *args`` prints in the clone, as `worktree.git` gives it; a failure is
        refused in git's own words. Its paths are literal unless ``literal`` is False."""
        run_env = {**(os.environ if env is None else env), "GIT_LITERAL_PATHSPECS": "1" if literal else "0"}
        try:
            result = self.run(*args, env=run_env, text=True)
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"git {' '.join(args)} could not run in {self.repo}: {error}") from error
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise ValueError(f"git {' '.join(args)} failed in {self.repo}: {detail}")
        return result.stdout

    def add(self, *paths: str, options: tuple[str, ...] = (), env: Mapping[str, str] | None = None) -> None:
        """``git add -A -- <paths>`` (each a path in the clone, or ``.``), with ``options``
        before ``add``. A nested repository in the index whose folder is a repository
        (``<path>/.git``) is left out of the `add`, which would run git inside it to ask
        whether its working tree changed, and is recorded at the commit it is at by
        ``update-index``, which only reads that commit: the index ends as `add` leaves it."""
        listing = self.git(*options, "ls-files", "-s", "-z", env=env)
        nested = sorted({entry.split("\t", 1)[1] for entry in listing.split("\0")
                         if entry.startswith(f"{_GITLINK} ") and "\t" in entry})
        nested = [name for name in nested
                  if any(path == "." or name == path or name.startswith(path.rstrip("/") + "/") for path in paths)
                  and os.path.lexists(self.repo / name / ".git")]
        self.git(*options, "add", "-A", "--", *(path if path == "." else f":(top,literal){path}" for path in paths),
                 *(f":(top,literal,exclude){name}" for name in nested), env=env, literal=False)
        if nested:
            self.git(*options, "update-index", "--add", "--remove", "--", *nested, env=env)


@contextmanager
def held(repo: Path) -> Iterator[Held]:
    """The clone at ``repo`` with a git directory of refactory's for the block (see the
    module docstring); what git changed in its state is put back when the block ends.
    Raises ValueError when the clone's git directory is not one git made: not a folder, a
    link, or a config git could not have written."""
    repo = Path(repo).absolute()
    folder = Path(tempfile.mkdtemp(prefix=f".{repo.name}.git-", dir=repo.parent))
    try:
        try:
            before = _take(repo, folder)
        except OSError as error:
            raise ValueError(f"the clone's git state in {repo} cannot be read: {error}") from error
        place = Held(repo, folder, person=_write_person(folder / PERSON_CONFIG, repo))
        try:
            yield place
        finally:
            if place.ran:
                _put_back(repo, folder, before)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@contextmanager
def in_place(repo: Path) -> Iterator[Held]:
    """The clone at ``repo`` with git run in its own git directory: only for a caller that
    runs inside the clone's own sandbox."""
    with tempfile.TemporaryDirectory(prefix="refactory-git-") as scratch:
        yield Held(Path(repo), None, person=_write_person(Path(scratch) / PERSON_CONFIG, Path(repo)))


def run(repo: Path, *args: str, env: Mapping[str, str] | None = None,
        timeout: float = 300) -> subprocess.CompletedProcess:
    """One git command in the clone at ``repo`` (`held`), as `subprocess.run` returns it."""
    with held(repo) as place:
        return place.run(*args, env=env, timeout=timeout)


def git(repo: Path, *args: str, env: Mapping[str, str] | None = None) -> str:
    """`worktree.git` for a clone an agent session could write: one command (`held`)."""
    with held(repo) as place:
        return place.git(*args, env=env)


def add(repo: Path, *paths: str, env: Mapping[str, str] | None = None) -> None:
    """`Held.add` in the clone at ``repo``: one use (`held`)."""
    with held(repo) as place:
        place.add(*paths, env=env)


# ── the git directory refactory makes ─────────────────────────────────────────

def _refused(repo: Path, parts: tuple[str, ...], why: str) -> ValueError:
    return ValueError(f"{repo}/{'/'.join(parts)} {why}, so git is not run in the clone: refactory reads "
                      "a clone only through what git itself keeps there")


def _entry(directory: int, repo: Path, parts: tuple[str, ...]) -> int | None:
    """A descriptor for ``.git/<parts>`` of the clone, never through a link; None when absent."""
    from refactory_dsh.workspace import _Linked, _open_beneath

    try:
        return _open_beneath(directory, parts)
    except _Linked:
        raise _refused(repo, (".git", *parts), "is a link") from None


def _take(repo: Path, folder: Path) -> dict[str, bytes]:
    """Fill ``folder`` as the clone's git directory: refactory's config and a copy of the
    clone's state. Returns that state, by its path in ``folder``."""
    from refactory_dsh.workspace import _Linked, _copy_dir_beneath, _copy_file, _open_beneath

    root = os.open(repo, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            dot = _open_beneath(root, (".git",))
        except _Linked:
            raise _refused(repo, (".git",), "is a link") from None
        if dot is None:
            raise _refused(repo, (".git",), "is missing")
        try:
            if not stat.S_ISDIR(os.fstat(dot).st_mode):
                raise _refused(repo, (".git",), "is not a folder")
            _write_config(folder, _settings(dot, repo, folder))
            objects = _entry(dot, repo, ("objects",))
            if objects is None:
                raise _refused(repo, (".git", "objects"), "is missing")
            try:
                if not stat.S_ISDIR(os.fstat(objects).st_mode):
                    raise _refused(repo, (".git", "objects"), "is not a folder")
            finally:
                os.close(objects)
            names = [*STATE_FILES, *sorted(name for name in os.listdir(dot) if name.startswith(SHARED_INDEX))]
            for name in [*names, *STATE_DIRS, "info/exclude"]:
                parts = tuple(name.split("/"))
                fd = _entry(dot, repo, parts)
                if fd is None:
                    continue
                try:
                    mode = os.fstat(fd).st_mode
                    destination = folder.joinpath(*parts)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if name in STATE_DIRS and stat.S_ISDIR(mode):
                        try:
                            _copy_dir_beneath(fd, destination, refuse_links=True)
                        except _Linked:
                            raise _refused(repo, (".git", name), "holds a link") from None
                    elif name not in STATE_DIRS and stat.S_ISREG(mode):
                        _copy_file(fd, destination)
                        # Git tells a file changed within the same tick as the index was
                        # written by the index's own time, so the copy keeps it.
                        found = os.fstat(fd)
                        os.utime(destination, ns=(found.st_atime_ns, found.st_mtime_ns))
                    else:
                        raise _refused(repo, (".git", *parts), "is not what git keeps there")
                finally:
                    os.close(fd)
        finally:
            os.close(dot)
    finally:
        os.close(root)
    (folder / "refs").mkdir(exist_ok=True)
    return _state(folder)


def _settings(dot: int, repo: Path, folder: Path) -> list[tuple[str, str]]:
    """The clone's config settings in `SETTINGS`, in its order, read without its includes."""
    from refactory_dsh.workspace import _copy_file

    fd = _entry(dot, repo, ("config",))
    if fd is None:
        return []
    copy = folder / "clone-config"
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode) or found.st_size > MAX_CONFIG_BYTES:
            raise _refused(repo, (".git", "config"), "is not a config git wrote")
        _copy_file(fd, copy)
    finally:
        os.close(fd)
    try:
        listed = _listed(copy, folder)
    finally:
        copy.unlink(missing_ok=True)
    if listed is None:
        raise _refused(repo, (".git", "config"), "cannot be read as a config")
    return [(key, value) for key, value in listed if key in SETTINGS]


def _listed(path: Path, cwd: Path) -> list[tuple[str, str]] | None:
    """The settings of the config file at ``path``, in its order, read without its includes
    and with no other config; None when git cannot read it."""
    env = {name: value for name, value in isolated(os.environ).items() if name not in _REDIRECTS}
    env["GIT_CEILING_DIRECTORIES"] = str(cwd.parent)
    listed = subprocess.run([git_exe.git(env), "config", "--file", str(path), "--no-includes", "--null",
                             "--list"], capture_output=True, timeout=60, cwd=cwd, env=env)
    if listed.returncode != 0:
        return None
    settings = []
    for entry in listed.stdout.decode("utf-8", errors="surrogateescape").split("\0"):
        key, said, value = entry.partition("\n")
        value = value if said else "true"  # a key without a value is a true boolean
        if key and value.isprintable():
            settings.append((key, value))
    return settings


def _write_config(folder: Path, settings: list[tuple[str, str]]) -> None:
    _write_settings(folder / "config",
                    [*settings, *((f"{section}.{name}", value) for section, name, value in _FIXED)])


def _write_settings(path: Path, settings: list[tuple[str, str]]) -> None:
    """A git config file at ``path`` holding ``settings``, each ``section[.subsection].name``."""
    def quoted(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"')

    sections: dict[tuple[str, str], list[str]] = {}
    for key, value in settings:
        head, _, name = key.rpartition(".")
        section, _, subsection = head.partition(".")
        sections.setdefault((section, subsection), []).append(f'\t{name} = "{quoted(value)}"\n')
    path.write_text("".join((f'[{section} "{quoted(subsection)}"]\n' if subsection else f"[{section}]\n")
                            + "".join(lines) for (section, subsection), lines in sections.items()))


# ── what is carried from the person's own config ──────────────────────────────

def _person_home() -> Path | None:
    """The person's home, from their account: never ``HOME``, which an environment can move.
    None when the account has no entry (a container's or a sandbox's user)."""
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        return None


@dataclass(frozen=True)
class _Personal:
    """What the person's own config files may carry (`LINE_ENDINGS`, ``filter.lfs``): each
    file's real path and those settings, in the order git reads the files, and the git-lfs
    refactory's PATH names (its absolute entries only)."""

    files: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    git_lfs: str | None


@functools.lru_cache(maxsize=8)
def _personal(home: str | None, config_home: str, search: str) -> _Personal:
    """`_Personal` for the person's ``home``, ``XDG_CONFIG_HOME`` and refactory's PATH: read
    once a process, never from a clone."""
    base = Path(config_home) if os.path.isabs(config_home) else Path(home) / ".config" if home else None
    files = []
    for path in (base and base / "git" / "config", home and Path(home) / ".gitconfig"):  # the later wins
        listed = _listed(path, Path(os.sep)) if path and os.path.isfile(path) else None
        if listed:
            files.append((os.path.realpath(path), tuple(
                (key, value) for key, value in listed if key in LINE_ENDINGS or key.startswith("filter.lfs."))))
    absolute = os.pathsep.join(entry for entry in search.split(os.pathsep) if entry and os.path.isabs(entry))
    return _Personal(tuple(files), shutil.which("git-lfs", path=absolute) if absolute else None)


def carried(repo: Path) -> list[tuple[str, str]]:
    """What of the person's own git config git on the clone at ``repo`` is given: their
    line-ending settings (`LINE_ENDINGS`), and the stock git-lfs filter (`LFS_FILTER`) with
    git-lfs named by its absolute path. Read from ``~/.gitconfig`` of their account and
    ``$XDG_CONFIG_HOME/git/config``, never from a file, nor run a git-lfs, inside the clone
    or the run it is in."""
    from refactory_dsh.workspace import ROOT

    clone = Path(os.path.realpath(repo))
    run = next((ancestor for ancestor in clone.parents if clone.is_relative_to(ancestor / ROOT)), clone.parent)
    fenced = (str(clone), str(run))

    def outside(path: str) -> bool:
        real = os.path.realpath(path)
        return not any(real == fence or real.startswith(fence + os.sep) for fence in fenced)

    home = _person_home()
    personal = _personal(home and str(home), os.environ.get("XDG_CONFIG_HOME", ""),
                         os.environ.get("PATH", os.defpath))
    found = [entry for path, settings in personal.files if outside(path) for entry in settings]
    given = {key: value for key, value in found if key in LINE_ENDINGS}
    lfs = {(key, value) for key, value in found if key.startswith("filter.lfs.")}
    program = personal.git_lfs
    if lfs == set(LFS_FILTER) and program is not None and outside(program) and program.isprintable():
        given.update((key, value.replace("git-lfs", shlex.quote(program), 1)) for key, value in LFS_FILTER)
    return list(given.items())


def _write_person(path: Path, repo: Path) -> Path | None:
    """`carried` for the clone at ``repo``, written as a config file at ``path``; None, and
    no file, when nothing is carried."""
    given = carried(repo)
    if not given:
        return None
    _write_settings(path, given)
    return path


def _state(folder: Path) -> dict[str, bytes]:
    """Every state file in the git directory ``folder`` (refactory's), by its path there."""
    found: dict[str, bytes] = {}
    for name in sorted(os.listdir(folder)):
        path = folder / name
        if (name in STATE_FILES or name.startswith(SHARED_INDEX)) and path.is_file():
            found[name] = path.read_bytes()
        elif name in STATE_DIRS and path.is_dir():
            for directory, _dirs, files in os.walk(path):
                for file in files:
                    if not file.endswith(".lock"):
                        full = Path(directory) / file
                        found[full.relative_to(folder).as_posix()] = full.read_bytes()
    return found


# ── putting the state back ────────────────────────────────────────────────────

def _put_back(repo: Path, folder: Path, before: dict[str, bytes]) -> None:
    """Make the clone's ``.git`` hold what git changed in ``folder``'s state since ``before``:
    each file written whole, with the time git wrote it, and renamed into place, each
    removed one unlinked, never through a link."""
    after = _state(folder)
    changed = [name for name, data in after.items() if before.get(name) != data]
    removed = sorted(set(before) - set(after))
    if not changed and not removed:
        return
    root = os.open(repo, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            dot = os.open(".git", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
        except OSError:
            raise _refused(repo, (".git",), "is no longer a folder") from None
        try:
            for name in changed:
                _write_beneath(dot, repo, tuple(name.split("/")), after[name],
                               folder.joinpath(name).stat().st_mtime_ns)
            for name in removed:
                _remove_beneath(dot, tuple(name.split("/")))
        except OSError as error:
            raise ValueError(f"git's state could not be put back into {repo}/.git: {error}") from error
        finally:
            os.close(dot)
    finally:
        os.close(root)


def _directory_beneath(dot: int, repo: Path, parts: tuple[str, ...], *, make: bool) -> int | None:
    """A descriptor for the folder ``.git/<parts>``, each name opened without following a
    link, made when ``make`` and absent; None when absent and not made."""
    parent = os.dup(dot)
    try:
        for index, part in enumerate(parts):
            try:
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            except FileNotFoundError:
                if not make:
                    return None
                os.mkdir(part, dir_fd=parent)
                fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            except OSError:
                raise _refused(repo, (".git", *parts[:index + 1]), "is a link or a file") from None
            os.close(parent)
            parent = fd
        found, parent = parent, -1
        return found
    finally:
        if parent >= 0:
            os.close(parent)


def _write_beneath(dot: int, repo: Path, parts: tuple[str, ...], data: bytes, written_ns: int) -> None:
    directory = _directory_beneath(dot, repo, parts[:-1], make=True)
    assert directory is not None
    try:
        pending = f".{parts[-1]}.{uuid.uuid4().hex}.tmp"
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644, dir_fd=directory)
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
            os.utime(fd, ns=(written_ns, written_ns))
        finally:
            os.close(fd)
        os.replace(pending, parts[-1], src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        os.close(directory)


def _remove_beneath(dot: int, parts: tuple[str, ...]) -> None:
    try:
        directory = _directory_beneath(dot, Path(), parts[:-1], make=False)
    except ValueError:
        return  # under a link or a file now: nothing of git's to remove there
    if directory is None:
        return
    try:
        os.unlink(parts[-1], dir_fd=directory)
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        pass
    finally:
        os.close(directory)
