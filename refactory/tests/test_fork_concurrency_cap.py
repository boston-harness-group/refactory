"""Fork peers are capped at MAX_WORKERS on the walker; data-node parallelism is independent.

The spine caps fork peers at maxConcurrentNodes (tested in open.spec.ts
and data-parallel.spec.ts); both shipped profiles set it to 6, matching
the walker's MAX_WORKERS.  Data-node parallelism uses its own bound.

Overlap is measured with a file-based rendezvous: each op writes a start
marker, waits until the expected number of markers exist (or a timeout),
then writes an end marker.  "All N at once" tests set expected=N and a
generous timeout; "capped at C" tests set expected=C+1 and a short
timeout so each batch waits only until the timeout proves no more ops
can start.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from refactory_dsh.nn import Graph, Node
from refactory_dsh.nn.executor import execute
from refactory_dsh.nn.fork import MAX_WORKERS

DATA_PARALLELISM = MAX_WORKERS + 2


# ── rendezvous helpers ────────────────────────────────────────────────────

def _setup_rendezvous(monkeypatch, tmp_path, expected, timeout=20):
    rdv_dir = tmp_path / "rendezvous"
    rdv_dir.mkdir()
    monkeypatch.setenv("RENDEZVOUS_DIR", str(rdv_dir))
    monkeypatch.setenv("RENDEZVOUS_EXPECTED", str(expected))
    monkeypatch.setenv("RENDEZVOUS_TIMEOUT", str(timeout))
    return rdv_dir


def _peak_concurrency(rdv_dir: Path) -> int:
    events: list[tuple[float, int]] = []
    for f in rdv_dir.glob("*.start"):
        events.append((float(f.read_text()), 1))
    for f in rdv_dir.glob("*.end"):
        events.append((float(f.read_text()), -1))
    events.sort()
    current = peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


# ── op code generators ────────────────────────────────────────────────────

def _write_op(root: Path, pkg: str, name: str) -> None:
    """Write an op that participates in a file-based rendezvous."""
    pkg_dir = root / pkg
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").touch()
    (pkg_dir / f"{name}.py").write_text(
        "import glob, os, time\n"
        "def run(ctx):\n"
        "    rdv = os.environ.get('RENDEZVOUS_DIR', '')\n"
        "    if rdv:\n"
        "        expected = int(os.environ.get('RENDEZVOUS_EXPECTED', '1'))\n"
        "        timeout = float(os.environ.get('RENDEZVOUS_TIMEOUT', '20'))\n"
        "        start = time.monotonic()\n"
        "        with open(os.path.join(rdv, %r + '.start'), 'w') as f:\n"
        "            f.write(str(start))\n"
        "        deadline = start + timeout\n"
        "        while len(glob.glob(os.path.join(rdv, '*.start'))) < expected"
        " and time.monotonic() < deadline:\n"
        "            time.sleep(0.01)\n"
        "        end = time.monotonic()\n"
        "        with open(os.path.join(rdv, %r + '.end'), 'w') as f:\n"
        "            f.write(str(end))\n"
        "    return {%r: 'done'}\n" % (name, name, name)
    )


def _write_noop_op(root: Path, pkg: str, name: str) -> None:
    pkg_dir = root / pkg
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").touch()
    (pkg_dir / f"{name}.py").write_text(
        "def run(ctx):\n    return {%r: 'done'}\n" % name
    )


def _data_body_op(root: Path, pkg: str) -> str:
    """Write a per-item op that participates in a file-based rendezvous."""
    pkg_dir = root / pkg
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").touch()
    (pkg_dir / "body.py").write_text(
        "import glob, os, time\n"
        "def run(ctx):\n"
        "    item = ctx.read_json('current_item.json')\n"
        "    name = item.get('id', '?')\n"
        "    rdv = os.environ.get('RENDEZVOUS_DIR', '')\n"
        "    if rdv:\n"
        "        expected = int(os.environ.get('RENDEZVOUS_EXPECTED', '1'))\n"
        "        timeout = float(os.environ.get('RENDEZVOUS_TIMEOUT', '20'))\n"
        "        start = time.monotonic()\n"
        "        with open(os.path.join(rdv, name + '.start'), 'w') as f:\n"
        "            f.write(str(start))\n"
        "        deadline = start + timeout\n"
        "        while len(glob.glob(os.path.join(rdv, '*.start'))) < expected"
        " and time.monotonic() < deadline:\n"
        "            time.sleep(0.01)\n"
        "        end = time.monotonic()\n"
        "        with open(os.path.join(rdv, name + '.end'), 'w') as f:\n"
        "            f.write(str(end))\n"
        "    return {'counted': name}\n"
    )
    (pkg_dir / "report.py").write_text(
        "def run(ctx):\n    return {'best': '1.0'}\n"
    )
    return pkg


# ── graph builders ────────────────────────────────────────────────────────

def _fork_graph(pkg: str, peers: list[str]) -> Graph:
    g = Graph()
    g.add(Node("fork", "fork", targets=tuple(peers)))
    for t in peers:
        g.add(Node(t, "op", call=f"{pkg}.{t}:run", produces=(t,)))
    g.add(Node("sync", "join", sources=tuple(peers)))
    g.add(Node("final", "op", call=f"{pkg}.final:run", produces=("final",)))
    g.connect("fork", "sync")
    g.connect("sync", "final")
    return g


def _data_graph(pkg: str, n_items: int, parallelism: int) -> Graph:
    g = Graph()
    g.add(Node("items", "data",
               subgraph_entry="body", subgraph_exit="body",
               writes=("current_item.json",),
               produces=("item_scores",),
               inline_items=tuple({"id": str(i)} for i in range(n_items)),
               parallelism=parallelism))
    g.add(Node("body", "op", call=f"{pkg}.body:run",
               reads=("current_item.json",), produces=("counted",)))
    g.add(Node("report", "op", call=f"{pkg}.report:run",
               produces=("best",)))
    g.connect("items", "report")
    return g


# ── fork cap tests ────────────────────────────────────────────────────────

def test_walker_fork_peers_capped_at_max_workers(tmp_path, monkeypatch):
    """A fork with more peers than the cap never exceeds the cap."""
    import refactory_dsh.nn.fork as fork_mod
    cap = 2
    monkeypatch.setattr(fork_mod, "MAX_WORKERS", cap)

    rdv_dir = _setup_rendezvous(monkeypatch, tmp_path, expected=cap + 1, timeout=3)

    pkg = f"forkops_{uuid.uuid4().hex[:8]}"
    peer_names = [f"p{i}" for i in range(cap + 2)]
    for name in peer_names:
        _write_op(tmp_path, pkg, name)
    _write_noop_op(tmp_path, pkg, "final")
    monkeypatch.syspath_prepend(str(tmp_path))

    graph = _fork_graph(pkg, peer_names)
    result = execute(graph, tmp_path / "run", max_steps=50, enforce_writes=False)
    assert result.exit_ok, result.error

    peak = _peak_concurrency(rdv_dir)
    assert peak == cap, f"expected peak {cap}, got {peak}"


def test_mutation_raising_max_workers_allows_more_concurrent(tmp_path, monkeypatch):
    """Mutation check: removing the cap lets all peers run at once."""
    import refactory_dsh.nn.fork as fork_mod
    monkeypatch.setattr(fork_mod, "MAX_WORKERS", 10)

    n_peers = 4
    rdv_dir = _setup_rendezvous(monkeypatch, tmp_path, expected=n_peers, timeout=20)

    pkg = f"forkops_{uuid.uuid4().hex[:8]}"
    peer_names = [f"p{i}" for i in range(n_peers)]
    for name in peer_names:
        _write_op(tmp_path, pkg, name)
    _write_noop_op(tmp_path, pkg, "final")
    monkeypatch.syspath_prepend(str(tmp_path))

    graph = _fork_graph(pkg, peer_names)
    result = execute(graph, tmp_path / "run", max_steps=50, enforce_writes=False)
    assert result.exit_ok, result.error

    peak = _peak_concurrency(rdv_dir)
    assert peak == n_peers, f"expected all {n_peers} concurrent, got {peak}"


def test_spine_profiles_set_max_concurrent_nodes():
    """Both shipped profile YAMLs set maxConcurrentNodes to MAX_WORKERS."""
    repo = Path(__file__).resolve().parents[2]
    ceo = repo / "packages" / "bundle" / "refactory" / "presets" / "ceo.patch.yml"
    cordis = repo / "packages" / "bundle" / "graph" / "cordis.patch.yml"
    for path in (ceo, cordis):
        text = path.read_text()
        assert f"maxConcurrentNodes: {MAX_WORKERS}" in text, (
            f"{path.name} missing maxConcurrentNodes: {MAX_WORKERS}"
        )


# ── data-node parallelism is independent of MAX_WORKERS ──────────────────

def test_walker_data_parallelism_exceeds_max_workers(tmp_path, monkeypatch):
    """A data node with parallelism > MAX_WORKERS reaches full parallelism."""
    rdv_dir = _setup_rendezvous(
        monkeypatch, tmp_path, expected=DATA_PARALLELISM, timeout=20,
    )

    pkg = f"dataops_{uuid.uuid4().hex[:8]}"
    _data_body_op(tmp_path, pkg)
    monkeypatch.syspath_prepend(str(tmp_path))

    graph = _data_graph(pkg, n_items=DATA_PARALLELISM, parallelism=DATA_PARALLELISM)
    result = execute(graph, tmp_path / "run", max_steps=200, enforce_writes=False)
    assert result.exit_ok, result.error

    peak = _peak_concurrency(rdv_dir)
    assert peak == DATA_PARALLELISM, (
        f"expected peak {DATA_PARALLELISM}, got {peak}; "
        "data parallelism must not be capped by the fork cap"
    )


def test_mutation_capping_data_at_max_workers_fails(tmp_path, monkeypatch):
    """Mutation: capping data parallelism at MAX_WORKERS limits the peak."""
    import refactory_dsh.nn.data_parallel as dp_mod

    original = dp_mod.run_data_concurrent
    def capped_run(executor, node, items, task, parallelism, **kwargs):
        return original(executor, node, items, task,
                        min(parallelism, MAX_WORKERS), **kwargs)
    monkeypatch.setattr(dp_mod, "run_data_concurrent", capped_run)

    rdv_dir = _setup_rendezvous(
        monkeypatch, tmp_path, expected=MAX_WORKERS + 1, timeout=3,
    )

    pkg = f"dataops_{uuid.uuid4().hex[:8]}"
    _data_body_op(tmp_path, pkg)
    monkeypatch.syspath_prepend(str(tmp_path))

    graph = _data_graph(pkg, n_items=DATA_PARALLELISM, parallelism=DATA_PARALLELISM)
    result = execute(graph, tmp_path / "run", max_steps=200, enforce_writes=False)
    assert result.exit_ok, result.error

    peak = _peak_concurrency(rdv_dir)
    assert peak == MAX_WORKERS, (
        f"expected peak {MAX_WORKERS} (capped), got {peak}"
    )
