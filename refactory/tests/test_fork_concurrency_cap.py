"""Fork peers are capped at MAX_WORKERS on the walker; data-node parallelism is independent.

The spine caps fork peers at maxConcurrentNodes (tested in open.spec.ts
and data-parallel.spec.ts); both shipped profiles set it to 6, matching
the walker's MAX_WORKERS. Data-node parallelism uses its own bound.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

from refactory_dsh.nn import Graph, Node
from refactory_dsh.nn.executor import execute
from refactory_dsh.nn.fork import MAX_WORKERS

DATA_PARALLELISM = MAX_WORKERS + 2


def _write_op(root: Path, pkg: str, name: str) -> None:
    """Write a timing op into <root>/<pkg>/<name>.py."""
    pkg_dir = root / pkg
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").touch()
    (pkg_dir / f"{name}.py").write_text(
        "import json, time, os, fcntl\n"
        "def run(ctx):\n"
        "    log = os.environ.get('CONC_LOG', '')\n"
        "    if log:\n"
        "        entry = json.dumps({'name': %r, 'start': time.monotonic()})\n"
        "        time.sleep(0.05)\n"
        "        end = json.dumps({'name': %r, 'end': time.monotonic()})\n"
        "        with open(log, 'a') as f:\n"
        "            fcntl.flock(f, fcntl.LOCK_EX)\n"
        "            f.write(entry + '\\n' + end + '\\n')\n"
        "            fcntl.flock(f, fcntl.LOCK_UN)\n"
        "    return {%r: 'done'}\n" % (name, name, name)
    )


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


def _peak_concurrency(log_file: Path) -> int:
    """Compute peak concurrency from start/end event log."""
    events = []
    for line in log_file.read_text().strip().split("\n"):
        if not line.strip():
            continue
        entry = json.loads(line)
        if "start" in entry:
            events.append((entry["start"], 1))
        elif "end" in entry:
            events.append((entry["end"], -1))
    events.sort()
    current = 0
    peak = 0
    for _, delta in events:
        current += delta
        peak = max(peak, current)
    return peak


def test_walker_fork_peers_capped_at_max_workers(tmp_path, monkeypatch):
    """A fork with more than MAX_WORKERS peers never exceeds MAX_WORKERS concurrent."""
    import refactory_dsh.nn.fork as fork_mod
    cap = 2
    monkeypatch.setattr(fork_mod, "MAX_WORKERS", cap)

    pkg = f"forkops_{uuid.uuid4().hex[:8]}"
    peer_names = [f"p{i}" for i in range(cap + 2)]
    log_file = tmp_path / "conc_log.jsonl"
    monkeypatch.setenv("CONC_LOG", str(log_file))

    for name in peer_names + ["final"]:
        _write_op(tmp_path, pkg, name)
    monkeypatch.syspath_prepend(str(tmp_path))

    graph = _fork_graph(pkg, peer_names)
    result = execute(graph, tmp_path / "run", max_steps=50, enforce_writes=False)
    assert result.exit_ok, result.error
    assert log_file.exists(), "ops did not write concurrency log"

    peak = _peak_concurrency(log_file)
    assert peak <= cap, f"peak concurrency {peak} exceeds cap {cap}"


def test_mutation_raising_max_workers_allows_more_concurrent(tmp_path, monkeypatch):
    """Mutation check: raising MAX_WORKERS lifts the cap."""
    import refactory_dsh.nn.fork as fork_mod
    monkeypatch.setattr(fork_mod, "MAX_WORKERS", 10)

    pkg = f"forkops_{uuid.uuid4().hex[:8]}"
    peer_names = [f"p{i}" for i in range(4)]
    log_file = tmp_path / "conc_log.jsonl"
    monkeypatch.setenv("CONC_LOG", str(log_file))

    for name in peer_names + ["final"]:
        _write_op(tmp_path, pkg, name)
    monkeypatch.syspath_prepend(str(tmp_path))

    graph = _fork_graph(pkg, peer_names)
    result = execute(graph, tmp_path / "run", max_steps=50, enforce_writes=False)
    assert result.exit_ok, result.error
    assert log_file.exists(), "ops did not write concurrency log"

    peak = _peak_concurrency(log_file)
    assert peak == len(peer_names), f"expected all {len(peer_names)} concurrent, got {peak}"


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

def _data_body_op(root: Path, pkg: str) -> str:
    """Write a per-item op that records start/end to CONC_LOG."""
    pkg_dir = root / pkg
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").touch()
    (pkg_dir / "body.py").write_text(
        "import json, time, os, fcntl\n"
        "def run(ctx):\n"
        "    item = ctx.read_json('current_item.json')\n"
        "    name = item.get('id', '?')\n"
        "    log = os.environ.get('CONC_LOG', '')\n"
        "    if log:\n"
        "        with open(log, 'a') as f:\n"
        "            fcntl.flock(f, fcntl.LOCK_EX)\n"
        "            f.write(json.dumps({'name': name, 'start': time.monotonic()}) + '\\n')\n"
        "            fcntl.flock(f, fcntl.LOCK_UN)\n"
        "        time.sleep(0.08)\n"
        "        with open(log, 'a') as f:\n"
        "            fcntl.flock(f, fcntl.LOCK_EX)\n"
        "            f.write(json.dumps({'name': name, 'end': time.monotonic()}) + '\\n')\n"
        "            fcntl.flock(f, fcntl.LOCK_UN)\n"
        "    return {'counted': name}\n"
    )
    (pkg_dir / "report.py").write_text(
        "def run(ctx):\n    return {'best': '1.0'}\n"
    )
    return pkg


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


def test_walker_data_parallelism_exceeds_max_workers(tmp_path, monkeypatch):
    """A data node with parallelism > MAX_WORKERS reaches beyond MAX_WORKERS."""
    import refactory_dsh.nn.fork as fork_mod
    low_cap = 2
    monkeypatch.setattr(fork_mod, "MAX_WORKERS", low_cap)

    pkg = f"dataops_{uuid.uuid4().hex[:8]}"
    _data_body_op(tmp_path, pkg)
    monkeypatch.syspath_prepend(str(tmp_path))
    log_file = tmp_path / "data_conc.jsonl"
    monkeypatch.setenv("CONC_LOG", str(log_file))

    graph = _data_graph(pkg, n_items=DATA_PARALLELISM, parallelism=DATA_PARALLELISM)
    result = execute(graph, tmp_path / "run", max_steps=200, enforce_writes=False)
    assert result.exit_ok, result.error
    assert log_file.exists(), "body ops did not write concurrency log"

    peak = _peak_concurrency(log_file)
    assert peak > low_cap, (
        f"peak {peak} did not exceed lowered MAX_WORKERS ({low_cap}); "
        "data parallelism must not be capped by the fork cap"
    )


def test_mutation_capping_data_at_max_workers_fails(tmp_path, monkeypatch):
    """Mutation: if data_parallel used min(parallelism, MAX_WORKERS), peak would drop."""
    import refactory_dsh.nn.data_parallel as dp_mod

    original = dp_mod.run_data_concurrent
    def capped_run(executor, node, items, task, parallelism, **kwargs):
        return original(executor, node, items, task,
                        min(parallelism, MAX_WORKERS), **kwargs)
    monkeypatch.setattr(dp_mod, "run_data_concurrent", capped_run)

    pkg = f"dataops_{uuid.uuid4().hex[:8]}"
    _data_body_op(tmp_path, pkg)
    monkeypatch.syspath_prepend(str(tmp_path))
    log_file = tmp_path / "data_conc.jsonl"
    monkeypatch.setenv("CONC_LOG", str(log_file))

    graph = _data_graph(pkg, n_items=DATA_PARALLELISM, parallelism=DATA_PARALLELISM)
    result = execute(graph, tmp_path / "run", max_steps=200, enforce_writes=False)
    assert result.exit_ok, result.error
    assert log_file.exists()

    peak = _peak_concurrency(log_file)
    assert peak <= MAX_WORKERS, (
        f"mutation did not take effect: peak {peak} > MAX_WORKERS {MAX_WORKERS}"
    )
