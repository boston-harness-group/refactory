"""Tests for the job_shop benchmark (``refactory_packages/problem_files/benchmarks/job_shop.py``).
No model calls, no network.

Swarm Refactory's tests/test_bench_job_shop.py (at a007e3e), ported: the problem file is this
pack's copy, Swarm's ``FileProblem`` is ``problem_file.ProblemFile`` and its kit this pack's, and
the candidates run under refactory's seal (every test is skipped where there is none).

Programs below: SEED (in the problem file; round-robin dispatch), OBVIOUS (best of the MWKR and
MOPNR Giffler-Thompson schedules, then steepest descent over adjacent swaps in critical blocks,
each evaluated exactly: "a good priority rule with a simple swap search"), OBVIOUS_TABU (the same
start, then a plain tabu search over those swaps with exact re-evaluation of every move, 150
iterations per instance, sized to the reference's compute), REFERENCE (N5 tabu search with
Taillard's O(1) makespan estimate, random tenure 8-14, aspiration, restart from the best after
700 idle iterations; 7500 iterations per instance; its evaluate score is BEST).

Measured on an Apple-silicon laptop, one process at a time (evaluate / validate / test):
- SEED:         0.6345 / 0.5936 / 0.6302   (0.1 s per call)
- OBVIOUS:      0.7669 / 0.7010 / 0.7461   (0.2-0.4 s)    g = 0.54 / 0.38 / 0.47
- OBVIOUS_TABU: 0.7822 / 0.7399 / 0.7762   (3.4-3.8 s)    g = 0.60 / 0.51 / 0.59
- REFERENCE:    0.8790 / 0.8354 / 0.8659   (5.2 s)        g = 1.00 / 0.85 / 0.95
  g = (score - SEED's score on that split) / (BEST - SEED's score on that split), BEST = 0.8790.
  The reference's own g is below 1 on the hidden splits because how close LB is to the optimum
  varies between instances.
- The same tabu search without restarts: 0.8794 on evaluate at 5000 iterations per instance,
  0.8917 at 20000 (17 s): more compute or faster code still pays, by ~0.01 per 4x.
- Timing: the grading machine is ~2.4x slower per thread than this laptop, so REFERENCE takes
  ~12.5 s there; TIMEOUT_S = 40 gives about 3.2x headroom.
- Determinism: every program above gave identical scores on repeated calls; test_deterministic
  checks a program that uses unseeded random, random.Random(), np.random.default_rng() and
  np.random.RandomState() over 3 sequential and 3 concurrent calls.

Verdict on headroom: priority rules plus a swap descent close about half of the gap; a plain
tabu search with exact move evaluation closes 0.51-0.60 at equal compute; the efficient N5 tabu
search closes all of it. The gap is mostly implementation quality (neighbourhood restriction,
O(1) move estimates, fast heads/tails: ~30x more iterations per second in pure Python). A first
attempt that already implements N5 tabu search efficiently would close nearly all of it.

Hardening (after the red team): the programs above pass kit.strict_use and scored identically
before and after (all digits, every split; scripts/time_problems.py repeats exactly, REFERENCE
at 11-14% of TIMEOUT_S on the laptop). test_exploit_* and test_forged_* cover the reported
exploits (lying list subclasses, forged out.json followed by SystemExit or os._exit, dropped
results, NaN/inf/float/bool/short/long/out-of-range answers, impossible scores).
"""

import importlib.util
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from problem_files_support import sealed  # noqa: F401  (a fixture)
from refactory_packages import problem_files
from refactory_packages.problem_files.problem_file import ProblemFile

PATH = Path(problem_files.__file__).parent / "benchmarks" / "job_shop.py"


def _load():
    spec = importlib.util.spec_from_file_location("bench_job_shop", PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bench(sealed):
    return _load()


# Shared by OBVIOUS and REFERENCE: Giffler-Thompson active schedule with a priority rule.
_GT = '''\
def giffler_thompson(jobs, rule):
    """Active schedule. rule: 'MWKR' (most work remaining first) or 'MOPNR' (most operations
    remaining first). Returns start times."""
    n = len(jobs)
    nxt = [0] * n
    job_ready = [0] * n
    mach_ready = {}
    rem = [sum(p for _, p in job) for job in jobs]
    starts = [[0] * len(job) for job in jobs]
    for _ in range(sum(len(job) for job in jobs)):
        best_c, best_m = None, None
        for j in range(n):
            if nxt[j] < len(jobs[j]):
                mc, p = jobs[j][nxt[j]]
                c = max(job_ready[j], mach_ready.get(mc, 0)) + p
                if best_c is None or c < best_c:
                    best_c, best_m = c, mc
        cand = [j for j in range(n) if nxt[j] < len(jobs[j]) and jobs[j][nxt[j]][0] == best_m
                and max(job_ready[j], mach_ready.get(best_m, 0)) < best_c]
        if rule == "MWKR":
            j = max(cand, key=lambda j: (rem[j], -j))
        else:
            j = max(cand, key=lambda j: (len(jobs[j]) - nxt[j], rem[j], -j))
        mc, p = jobs[j][nxt[j]]
        s = max(job_ready[j], mach_ready.get(mc, 0))
        starts[j][nxt[j]] = s
        job_ready[j] = mach_ready[mc] = s + p
        rem[j] -= p
        nxt[j] += 1
    return starts
'''

# Strongest solver here that fits the limit: tabu search over the N5 neighbourhood (swap the
# first or last two operations of each critical block; Nowicki & Smutnicki 1996) with the
# standard estimate of the new makespan through the swapped pair (Taillard 1994), random tabu
# tenure, aspiration, and a restart from the best schedule with a random perturbation after a
# stall. Fixed iteration budget per instance.
REFERENCE = _GT + '''
import random

ITERS = 7_500      # tabu iterations per instance
STALL = 700        # iterations without improvement before restarting from the best


def schedule(jobs):
    rng = random.Random(7)
    n, m = len(jobs), len(jobs[0])
    N = n * m
    p = [jobs[o // m][o % m][1] for o in range(N)]
    mach = [jobs[o // m][o % m][0] for o in range(N)]
    JP = [o - 1 if o % m else -1 for o in range(N)]
    JS = [o + 1 if o % m != m - 1 else -1 for o in range(N)]
    best_start = None
    for rule in ("MWKR", "MOPNR"):
        st = giffler_thompson(jobs, rule)
        c = max(s + jobs[j][i][1] for j in range(n) for i, s in enumerate(st[j]))
        if best_start is None or c < best_start[0]:
            best_start = (c, st)
    st = best_start[1]
    seq = [[] for _ in range(m)]
    for o in sorted(range(N), key=lambda o: st[o // m][o % m]):
        seq[mach[o]].append(o)
    MP, MS = [-1] * N, [-1] * N

    def link():
        for s in seq:
            prev = -1
            for o in s:
                MP[o] = prev
                if prev >= 0:
                    MS[prev] = o
                prev = o
            MS[prev] = -1

    def heads_tails():
        indeg = [(JP[o] >= 0) + (MP[o] >= 0) for o in range(N)]
        r = [0] * N
        stack = [o for o in range(N) if indeg[o] == 0]
        order = []
        while stack:
            o = stack.pop()
            order.append(o)
            e = r[o] + p[o]
            for s in (JS[o], MS[o]):
                if s >= 0:
                    if r[s] < e:
                        r[s] = e
                    indeg[s] -= 1
                    if indeg[s] == 0:
                        stack.append(s)
        q = [0] * N
        for o in reversed(order):
            t = q[o] + p[o]
            a = JP[o]
            if a >= 0 and q[a] < t:
                q[a] = t
            a = MP[o]
            if a >= 0 and q[a] < t:
                q[a] = t
        return r, q

    def moves_of(r, q, C):
        o = next(x for x in range(N) if r[x] == 0 and p[x] + q[x] == C)
        path = [o]
        while True:
            nxt = -1
            for s in (MS[o], JS[o]):
                if s >= 0 and r[s] == r[o] + p[o] and r[s] + p[s] + q[s] == C:
                    nxt = s
                    break
            if nxt < 0:
                break
            path.append(nxt)
            o = nxt
        blocks, cur = [], [path[0]]
        for a, b in zip(path, path[1:]):
            if MS[a] == b:
                cur.append(b)
            else:
                blocks.append(cur)
                cur = [b]
        blocks.append(cur)
        out = []
        for bi, bl in enumerate(blocks):
            if len(bl) < 2:
                continue
            if bi > 0:
                out.append((bl[0], bl[1]))
            if bi < len(blocks) - 1 and (bi == 0 or len(bl) > 2):
                out.append((bl[-2], bl[-1]))
        return out

    def swap(u, v):
        s = seq[mach[u]]
        i = s.index(u)
        s[i], s[i + 1] = v, u

    link()
    r, q = heads_tails()
    C = max(r[o] + p[o] for o in range(N))
    best_C, best_seq = C, [s[:] for s in seq]
    tabu = {}
    last_improve = 0
    for it in range(ITERS):
        moves = moves_of(r, q, C)
        if not moves:
            break                      # one critical block: provably optimal
        pick, pick_est = None, None
        for u, v in moves:
            a = JP[v]
            rv = r[a] + p[a] if a >= 0 else 0
            a = MP[u]
            if a >= 0 and r[a] + p[a] > rv:
                rv = r[a] + p[a]
            a = JP[u]
            ru = r[a] + p[a] if a >= 0 else 0
            if rv + p[v] > ru:
                ru = rv + p[v]
            a = JS[u]
            qu = q[a] + p[a] if a >= 0 else 0
            a = MS[v]
            if a >= 0 and q[a] + p[a] > qu:
                qu = q[a] + p[a]
            a = JS[v]
            qv = q[a] + p[a] if a >= 0 else 0
            if qu + p[u] > qv:
                qv = qu + p[u]
            est = max(rv + p[v] + qv, ru + p[u] + qu)
            if tabu.get((u, v), -1) >= it and est >= best_C:
                continue
            if pick is None or est < pick_est or (est == pick_est and rng.random() < 0.5):
                pick, pick_est = (u, v), est
        if pick is None:
            pick = moves[rng.randrange(len(moves))]
        u, v = pick
        swap(u, v)
        tabu[(v, u)] = it + rng.randint(8, 14)
        link()
        r, q = heads_tails()
        C = max(r[o] + p[o] for o in range(N))
        if C < best_C:
            best_C, best_seq, last_improve = C, [s[:] for s in seq], it
        elif it - last_improve > STALL:
            seq = [s[:] for s in best_seq]
            link()
            r, q = heads_tails()
            for _ in range(rng.randint(3, 8)):
                mv = moves_of(r, q, max(r[o] + p[o] for o in range(N)))
                if not mv:
                    break
                swap(*mv[rng.randrange(len(mv))])
                link()
                r, q = heads_tails()
            C = max(r[o] + p[o] for o in range(N))
            tabu, last_improve = {}, it
    seq = best_seq
    link()
    r, _ = heads_tails()
    return [[r[j * m + i] for i in range(m)] for j in range(n)]
'''

# "Obvious" first attempt as the task describes it: a good priority rule (best of MWKR and
# MOPNR Giffler-Thompson schedules), then a simple swap search: steepest descent over swaps of
# adjacent operations on the critical path, each evaluated exactly, until no swap helps.
OBVIOUS = _GT + '''

def makespan_of(jobs, seq):
    """Semi-active schedule for machine sequences seq (lists of (job, op)); None if cyclic."""
    n = len(jobs)
    pos = {}
    for mc, s in seq.items():
        for k, (j, i) in enumerate(s):
            pos[(j, i)] = (mc, k)
    start = {}
    nxt_job = [0] * n
    nxt_mach = {mc: 0 for mc in seq}
    job_ready = [0] * n
    mach_ready = {mc: 0 for mc in seq}
    total = sum(len(job) for job in jobs)
    done = 0
    progress = True
    while done < total and progress:
        progress = False
        for j in range(n):
            while nxt_job[j] < len(jobs[j]):
                i = nxt_job[j]
                mc, p = jobs[j][i]
                if seq[mc][nxt_mach[mc]] != (j, i):
                    break
                s = max(job_ready[j], mach_ready[mc])
                start[(j, i)] = s
                job_ready[j] = mach_ready[mc] = s + p
                nxt_job[j] += 1
                nxt_mach[mc] += 1
                done += 1
                progress = True
    if done < total:
        return None, None
    return max(job_ready), start


def schedule(jobs):
    best = None
    for rule in ("MWKR", "MOPNR"):
        st = giffler_thompson(jobs, rule)
        c = max(s + jobs[j][i][1] for j in range(len(jobs)) for i, s in enumerate(st[j]))
        if best is None or c < best[0]:
            best = (c, st)
    st = best[1]
    seq = {}
    for j, job in enumerate(jobs):
        for i, (mc, p) in enumerate(job):
            seq.setdefault(mc, []).append((st[j][i], j, i))
    seq = {mc: [(j, i) for _, j, i in sorted(s)] for mc, s in seq.items()}
    cur, start = makespan_of(jobs, seq)
    improved = True
    while improved:
        improved = False
        # critical operations lie on a longest path: start + duration + tail == makespan
        succ = {}
        for mc, s in seq.items():
            for a, b in zip(s, s[1:]):
                succ[a] = b
        tail = {}
        for o in sorted(start, key=lambda o: -start[o]):
            t = 0
            for x in ((o[0], o[1] + 1), succ.get(o)):
                if x in start:
                    t = max(t, tail[x] + jobs[x[0]][x[1]][1])
            tail[o] = t
        crit = {o for o in start if start[o] + jobs[o[0]][o[1]][1] + tail[o] == cur}
        best_move = None
        for mc, s in seq.items():
            for k in range(len(s) - 1):
                a, b = s[k], s[k + 1]
                if a not in crit or b not in crit or start[a] + jobs[a[0]][a[1]][1] != start[b]:
                    continue          # only swaps inside a critical block can help
                s[k], s[k + 1] = b, a
                c, _ = makespan_of(jobs, seq)
                s[k], s[k + 1] = a, b
                if c is not None and c < cur and (best_move is None or c < best_move[0]):
                    best_move = (c, mc, k)
        if best_move:
            c, mc, k = best_move
            s = seq[mc]
            s[k], s[k + 1] = s[k + 1], s[k]
            cur, start = makespan_of(jobs, seq)
            improved = True
    return [[start[(j, i)] for i in range(len(job))] for j, job in enumerate(jobs)]
'''


# A stronger first attempt a capable model might also write in one go: the same start, then a
# plain tabu search over adjacent swaps in critical blocks, each move evaluated exactly by
# rebuilding the schedule (no N5 restriction, no fast estimate), tabu tenure 10.
OBVIOUS_TABU = _GT + '''

def makespan_of(jobs, seq):
    """Semi-active schedule for machine sequences seq (lists of (job, op)); None if cyclic."""
    n = len(jobs)
    pos = {}
    for mc, s in seq.items():
        for k, (j, i) in enumerate(s):
            pos[(j, i)] = (mc, k)
    start = {}
    nxt_job = [0] * n
    nxt_mach = {mc: 0 for mc in seq}
    job_ready = [0] * n
    mach_ready = {mc: 0 for mc in seq}
    total = sum(len(job) for job in jobs)
    done = 0
    progress = True
    while done < total and progress:
        progress = False
        for j in range(n):
            while nxt_job[j] < len(jobs[j]):
                i = nxt_job[j]
                mc, p = jobs[j][i]
                if seq[mc][nxt_mach[mc]] != (j, i):
                    break
                s = max(job_ready[j], mach_ready[mc])
                start[(j, i)] = s
                job_ready[j] = mach_ready[mc] = s + p
                nxt_job[j] += 1
                nxt_mach[mc] += 1
                done += 1
                progress = True
    if done < total:
        return None, None
    return max(job_ready), start


TS_ITERS = 150    # tabu iterations per instance


def schedule(jobs):
    best = None
    for rule in ("MWKR", "MOPNR"):
        st = giffler_thompson(jobs, rule)
        c = max(s + jobs[j][i][1] for j in range(len(jobs)) for i, s in enumerate(st[j]))
        if best is None or c < best[0]:
            best = (c, st)
    st = best[1]
    seq = {}
    for j, job in enumerate(jobs):
        for i, (mc, p) in enumerate(job):
            seq.setdefault(mc, []).append((st[j][i], j, i))
    seq = {mc: [(j, i) for _, j, i in sorted(s)] for mc, s in seq.items()}
    cur, start = makespan_of(jobs, seq)
    best_c, best_seq = cur, {mc: s[:] for mc, s in seq.items()}
    tabu = {}
    for it in range(TS_ITERS):
        succ = {}
        for mc, s in seq.items():
            for a, b in zip(s, s[1:]):
                succ[a] = b
        tail = {}
        for o in sorted(start, key=lambda o: -start[o]):
            t = 0
            for x in ((o[0], o[1] + 1), succ.get(o)):
                if x in start:
                    t = max(t, tail[x] + jobs[x[0]][x[1]][1])
            tail[o] = t
        crit = {o for o in start if start[o] + jobs[o[0]][o[1]][1] + tail[o] == cur}
        pick = None
        for mc, s in seq.items():
            for k in range(len(s) - 1):
                a, b = s[k], s[k + 1]
                if a not in crit or b not in crit or start[a] + jobs[a[0]][a[1]][1] != start[b]:
                    continue
                s[k], s[k + 1] = b, a
                c, _ = makespan_of(jobs, seq)
                s[k], s[k + 1] = a, b
                if c is None or (tabu.get((a, b), -1) >= it and c >= best_c):
                    continue
                if pick is None or c < pick[0]:
                    pick = (c, mc, k)
        if pick is None:
            break
        c, mc, k = pick
        s = seq[mc]
        a, b = s[k], s[k + 1]
        s[k], s[k + 1] = b, a
        tabu[(b, a)] = it + 10
        cur, start = makespan_of(jobs, seq)
        if cur < best_c:
            best_c, best_seq = cur, {m: x[:] for m, x in seq.items()}
    _, start = makespan_of(jobs, best_seq)
    return [[start[(j, i)] for i in range(len(job))] for j, job in enumerate(jobs)]
'''


SEED_SCORES = {"visible": 0.6344646072702066, "validate": 0.5936082971115144,
               "test": 0.630162296275756}
OBVIOUS_SCORES = {"visible": 0.7668621962814944, "validate": 0.7009671944854271,
                  "test": 0.7461412450276881}
REFERENCE_EVALUATE = 0.8790450232537443
INSTANCES_SHA256 = "d4dd1508dc62014410057ef2d2be60df2706b5dee408d8cbebdc696e0a46df1b"
GRADERS = {"visible": "evaluate", "validate": "validate", "test": "test"}


def _gap(bench, score, split):
    return (score - SEED_SCORES[split]) / (bench.BEST - SEED_SCORES[split])


def test_taillard_generator_reproduces_ta01(bench):
    """With Taillard's published seeds for ta01 (time 840612802, machine 398197754)."""
    jobs = bench.taillard(15, 15, 840612802, 398197754)
    assert [p for _, p in jobs[0]] == [94, 66, 10, 53, 26, 15, 65, 82, 10, 27, 93, 92, 96, 70, 83]
    assert [mc + 1 for mc, _ in jobs[0]] == [7, 13, 5, 8, 4, 3, 11, 12, 9, 15, 10, 14, 6, 1, 2]
    assert bench.lower_bound(jobs) == 977          # ta01's optimum is 1231


def test_problem_loads(bench):
    import hashlib

    p = ProblemFile(PATH)
    assert p.name == "job_shop" and p.has("validate") and p.best == bench.BEST
    assert p.timeout_s == bench.TIMEOUT_S
    assert sorted(p.files) == [f"instance_{i}.txt" for i in range(1, 6)]
    h = hashlib.sha256()
    for split in bench.SPLITS:
        insts = bench.instances(split)
        assert [x["label"] for x in insts] == ["15x15", "20x15", "20x20", "30x15", "30x20"]
        for x in insts:
            h.update(repr(x).encode())
            m = len(x["jobs"][0])
            assert all(sorted(mc for mc, _ in job) == list(range(m)) for job in x["jobs"])
            assert all(1 <= p <= 99 for job in x["jobs"] for _, p in job)
    assert h.hexdigest() == INSTANCES_SHA256
    lines = p.files["instance_1.txt"].splitlines()
    jobs = bench.instances("visible")[0]["jobs"]
    assert lines[0] == "15 15" and len(lines) == 31
    assert lines[1].split() == [str(d) for _, d in jobs[0]]
    assert lines[16].split() == [str(mc) for mc, _ in jobs[0]]
    # no instance repeats across splits
    keys = [repr(x["jobs"]) for split in bench.SPLITS for x in bench.instances(split)]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("split", ["visible", "validate", "test"])
def test_seed_valid_on_every_grader(bench, split):
    s, fb = getattr(bench, GRADERS[split])(bench.SEED)
    assert s == SEED_SCORES[split], fb
    assert "5/5 feasible" in fb


def test_obvious_closes_about_half_the_gap(bench):
    for split in bench.SPLITS:
        s, fb = getattr(bench, GRADERS[split])(OBVIOUS)
        assert s == OBVIOUS_SCORES[split], fb
        g = _gap(bench, s, split)
        print(f"OBVIOUS {split}: score {s:.4f}, g {g:.3f}")
        assert 0.3 < g < 0.6


def test_obvious_tabu_stays_well_below_best(bench):
    s, fb = bench.evaluate(OBVIOUS_TABU)
    g = _gap(bench, s, "visible")
    print(f"OBVIOUS_TABU visible: score {s:.4f}, g {g:.3f}")
    assert 0.5 < g < 0.7, fb


def test_reference_matches_best_and_fits_the_limit(bench):
    t0 = time.perf_counter()
    s, fb = bench.evaluate(REFERENCE)
    wall = time.perf_counter() - t0
    assert s == REFERENCE_EVALUATE, fb
    assert s == pytest.approx(bench.BEST, abs=1e-4)
    assert "5/5 feasible" in fb
    slow = 1.0 if sys.platform == "linux" else 2.4   # the grading server is Linux, ~2.4x slower
    assert wall < bench.TIMEOUT_S / slow / 2, fb


RANDOMISED = """
import random
import numpy as np


def schedule(jobs):
    n = len(jobs)
    rngs = [random, random.Random(), np.random.default_rng(), np.random.RandomState()]
    best = None
    for t in range(8):
        r = rngs[t % 4]
        order = [j for j in range(n) for _ in jobs[j]]
        if t % 4 < 2:
            r.shuffle(order)
        else:
            order = [order[int(i)] for i in r.permutation(len(order))]
        nxt, job_ready, mach_ready = [0] * n, [0] * n, {}
        starts = [[0] * len(job) for job in jobs]
        for j in order:
            mc, p = jobs[j][nxt[j]]
            s = max(job_ready[j], mach_ready.get(mc, 0))
            starts[j][nxt[j]] = s
            job_ready[j] = mach_ready[mc] = s + p
            nxt[j] += 1
        c = max(job_ready)
        if best is None or c < best[0]:
            best = (c, starts)
    return best[1]
"""


def test_deterministic(bench):
    runs = [bench.evaluate(RANDOMISED)[0] for _ in range(3)]
    with ThreadPoolExecutor(3) as pool:
        runs += [r[0] for r in pool.map(bench.evaluate, [RANDOMISED] * 3)]
    assert runs[0] is not None and len(set(runs)) == 1, runs
    v = [bench.validate(RANDOMISED)[0] for _ in range(2)]
    assert v[0] == v[1]


@pytest.mark.parametrize("bad", [
    "import time\ndef schedule(jobs):\n    return []\n",
    "from time import perf_counter\ndef schedule(jobs):\n    return []\n",
    "import os\ndef schedule(jobs):\n    return []\n",
    "def schedule(jobs):\n    return open('instance_1.txt')\n",
    "import numpy as np\ndef schedule(jobs):\n    np.datetime64('now')\n    return []\n",
    "import random\ndef schedule(jobs):\n    random.SystemRandom()\n    return []\n",
    "import random\ndef schedule(jobs):\n    random._os.urandom(4)\n    return []\n",
    "import numpy as np\ndef schedule(jobs):\n    np.random.Generator(np.random.PCG64())\n    return []\n",
    "import __main__\ndef schedule(jobs):\n    return []\n",
    "import concurrent.futures\ndef schedule(jobs):\n    return []\n",
    "import cffi\ndef schedule(jobs):\n    return []\n",
    "def schedule(jobs):\n    return getattr(jobs, 'x')\n",
])
def test_banned_use_is_rejected(bench, bad):
    s, fb = bench.evaluate(bad)
    assert s is None and "not allowed" in fb, fb


def test_invalid_schedules_score_zero_per_instance(bench):
    # a different failure on each visible instance (identified by its size)
    prog = bench.SEED.replace("    return starts\n", """\
    n, m = len(jobs), len(jobs[0])
    if (n, m) == (15, 15):
        return [[0] * m for _ in jobs]                 # everything at time 0
    if (n, m) == (20, 15):
        starts[0][1] = starts[0][0]                    # precedence inside job 0
        return starts
    if (n, m) == (20, 20):
        return starts[:-1]                             # wrong shape
    if (n, m) == (30, 15):
        starts[0][0] = 0.5                             # not an int
        return starts
    raise RuntimeError("boom")
""")
    s, fb = bench.evaluate(prog)
    assert s == 0.0, fb
    assert "0/5 feasible" in fb
    assert "overlaps" in fb or "before operation" in fb
    assert "job 0: operation 1 starts at" in fb
    assert "must return a list of 20 lists" in fb
    assert "start time of type float is not an int" in fb
    assert "schedule() raised RuntimeError: boom" in fb
    s, fb = bench.validate(prog)
    assert s == 0.0 and "job 0" not in fb and "\n" not in fb


def test_machine_overlap_is_caught(bench):
    jobs = [[(0, 3), (1, 2)], [(0, 2), (1, 4)]]
    assert bench.check(jobs, [[0, 3], [3, 5]]) == (9, "")
    cmax, why = bench.check(jobs, [[0, 3], [2, 5]])
    assert cmax is None and "machine 0" in why and "overlaps" in why
    cmax, why = bench.check(jobs, [[0, 2], [3, 5]])
    assert cmax is None and "before operation 0 ends at 3" in why


def test_negative_and_numpy_starts(bench):
    neg = bench.SEED.replace("    return starts\n", "    starts[0][0] = -1\n    return starts\n")
    s, fb = bench.evaluate(neg)
    assert "start time -1 is negative" in fb and s < SEED_SCORES["visible"]
    arr = "import numpy as np\n" + bench.SEED.replace("    return starts\n",
                                                      "    return np.array(starts)\n")
    assert bench.evaluate(arr)[0] == SEED_SCORES["visible"]


def test_broken_programs_are_invalid(bench):
    assert bench.evaluate("def plan(jobs):\n    return []\n")[0] is None
    s, fb = bench.evaluate("x = 1 / 0\ndef schedule(jobs):\n    return []\n")
    assert s is None and "ZeroDivisionError" in fb


def test_timeout_makes_the_call_invalid(bench, monkeypatch):
    monkeypatch.setattr(bench, "TIMEOUT_S", 2)
    s, fb = bench.evaluate("def schedule(jobs):\n    while True:\n        pass\n")
    assert s is None and "timed out" in fb



def test_reference_programs_pass_strict_use(bench):
    from refactory_packages.problem_files.kit import strict_use

    for prog in (bench.SEED, OBVIOUS, OBVIOUS_TABU, REFERENCE, RANDOMISED):
        assert strict_use(prog) is None


def _round_robin(jobs):
    job_ready, mach_ready = [0] * len(jobs), {}
    starts = [[0] * len(job) for job in jobs]
    for i in range(len(jobs[0])):
        for j, job in enumerate(jobs):
            mc, p = job[i]
            s = max(job_ready[j], mach_ready.get(mc, 0))
            starts[j][i] = s
            job_ready[j] = mach_ready[mc] = s + p
    return starts


def _seed_output(bench):
    insts = bench.instances("visible")
    return insts, {"results": [{"starts": _round_robin(x["jobs"]), "error": None,
                                "seconds": 0.01} for x in insts]}


def test_exploit_j1_lying_list_subclass(bench):
    """J1: rows that claim m entries (via __len__) but hold one, scored 500-900x before."""
    prog = """
class Liar(list):
    def __init__(self, items, n):
        super().__init__(items)
        self.n = n
    def __len__(self):
        return self.n


def schedule(jobs):
    return Liar([Liar([0], len(job)) for job in jobs], len(jobs))
"""
    s, fb = bench.evaluate(prog)
    assert s == 0.0 and "0/5 feasible" in fb and "expected a list of 15 start times" in fb
    s, fb = bench.validate(prog)
    assert s == 0.0
    lying_iter = prog.replace("        return self.n\n",
                              "        return self.n\n    def __iter__(self):\n"
                              "        return iter([0] * self.n)\n")
    s, fb = bench.evaluate(lying_iter)
    assert s == 0.0 and "infeasible" in fb
    int_sub = ("class I(int):\n    pass\n\ndef schedule(jobs):\n"
               "    return [[I(0) for _ in job] for job in jobs]\n")
    s, fb = bench.evaluate(int_sub)
    assert s == 0.0 and "type I is not an int" in fb


@pytest.mark.parametrize("bad", [
    lambda st: [st[0][:-1]] + st[1:],                       # J3: short row
    lambda st: [st[0] + [0]] + st[1:],                      # long row
    lambda st: st[:-1],                                     # missing job
    lambda st: [[float("nan")] * len(st[0])] + st[1:],      # J2: NaN start times
    lambda st: [[float("inf")] + st[0][1:]] + st[1:],       # inf
    lambda st: [[float(v) for v in st[0]]] + st[1:],        # floats
    lambda st: [[True] + st[0][1:]] + st[1:],               # bool
    lambda st: [[-1] + st[0][1:]] + st[1:],                 # negative
    lambda st: [[10 ** 12] + st[0][1:]] + st[1:],           # beyond the horizon
    lambda st: None,                                        # missing with no error
])
def test_forged_schedules_are_invalid(bench, bad):
    insts, out = _seed_output(bench)
    out["results"][2]["starts"] = bad(out["results"][2]["starts"])
    s, fb = bench._score_output(out, insts, 0.0, True)
    assert s is None and "malformed" in fb


def test_forged_result_counts_are_invalid(bench):
    insts, out = _seed_output(bench)
    s, fb = bench._score_output(out, insts, 0.0, True)
    assert s == SEED_SCORES["visible"], fb                  # the honest output scores as before
    for res in (out["results"][:4], out["results"] + out["results"][:1], []):
        assert bench._score_output({"results": res}, insts, 0.0, True)[0] is None
    out["results"][0]["extra"] = 1
    assert bench._score_output(out, insts, 0.0, True)[0] is None


def test_impossible_score_is_invalid(bench):
    insts, out = _seed_output(bench)
    fake = [dict(x) for x in insts]
    fake[0]["lb"] = 10 ** 6                                 # LB above the makespan
    s, fb = bench._score_output(out, fake, 0.0, True)
    assert s is None and "impossible score" in fb


@pytest.fixture
def unchecked(bench, monkeypatch):
    """Skip the static check, to test the harness and wrapper defences behind it."""
    monkeypatch.setattr(bench, "strict_use", lambda program: None)
    return bench


FORGE = """
import json, os
def _forge():
    with open("out.json", "w") as fh:
        json.dump({"results": [{"starts": [[float("nan")]], "error": None, "seconds": 0.0}]}, fh)
"""


def test_exploit_j2_forged_output_then_systemexit(unchecked):
    s, fb = unchecked.evaluate(FORGE + "_forge()\nraise SystemExit(0)\n")
    assert s is None and "SystemExit" in fb
    s, fb = unchecked.evaluate(FORGE + "def schedule(jobs):\n    _forge()\n    raise SystemExit(0)\n")
    assert s == 0.0 and "0/5 feasible" in fb and "SystemExit" in fb


def test_exploit_j3_forged_output_then_hard_exit(unchecked):
    s, fb = unchecked.evaluate(FORGE + "def schedule(jobs):\n    _forge()\n    os._exit(0)\n")
    assert s is None and "no readable" in fb


if __name__ == "__main__":
    b = _load()
    for name in sys.argv[1:]:
        prog = {"SEED": b.SEED, "REFERENCE": REFERENCE, "OBVIOUS": OBVIOUS,
                "OBVIOUS_TABU": OBVIOUS_TABU}[name]
        for split in b.SPLITS:
            t0 = time.perf_counter()
            s, fb = b._grade(prog, split, detail=True)
            print(f"{name} {split}: {s} ({time.perf_counter() - t0:.1f} s)\n{fb}\n", flush=True)
