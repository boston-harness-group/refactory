#!/usr/bin/env bash
# Lab runner for real V2/V3 validation runs (real model, real runtimes).
#
# V2: sales_chain on 12 val items, walker + spine, N repeats each.
# V3: pipeline_flat on the same 12 val items, 3 repeats, plus sales_chain
#     on spine 3 repeats, so V3 compares chain vs flat on real output.
#
# Uses only val items, never test.
#
# Usage:
#   ./run_v2_v3.sh --provider P --model M [--repeats N] [--dry-run] [--self-test] CHECKOUT
#
# Walker entry point: mode.run() at refactory_dsh/nn/mode.py:452,
# the same call the outer loop (outerloop.py:193 → loop/evaluate.py:96)
# and the V2 walker tests use.
set -euo pipefail

# ── parse args ─────────────────────────────────────────────────────────
PROVIDER="" MODEL="" REPEATS=1 DRY_RUN=0 SELF_TEST=0 CHECKOUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --provider)  PROVIDER="$2"; shift 2;;
    --model)     MODEL="$2";    shift 2;;
    --repeats)   REPEATS="$2";  shift 2;;
    --dry-run)   DRY_RUN=1;     shift;;
    --self-test) SELF_TEST=1;   shift;;
    -*)          echo "unknown flag: $1" >&2; exit 2;;
    *)           CHECKOUT="$1"; shift;;
  esac
done

if [[ -z "$CHECKOUT" ]]; then
  echo "Usage: $0 --provider P --model M [--repeats N] [--dry-run] [--self-test] CHECKOUT" >&2
  exit 2
fi
if [[ "$SELF_TEST" -eq 0 && ( -z "$PROVIDER" || -z "$MODEL" ) ]]; then
  echo "error: --provider and --model are required (unless --self-test)" >&2
  exit 2
fi

CHECKOUT="$(cd "$CHECKOUT" && pwd)"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTDIR="${CHECKOUT}/validation_results/${TIMESTAMP}"

# Activate venv so refactory_dsh and packages are importable.
if [[ -f "${CHECKOUT}/.venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${CHECKOUT}/.venv/bin/activate"
fi

# 12 val item ids
VAL_IDS='["val_000","val_001","val_002","val_003","val_004","val_005","val_006","val_007","val_008","val_009","val_010","val_011"]'

# ── helpers ────────────────────────────────────────────────────────────

seed_workdir() {
  # Write parts.json (manifest) and subset.json so both runtimes
  # iterate only the val items (the mechanism the outer loop uses
  # for val/test evaluations: task.make_manifest + task.write_subset).
  local workdir="$1"
  local ids="$2"
  mkdir -p "${workdir}"
  printf '{"schema_version":1,"val":%s}\n' "$ids" > "${workdir}/parts.json"
  printf '{"part":"val","holdout":0.25}\n' > "${workdir}/subset.json"
}

run_cmd() {
  # Print a summary; run the command unless --dry-run.
  local label="$1" summary="$2"; shift 2
  echo "  [$label] $summary"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

collect_json() {
  # Read a finished run directory and emit a JSON summary.
  local workdir="$1" label="$2"
  python3 -I -c "
import json, hashlib, sys, os
from pathlib import Path

workdir = Path(sys.argv[1])
label = sys.argv[2]
result = {'label': label, 'workdir': str(workdir), 'completed': False}

facts_path = workdir / 'facts.json'
if facts_path.exists():
    facts = json.loads(facts_path.read_text())
    result['completed'] = True
    keep = {'id', 'passed', 'score', 'error_text', 'error_kind'}
    scores = facts.get('item_scores', [])
    result['item_scores'] = [
        {k: v for k, v in s.items() if k in keep}
        for s in scores
    ]
    for key in list(facts):
        if key.endswith('_item_scores') or key.endswith('__item_scores'):
            result.setdefault('component_scores', {})[key] = [
                {k: v for k, v in s.items() if k in keep}
                for s in facts[key]
            ]

pass_dir = workdir / 'passes'
if pass_dir.exists():
    hashes = {}
    for item_dir in sorted(pass_dir.rglob('*')):
        if not item_dir.is_dir():
            continue
        for f in sorted(item_dir.iterdir()):
            if f.is_file() and f.suffix in ('.csv', '.json', '.md'):
                rel = str(f.relative_to(workdir))
                hashes[rel] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    if hashes:
        result['output_hashes'] = hashes

progress = workdir / '.refactory' / 'progress.json'
if progress.exists():
    try:
        prog = json.loads(progress.read_text())
        result['duration_s'] = prog.get('duration_s')
        result['model_calls'] = prog.get('model_calls')
        result['exit_ok'] = prog.get('exit_ok')
    except Exception:
        pass

out_path = workdir / 'run_result.json'
out_path.write_text(json.dumps(result, indent=2, default=str))
print(json.dumps(result, indent=2, default=str))
" "$workdir" "$label"
}

# ── spine runner ───────────────────────────────────────────────────────

run_spine() {
  local mode="$1" workdir="$2" label="$3"
  local approve_flags=()
  if [[ "$mode" == "sales_v1/sales_chain" ]]; then
    approve_flags=(--approve check_summary=proceed)
  fi
  seed_workdir "$workdir" "$VAL_IDS"
  run_cmd "$label" \
    "refactory run $mode --headless ${approve_flags[*]+"${approve_flags[*]}"} --workdir $workdir --provider $PROVIDER --model $MODEL" \
    refactory run "$mode" --headless \
    "${approve_flags[@]}" \
    --workdir "$workdir" \
    --provider "$PROVIDER" --model "$MODEL"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    collect_json "$workdir" "$label"
  fi
}

# ── walker runner ──────────────────────────────────────────────────────

run_walker() {
  local mode="$1" workdir="$2" label="$3"
  seed_workdir "$workdir" "$VAL_IDS"
  local verdicts_arg="{}"
  if [[ "$mode" == "sales_v1/sales_chain" ]]; then
    verdicts_arg='{"check_summary":"proceed"}'
  fi
  run_cmd "$label" \
    "python walker: mode.run($mode, workdir=$workdir, provider=$PROVIDER, model=$MODEL, verdicts=$verdicts_arg)" \
    python3 -I -c "
import json, sys
from pathlib import Path

mode_id, workdir, provider, model = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
verdicts = json.loads(sys.argv[5])

from refactory_dsh.registry import resolve
from refactory_dsh.model import DshModelClient

project = Path.cwd()
_, ModeClass = resolve(project, mode_id)
mode = ModeClass()
client = DshModelClient(provider=provider, model=model, project=project)
result = mode.run(workdir, model=client, verdicts=verdicts or None)
print(json.dumps({'exit_ok': result.exit_ok, 'error': result.error or '',
                  'score': getattr(result, 'score', None),
                  'duration_s': getattr(result, 'duration_s', None)}, default=str))
if not result.exit_ok:
    sys.exit(1)
" "$mode" "$workdir" "$PROVIDER" "$MODEL" "$verdicts_arg"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    collect_json "$workdir" "$label"
  fi
}

# ── self-test (stub model, 1 val item) ─────────────────────────────────

if [[ "$SELF_TEST" -eq 1 ]]; then
  echo "=== Self-test: stub model, 1 val item, both runtimes ==="
  PROVIDER="${PROVIDER:-stub}" MODEL="${MODEL:-stub}"
  ST_IDS='["val_000"]'
  ST_DIR="${OUTDIR}/selftest"

  # Walker self-test
  st_walker="${ST_DIR}/walker"
  mkdir -p "$st_walker"
  printf '{"schema_version":1,"val":%s}\n' "$ST_IDS" > "${st_walker}/parts.json"
  printf '{"part":"val","holdout":0.25}\n' > "${st_walker}/subset.json"

  echo "  Running walker self-test..."
  python3 -I -c "
import json, sys
from pathlib import Path

workdir = Path(sys.argv[1])
from refactory_dsh.registry import resolve
project = Path.cwd()
_, ModeClass = resolve(project, 'sales_v1/sales_chain')
mode = ModeClass()

# Stub model: return valid JSON answers for each agent node
STUB_RESPONSES = {
    'decide': json.dumps([{'order_ids': [0], 'action': 'keep'}]),
    'choose': json.dumps({'breakdowns': ['region_month_promo']}),
    'propose': json.dumps([{'region': 'North East', 'month': 6}]),
    'select': json.dumps({'region': 'North East', 'month': 6, 'effect_pct': 0.15, 'decoy_reported': False}),
    'write_report': '# Report\n\nRegion: North East\nMonth: 6\nEffect: 15.0%\n',
}
class StubModel:
    calls = []
    def for_node(self, nid, role=''):
        c = StubModel(); c._node = nid; c.calls = self.calls; return c
    def with_tool_policy(self, p): return self
    def with_wall(self, w): return self
    def with_budget(self, b): return self
    def context(self): return {}
    def route(self): return {'worker_backend': 'dsh'}
    def complete(self, prompt, *, system='', workdir=None, cwd=None, env=None, confine=False):
        self.calls.append(getattr(self, '_node', ''))
        nid = getattr(self, '_node', '')
        for key, val in STUB_RESPONSES.items():
            if key in nid:
                return val
        return '[]'

result = mode.run(workdir, model=StubModel(), verdicts={'check_summary': 'proceed'})
print(json.dumps({'exit_ok': result.exit_ok, 'score': getattr(result, 'score', None)}, default=str))
if not result.exit_ok:
    sys.exit(1)
" "$st_walker"
  collect_json "$st_walker" "selftest_walker"

  # Spine self-test
  st_spine="${ST_DIR}/spine"
  mkdir -p "$st_spine"
  printf '{"schema_version":1,"val":%s}\n' "$ST_IDS" > "${st_spine}/parts.json"
  printf '{"part":"val","holdout":0.25}\n' > "${st_spine}/subset.json"

  echo "  Running spine self-test (uses spine drain agent with stub responses)..."
  python3 -I -c "
import json, os, subprocess, sys
from pathlib import Path

workdir = Path(sys.argv[1])
checkout = Path(sys.argv[2])
# Seed the intent ledger for the gate
from refactory_dsh.steering import Ledger
ledger = Ledger.seed(workdir, 'self-test')
ledger.verdict('check_summary', 'proceed', approval=True)

# Write declarations and graph
from refactory_dsh.registry import resolve
_, ModeClass = resolve(checkout / 'refactory', 'sales_v1/sales_chain')
mode = ModeClass()
state = mode.state_dict()
graph = mode.graph()

from refactory_dsh import lowering
lowering.write_declarations(state, workdir)
graph_dir = workdir / '.graphs'
graph_path, _ = lowering.write_mode_graph(state, graph_dir, name='chain-spine')

# Stub responses: valid JSON for each agent node
_STUB = {
    'decide': json.dumps([{'order_ids': [0], 'action': 'keep'}]),
    'choose': json.dumps({'breakdowns': ['region_month_promo']}),
    'propose': json.dumps([{'region': 'North East', 'month': 6}]),
    'select': json.dumps({'region': 'North East', 'month': 6, 'effect_pct': 0.15, 'decoy_reported': False}),
    'write_report': '# Report\n\nRegion: North East\nMonth: 6\nEffect: 15.0%\n',
}
responses = {}
for nid, n in graph.nodes.items():
    if n.kind == 'agent':
        resp = '[]'
        for key, val in _STUB.items():
            if key in nid:
                resp = val
                break
        responses[nid] = resp
resp_path = workdir / 'responses.json'
resp_path.write_text(json.dumps(responses))

drain_agent = checkout / 'packages/workflow/workflow-spine/tests/fixtures/chain-drain-agent.mts'
import shutil
node = shutil.which('node') or 'node'
python_bin = sys.executable

argv = [node, '--import', 'tsx/esm', str(drain_agent),
        str(graph_path), str(workdir), python_bin, '120000', str(resp_path)]
env = {**os.environ, 'REFACTORY_WORKDIR': str(workdir)}
done = subprocess.run(argv, capture_output=True, text=True, cwd=str(checkout), timeout=300, env=env)
print(done.stdout[-500:])
if done.returncode != 0:
    print(done.stderr[-1000:], file=sys.stderr)
sys.exit(done.returncode)
" "$st_spine" "$CHECKOUT"
  collect_json "$st_spine" "selftest_spine"

  echo ""
  echo "=== Self-test complete ==="
  echo "Results in: ${ST_DIR}"
  exit 0
fi

# ── main runs ──────────────────────────────────────────────────────────

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "=== DRY RUN (commands printed, not executed) ==="
fi
echo "Provider: ${PROVIDER}"
echo "Model:    ${MODEL}"
echo "Repeats:  ${REPEATS}"
echo "Output:   ${OUTDIR}"
echo ""

cd "${CHECKOUT}/refactory"

# V2: sales_chain on walker and spine
echo "=== V2: sales_chain walker (${REPEATS} repeats) ==="
for r in $(seq 1 "$REPEATS"); do
  run_walker "sales_v1/sales_chain" "${OUTDIR}/v2_walker_r${r}" "v2_walker_r${r}"
done

echo ""
echo "=== V2: sales_chain spine (${REPEATS} repeats) ==="
for r in $(seq 1 "$REPEATS"); do
  run_spine "sales_v1/sales_chain" "${OUTDIR}/v2_spine_r${r}" "v2_spine_r${r}"
done

# V3: pipeline_flat 3 repeats + sales_chain spine 3 repeats
echo ""
echo "=== V3: pipeline_flat (3 repeats) ==="
for r in 1 2 3; do
  run_spine "sales_v1/pipeline_flat" "${OUTDIR}/v3_flat_r${r}" "v3_flat_r${r}"
done

echo ""
echo "=== V3: sales_chain spine (3 repeats for chain-vs-flat comparison) ==="
for r in 1 2 3; do
  run_spine "sales_v1/sales_chain" "${OUTDIR}/v3_chain_r${r}" "v3_chain_r${r}"
done

# ── summary ────────────────────────────────────────────────────────────

if [[ "$DRY_RUN" -eq 0 ]]; then
  echo ""
  echo "=== Collecting summary ==="
  python3 -I -c "
import json
from pathlib import Path

outdir = Path('${OUTDIR}')
summary = {}
for d in sorted(outdir.iterdir()):
    rr = d / 'run_result.json'
    if rr.exists():
        summary[d.name] = json.loads(rr.read_text())
(outdir / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
print(f'Summary: {outdir}/summary.json')
print(f'Runs: {len(summary)}')
for name, r in summary.items():
    ok = r.get('exit_ok', r.get('completed', False))
    score = r.get('item_scores', [])
    dur = r.get('duration_s', '?')
    print(f'  {name}: ok={ok} items={len(score)} duration={dur}s')
"
fi

echo ""
echo "=== Done ==="
echo "V2 walker: ${REPEATS} repeats × 12 val items"
echo "V2 spine:  ${REPEATS} repeats × 12 val items"
echo "V3 flat:   3 repeats × 12 val items"
echo "V3 chain:  3 repeats × 12 val items"
echo "Results:   ${OUTDIR}"
