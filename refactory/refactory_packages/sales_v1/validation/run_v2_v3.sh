#!/usr/bin/env bash
# Lab runner for real V2/V3 runs (not tests — real model, real runtimes).
#
# V2: Run sales_chain on 12 val datasets on walker and spine.
# V3: Run pipeline_flat on the same 12 val datasets with 3 repeats.
#
# Uses only train/val items, never test.
#
# Usage:
#   ./run_v2_v3.sh <checkout-path> <model-profile>
#
# Example:
#   ./run_v2_v3.sh /home/user/refactory claude-opus-4-6
#
# Outputs per-run JSON to <checkout-path>/validation_results/<timestamp>/

set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <checkout-path> <model-profile>" >&2
    exit 1
fi

CHECKOUT="$(cd "$1" && pwd)"
MODEL_PROFILE="$2"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTDIR="${CHECKOUT}/validation_results/${TIMESTAMP}"
mkdir -p "${OUTDIR}"

cd "${CHECKOUT}/refactory"

echo "=== Sales V1 Chain Validation ==="
echo "Checkout:  ${CHECKOUT}"
echo "Model:     ${MODEL_PROFILE}"
echo "Output:    ${OUTDIR}"
echo "Timestamp: ${TIMESTAMP}"
echo ""

# Val dataset seeds: 2000–2011 (12 datasets, never test which is 3000+)
VAL_SEEDS=(2000 2001 2002 2003 2004 2005 2006 2007 2008 2009 2010 2011)

# ── V2: sales_chain on walker and spine ──────────────────────────────────

echo "=== V2: sales_chain on walker ==="
for seed in "${VAL_SEEDS[@]}"; do
    dataset_id="val_$(printf '%03d' $((seed - 2000)))"
    rundir="${OUTDIR}/v2_walker_${dataset_id}"
    mkdir -p "${rundir}"
    echo "  Running ${dataset_id} on walker..."
    python -m refactory_dsh.cli run \
        --mode sales_v1/sales_chain \
        --model "${MODEL_PROFILE}" \
        --dataset-id "${dataset_id}" \
        --workdir "${rundir}" \
        --runtime walker \
        --verdicts '{"check_summary": "proceed"}' \
        2>&1 | tee "${rundir}/run.log" || true
    echo "  Done: ${dataset_id} on walker"
done

echo ""
echo "=== V2: sales_chain on spine ==="
for seed in "${VAL_SEEDS[@]}"; do
    dataset_id="val_$(printf '%03d' $((seed - 2000)))"
    rundir="${OUTDIR}/v2_spine_${dataset_id}"
    mkdir -p "${rundir}"
    echo "  Running ${dataset_id} on spine..."
    python -m refactory_dsh.cli run \
        --mode sales_v1/sales_chain \
        --model "${MODEL_PROFILE}" \
        --dataset-id "${dataset_id}" \
        --workdir "${rundir}" \
        --runtime spine \
        --verdicts '{"check_summary": "proceed"}' \
        2>&1 | tee "${rundir}/run.log" || true
    echo "  Done: ${dataset_id} on spine"
done

# ── V3: pipeline_flat with 3 repeats ────────────────────────────────────

echo ""
echo "=== V3: pipeline_flat (3 repeats) ==="
for repeat in 1 2 3; do
    for seed in "${VAL_SEEDS[@]}"; do
        dataset_id="val_$(printf '%03d' $((seed - 2000)))"
        rundir="${OUTDIR}/v3_flat_r${repeat}_${dataset_id}"
        mkdir -p "${rundir}"
        echo "  Running ${dataset_id} repeat ${repeat}..."
        python -m refactory_dsh.cli run \
            --mode sales_v1/pipeline_flat \
            --model "${MODEL_PROFILE}" \
            --dataset-id "${dataset_id}" \
            --workdir "${rundir}" \
            --runtime walker \
            2>&1 | tee "${rundir}/run.log" || true
        echo "  Done: ${dataset_id} repeat ${repeat}"
    done
done

# ── Summary ─────────────────────────────────────────────────────────────

echo ""
echo "=== Summary ==="
echo "V2 walker runs: ${#VAL_SEEDS[@]}"
echo "V2 spine runs:  ${#VAL_SEEDS[@]}"
echo "V3 flat runs:   $((${#VAL_SEEDS[@]} * 3))"
echo "Total runs:     $((${#VAL_SEEDS[@]} * 2 + ${#VAL_SEEDS[@]} * 3))"
echo "Results in:     ${OUTDIR}"
echo ""

# Collect per-run JSON results
python3 -c "
import json, os, sys
from pathlib import Path

outdir = Path('${OUTDIR}')
results = {'v2_walker': [], 'v2_spine': [], 'v3_flat': []}
for d in sorted(outdir.iterdir()):
    if not d.is_dir():
        continue
    score_file = d / '.refactory' / 'result.json'
    entry = {'dataset': d.name, 'completed': score_file.exists()}
    if score_file.exists():
        try:
            entry['result'] = json.loads(score_file.read_text())
        except Exception:
            entry['result'] = None
    if d.name.startswith('v2_walker'):
        results['v2_walker'].append(entry)
    elif d.name.startswith('v2_spine'):
        results['v2_spine'].append(entry)
    elif d.name.startswith('v3_flat'):
        results['v3_flat'].append(entry)
summary_path = outdir / 'summary.json'
summary_path.write_text(json.dumps(results, indent=2, default=str))
print(f'Summary written to {summary_path}')
" || echo "Warning: could not collect summary"
