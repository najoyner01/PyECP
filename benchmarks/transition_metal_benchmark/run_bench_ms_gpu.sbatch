#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -G 1
#SBATCH --exclusive
#SBATCH -t 24:00:00
#SBATCH -J ms_gpu
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_gpu_s%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_gpu_s%a_%A.err
#SBATCH --array=1-4

# Microsoft TM set -- GPU leg, all 110 systems, sharded 4 ways.
#
#   sbatch benchmarks/transition_metal_benchmark/run_bench_ms_gpu.sbatch
#
# SHARD GROUP `gpu`. K is set in two places that must agree: --array=1-K
# above and K= below. Each array task:
#
#   1. writes manifests/gpu_s<I>of<K>.json -- the exact point list it will
#      attempt, with settings, estimate and provenance -- BEFORE any SCF;
#   2. runs its shard, appending to results_microsoft_gpu_s<I>of<K>.jsonl;
#   3. is independent of every other task: no shared file, no ordering.
#
# After all tasks finish:
#   python make_manifest.py --group gpu      # manifests/gpu.md, with results
#   cat results_microsoft_gpu_s*.jsonl >> results_microsoft.jsonl
#
# WHAT IS MEASURED. Plain first-order RKS, library defaults, no convergence
# aids: these ARE the headline GPU timings. --exclusive for that reason --
# the 52 GPU timings already recorded were taken on an exclusive node and
# this keeps the dataset uniform. (-c 128 would have blocked co-tenants
# anyway; --exclusive makes the intent explicit and auditable via
# OverSubscribe=NO on the job record.)
#
# SIZING. 618 runs remaining, ~47 GPU-hours by the per-cycle model (lower
# bound; see run_bench.py COST_MODEL). Round-robin over the AO-sorted list
# gives 4 shards of ~11.7 h each, spread ~1.5 h -- 2x margin inside 24 h.
# 86% of the work is in the 64 systems above 1000 AO; the largest (2767 AO)
# is ~2 h for its six functionals. Nothing above 692 AO has been run before,
# so the first >2000 AO hybrid in each shard is the one to watch for memory.
#
# EXCLUDED. rev_xx11118 and rev_xx11194 (the two non-converging Cr systems)
# belong to shard group `cr` and are not touched here.

set -euo pipefail

K=4
I="${SLURM_ARRAY_TASK_ID:-1}"
export BENCH_GROUP=gpu

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh

OUT="$BENCH/results_microsoft_gpu_s${I}of${K}.jsonl"
MAN="$BENCH/manifests/gpu_s${I}of${K}.json"

ARGS=(--basis def2-tzvp
      --exclude rev_xx11118 rev_xx11194
      --functionals svwn pbe tpss b3lyp pbe0 m06-2x
      --devices gpu
      --grid 75 302
      --conv-tol 1e-9
      --shard "${I}/${K}"
      --out "$OUT"
      --resume)

# --resume must see the already-recorded 104 points, which live in the main
# file, not in this shard's file. Seed the shard file with those lines once
# (gpu records only; a cpu line in a gpu shard file would be misleading).
if [[ ! -s "$OUT" && -s "$BENCH/results_microsoft.jsonl" ]]; then
    python - "$BENCH/results_microsoft.jsonl" "$OUT" <<'PY'
import json, sys
src, dst = sys.argv[1:3]
n = 0
with open(src) as fi, open(dst, 'w') as fo:
    for line in fi:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get('kind') == 'run' and r.get('device') == 'gpu' \
                and not r.get('scf_opts'):
            fo.write(line); n += 1
print(f'seeded {dst} with {n} prior gpu records for --resume')
PY
fi

echo "=== manifest ==="
python "$BENCH/run_bench.py" "${ARGS[@]}" --manifest "$MAN"

echo "=== run shard $I/$K ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${ARGS[@]}"

echo "=== refresh group manifest ==="
python "$BENCH/make_manifest.py" --group gpu
echo "shard $I/$K done -> $OUT"
