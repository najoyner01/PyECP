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
#SBATCH -J ms_cpu
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cpu_s%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cpu_s%a_%A.err
#SBATCH --array=1-6

# Microsoft TM set -- CPU leg, the 46 systems <= 1000 AO, sharded 6 ways.
#
#   sbatch benchmarks/transition_metal_benchmark/run_bench_ms_cpu.sbatch
#
# SHARD GROUP `cpu`. Same shape as the gpu runner: manifest first, own
# results file per task, make_manifest.py at the end. K= and --array must
# agree.
#
# WHAT IS MEASURED. Plain first-order RKS at 16 threads, no convergence aids:
# these ARE the CPU reference timings. --exclusive is mandatory here -- a
# co-tenant would corrupt them. 16 threads is the comparison point, not the
# node's capacity. The CPU reference is built FRESH from the Mole, never via
# to_cpu() of a converged GPU object.
#
# WHY 6 AND NOT 4. 234 runs, ~78 h total. K=4 gives a 20.6 h longest shard --
# inside 24 h, but the estimate assumes 20 cycles and converged systems in
# the data went to 42. K=6 gives 14.3 h longest, 1.7x margin, same node-hours.
#
# --max-nao 1000 drops the 64 larger systems from the sweep entirely so no
# task spends time building Moles it would only skip; --max-nao-cpu 1000 is
# the cap that defines "owed" and is kept for the record.
#
# EXCLUDED. rev_xx11118 and rev_xx11194 -> shard group `cr`.

set -euo pipefail

K=6
I="${SLURM_ARRAY_TASK_ID:-1}"
export BENCH_GROUP=cpu

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh

export OMP_NUM_THREADS=16

OUT="$BENCH/results_microsoft_cpu_s${I}of${K}.jsonl"
MAN="$BENCH/manifests/cpu_s${I}of${K}.json"

ARGS=(--basis def2-tzvp
      --exclude rev_xx11118 rev_xx11194
      --functionals svwn pbe tpss b3lyp pbe0 m06-2x
      --devices cpu
      --cpu-threads 16
      --grid 75 302
      --conv-tol 1e-9
      --max-nao 1000
      --max-nao-cpu 1000
      --shard "${I}/${K}"
      --out "$OUT"
      --resume)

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
        if r.get('kind') == 'run' and r.get('device') == 'cpu' \
                and not r.get('scf_opts'):
            fo.write(line); n += 1
print(f'seeded {dst} with {n} prior cpu records for --resume')
PY
fi

echo "=== manifest ==="
python "$BENCH/run_bench.py" "${ARGS[@]}" --manifest "$MAN"

echo "=== run shard $I/$K ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${ARGS[@]}"

echo "=== refresh group manifest ==="
python "$BENCH/make_manifest.py" --group cpu
echo "shard $I/$K done -> $OUT"
