#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -G 1
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -J ms_cr
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cr_t%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cr_t%a_%A.err
#SBATCH --array=1-12

# The two non-converging Cr complexes, one (system, functional) per task.
#
#   sbatch benchmarks/transition_metal_benchmark/run_bench_cr.sbatch
#
# SHARD GROUP `cr`. 2 systems x 6 functionals = 12 array tasks; each runs ONE
# functional on BOTH devices through three passes into its own results file.
#
#   task  1- 6  rev_xx11118  C10H14Cl2CrN2O2  637 AO  svwn pbe tpss b3lyp pbe0 m06-2x
#   task  7-12  rev_xx11194  C10H24CrI2N2O    692 AO  svwn pbe tpss b3lyp pbe0 m06-2x
#
# WHY THESE TWO ARE SPECIAL. In job 59601963 they failed to converge in 100
# cycles on 12 of 22 attempted points and burned ~6 of the job's 12 h doing
# it. They are NOT large (4th and 9th smallest of 112); 21 other Cr systems
# up to 2203 AO converged normally. One row demands an answer, not a
# shrug: rev_xx11118/B3LYP converged on BOTH devices and still differs by
# 3.1e-3 Ha. That is either two SCF solutions or a gpu4pyscf bug, and this
# job is how we find out.
#
# THE THREE PASSES, in this order, all --resume into one file per task:
#
#   A  plain, max_cycle 100        the library-default record. 10 of the 12
#                                  (xc, system) pairs already have one from
#                                  job 59601963 and are skipped; this fills
#                                  the two that job never reached
#                                  (rev_xx11194 pbe0, m06-2x). Timing IS
#                                  comparable to the main sweep.
#   B  --second-order              Newton/CIAH. Most likely to converge and
#                                  the decisive test for B3LYP, so it goes
#                                  before anything that might eat the clock.
#   C  --damp 0.3 --level-shift 0.3 --diis-start-cycle 8, max_cycle 300
#                                  first-order stabilisation; a second,
#                                  independent route to a converged energy.
#
# Passes B and C are stamped scf_opts and are REFERENCE-ENERGY runs. Their
# wall times are not speedups and the manifest says so.
#
# Plain-at-300-cycles was considered and dropped: at ~20-30 s/cycle on the
# CPU it is 1.7-2.5 h per functional for a trajectory that had already
# diverged at 100, and it starves the passes that can actually converge.
#
# Afterwards:
#   python make_manifest.py --group cr
#   python summarize_hard.py --results results_cr_*.jsonl   (per task file)

set -euo pipefail

T="${SLURM_ARRAY_TASK_ID:-1}"
UIDS=(rev_xx11118 rev_xx11194)
XCS=(svwn pbe tpss b3lyp pbe0 m06-2x)
UID_="${UIDS[$(( (T-1) / 6 ))]}"
XC="${XCS[$(( (T-1) % 6 ))]}"
export BENCH_GROUP=cr

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh
export OMP_NUM_THREADS=16

TAG="${UID_}_${XC}"
OUT="$BENCH/results_cr_${TAG}.jsonl"
echo "task $T -> $UID_ $XC -> $OUT"

COMMON=(--only "$UID_"
        --basis def2-tzvp
        --functionals "$XC"
        --devices gpu cpu
        --cpu-threads 16
        --grid 75 302
        --conv-tol 1e-9
        --max-nao-cpu 0
        --out "$OUT"
        --resume)

# seed with this (system, xc)'s prior plain records so pass A resumes
if [[ ! -s "$OUT" && -s "$BENCH/results_microsoft.jsonl" ]]; then
    python - "$BENCH/results_microsoft.jsonl" "$OUT" "$UID_" "$XC" <<'PY'
import json, sys
src, dst, uid, xc = sys.argv[1:5]
n = 0
with open(src) as fi, open(dst, 'w') as fo:
    for line in fi:
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (r.get('kind') == 'run' and r.get('formula') == uid
                and r.get('xc') == xc and not r.get('scf_opts')):
            fo.write(line); n += 1
print(f'seeded {dst} with {n} prior plain records')
PY
fi

PASS_A=(--max-cycle 100)
PASS_B=(--max-cycle 100 --second-order)
PASS_C=(--max-cycle 300 --damp 0.3 --level-shift 0.3 --diis-start-cycle 8)

echo "=== manifests (one per pass) ==="
python "$BENCH/run_bench.py" "${COMMON[@]}" "${PASS_A[@]}" --manifest "$BENCH/manifests/cr_${TAG}_A_plain.json"
python "$BENCH/run_bench.py" "${COMMON[@]}" "${PASS_B[@]}" --manifest "$BENCH/manifests/cr_${TAG}_B_newton.json"
python "$BENCH/run_bench.py" "${COMMON[@]}" "${PASS_C[@]}" --manifest "$BENCH/manifests/cr_${TAG}_C_damped.json"

echo "=== pass A: plain ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${COMMON[@]}" "${PASS_A[@]}" || true
echo "=== pass B: second order ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${COMMON[@]}" "${PASS_B[@]}" || true
echo "=== pass C: damped ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${COMMON[@]}" "${PASS_C[@]}" || true
# `|| true`: run_bench exits 1 if any SCF raised; a failure in one pass must
# not skip the next, and the failure is in the record either way.

echo "=== summary ==="
python "$BENCH/summarize_hard.py" --results "$OUT" || true
python "$BENCH/make_manifest.py" --group cr
echo "task $T ($TAG) done"
