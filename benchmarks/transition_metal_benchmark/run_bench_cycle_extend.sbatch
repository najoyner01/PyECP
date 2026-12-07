#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -G 1
#SBATCH -t 03:30:00
#SBATCH -J ms_cycx
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cycx_t%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cycx_t%a_%A.err
#SBATCH --array=1-10

# Cycle-budget extension for 10 GPU points that hit the plain sweep's
# max_cycle=100 cap with an energy that looks right, not broken:
#
#   - no CPU partner to cross-check against (all 10 are >1000 AO, GPU-only
#     group), but for 7 of them the non-converged energy already sits well
#     inside the system's normal functional-to-functional spread; the other
#     3 (FeBF4/svwn, rev_xx11136/svwn, rev_xx11193/svwn) are SVWN cases,
#     which legitimately differ from a system's hybrid energies by 10-20 Ha
#     -- the same pattern confirmed benign on rev_xx11146/rev_xx11166 via a
#     CPU cross-check there.
#   - distinct from the three systems whose plain energy is wrong by
#     hundreds-to-thousands of Ha (rev_xx11135, rev_xx11136/tpss, porphy/
#     svwn+tpss, pp5, Sc2SC76) -- those are a GPU correctness bug, not a
#     cycle-budget problem, and do NOT belong in this job.
#   - distinct from rev_xx11118/pbe0, rev_xx11194/b3lyp+tpss, which looked
#     like the same "just needs more cycles" pattern but are already
#     resolved: they're inside the existing `cr` group and its Newton
#     (second_order) pass already converged them.
#
# ONE CHANGE from plain: --max-cycle 300 (vs the default 100). Everything
# else -- basis, grid, conv_tol, no damping/level-shift/second-order -- is
# untouched, so this is the same algorithm given more budget, not a
# different one. That said: raising max_cycle stamps scf_opts, so per
# run_bench.py's own rule these records are NOT "plain" and
# timing_comparable_to_plain_sweep reads False. They do not enter the
# headline speedup table and are not folded into results_microsoft_gpu_s*.
#
#   task  1  FeBF4        1145 AO  svwn
#   task  2  FeBF4        1145 AO  pbe
#   task  3  FeBF4        1145 AO  tpss
#   task  4  FeBF4        1145 AO  m06-2x
#   task  5  rev_xx11136  1795 AO  pbe
#   task  6  rev_xx11136  1795 AO  svwn
#   task  7  porphy       1949 AO  pbe
#   task  8  porphy       1949 AO  pbe0
#   task  9  porphy       1949 AO  m06-2x
#   task 10  rev_xx11193  1059 AO  svwn
#
# Sizing: linear extrapolation of the plain run's per-cycle cost to 300
# cycles (worst case, assuming it never converges) tops out at ~2.6 h for
# porphy's two hybrids (31 s/cycle at 1949 AO); everything else is under
# 35 min. -t 03:30:00 gives margin. Not --exclusive: this is not a timing
# record, so a shared node is fine.
#
# If a point still doesn't converge at 300 cycles, the next step is the
# `cr` group's own escalation order (second_order, then damp/level_shift),
# not a further cycle increase.
#
# After all tasks finish:
#   grep -L '"converged":true' results_cycle_extend_*.jsonl   # any still bad?
#   python make_manifest.py --check   # must still read 960/960 -- these
#                                      # files are outside the owed count

set -euo pipefail

T="${SLURM_ARRAY_TASK_ID:-1}"
UIDS=(FeBF4 FeBF4 FeBF4 FeBF4 rev_xx11136 rev_xx11136 porphy porphy porphy rev_xx11193)
XCS=(svwn pbe tpss m06-2x pbe svwn pbe pbe0 m06-2x svwn)
UID_="${UIDS[$((T-1))]}"
XC="${XCS[$((T-1))]}"
export BENCH_GROUP=cycle_extend

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh
export OMP_NUM_THREADS=16

TAG="${UID_}_${XC}"
OUT="$BENCH/results_cycle_extend_${TAG}.jsonl"
echo "task $T -> $UID_ $XC -> $OUT"

ARGS=(--only "$UID_"
      --basis def2-tzvp
      --functionals "$XC"
      --devices gpu
      --grid 75 302
      --conv-tol 1e-9
      --max-cycle 300
      --out "$OUT"
      --resume)

echo "=== manifest ==="
python "$BENCH/run_bench.py" "${ARGS[@]}" --manifest "$BENCH/manifests/cycle_extend_${TAG}.json"

echo "=== run ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${ARGS[@]}"

echo "task $T ($TAG) done"
