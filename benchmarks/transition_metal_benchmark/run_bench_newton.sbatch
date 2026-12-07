#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -G 1
#SBATCH -t 06:00:00
#SBATCH -J ms_newt
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_newt_t%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_newt_t%a_%A.err
#SBATCH --array=1-8

# Second-order (Newton/CIAH) SCF for the 8 points the cycle-budget extension
# could not converge.
#
#   sbatch benchmarks/transition_metal_benchmark/run_bench_newton.sbatch
#
# SHARD GROUP `newton`. One (system, functional) per task, GPU only, ONE pass.
#
#   task  1  FeBF4        1145 AO  svwn     Fe
#   task  2  FeBF4        1145 AO  pbe      Fe
#   task  3  FeBF4        1145 AO  tpss     Fe
#   task  4  rev_xx11136  1795 AO  pbe      Cr
#   task  5  rev_xx11136  1795 AO  svwn     Cr
#   task  6  porphy       1949 AO  pbe      Fe
#   task  7  porphy       1949 AO  m06-2x   Fe
#   task  8  rev_xx11193  1059 AO  svwn     Cr
#
# WHY THESE 8. They are exactly the tasks of job 60399158 (`cycle_extend`,
# max_cycle 300) that finished NOT CONVERGED. The other two of that job's
# ten -- FeBF4/m06-2x (142 cyc) and porphy/pbe0 (103 cyc) -- converged and
# are done; they are not repeated here.
#
# 7 of the 8 are pure functionals (svwn x3, pbe x3, tpss x1); porphy/m06-2x
# is the only hybrid. 5 points are Fe (FeBF4, porphy), 3 are Cr
# (rev_xx11136, rev_xx11193).
#
# WHY NEWTON AND NOTHING ELSE. The `cr` group already ran this experiment on
# its own two systems and the result is unambiguous:
#
#   pass B  --second-order        converged 24 of 24 points, both devices,
#                                 GPU == CPU to ~1e-8 every time
#   pass C  --damp 0.3 --level-shift 0.3 --diis-start-cycle 8, max_cycle 300
#                                 failed at 300 cycles on most of the same
#                                 points
#
# So there is no pass C here. Damping is not the follow-up; Newton is. On
# GPU Newton was also frequently CHEAPER in wall clock than a plain 300-cycle
# pass (rev_xx11118/pbe: 241 s vs 343 s).
#
# More cycles is likewise ruled out: across the 8, going from 100 to 300
# cycles moved the energy by ~1 mHa or less (FeBF4/svwn -2646.14743 ->
# -2646.14621; porphy/pbe -3775.86752 -> -3775.86965). These trajectories
# oscillate in a shallow basin, they do not creep toward a solution.
#
# max_cycle stays at the default 100 -- the same budget Newton converged all
# 24 cr points within. scf_opts therefore reads exactly {"second_order":true},
# identical to cr pass B, so these records key and compare against that set.
#
# ONE PASS ONLY, BY DESIGN. If a point does not converge under Newton, that is
# an accepted outcome: it is recorded as non-converged and the campaign moves
# on. Do not add a further escalation without new evidence.
#
# TIMING IS NOT COMPARABLE. scf_opts is non-empty, so run_bench.py stamps
# timing_comparable_to_plain_sweep=False. These rows must never enter the
# headline speedup table, and the node is deliberately NOT --exclusive since
# nothing here is a timing record.
#
# SIZING. Measured Newton/plain-100 GPU wall ratio in the cr group: 1.2-3.0x.
# Applied to each point's own plain-100 wall:
#
#   rev_xx11193 svwn    182 s  ->  <=  9 min
#   FeBF4       svwn    310 s  ->  <= 16 min
#   FeBF4       pbe     307 s  ->  <= 15 min
#   FeBF4       tpss    328 s  ->  <= 16 min
#   rev_xx11136 svwn    618 s  ->  <= 31 min
#   rev_xx11136 pbe     646 s  ->  <= 32 min
#   porphy      pbe     677 s  ->  <= 34 min
#   porphy      m06-2x 3140 s  ->  <= 2.6 h      <-- the one that sets -t
#
# -t 06:00:00 gives ~2.3x margin on the worst task.
#
# RISK: memory. Newton/CIAH holds extra vectors for the Hessian-vector
# products on top of the SCF itself, and porphy (1949 AO) with M06-2X exact
# exchange on a 40 GB A100 is the largest second-order run attempted in this
# campaign -- the cr group's Newton runs topped out at 692 AO. If task 7 dies
# on an OOM rather than a wall-clock limit, that is the expected failure and
# it does not invalidate tasks 1-6 and 8, which are independent.
#
# Afterwards:
#   grep -L '"converged":true' results_newton_*.jsonl   # any still unconverged
#   python make_manifest.py --check   # must still read 960/960 -- these
#                                     # files are reruns, outside the owed count

set -euo pipefail

T="${SLURM_ARRAY_TASK_ID:-1}"
UIDS=(FeBF4 FeBF4 FeBF4 rev_xx11136 rev_xx11136 porphy porphy rev_xx11193)
XCS=(svwn pbe tpss pbe svwn pbe m06-2x svwn)
UID_="${UIDS[$((T-1))]}"
XC="${XCS[$((T-1))]}"
export BENCH_GROUP=newton

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh
export OMP_NUM_THREADS=16

TAG="${UID_}_${XC}"
OUT="$BENCH/results_newton_${TAG}.jsonl"
echo "task $T -> $UID_ $XC -> $OUT"

ARGS=(--only "$UID_"
      --basis def2-tzvp
      --functionals "$XC"
      --devices gpu
      --grid 75 302
      --conv-tol 1e-9
      --max-cycle 100
      --second-order
      --out "$OUT"
      --resume)

echo "=== manifest ==="
python "$BENCH/run_bench.py" "${ARGS[@]}" --manifest "$BENCH/manifests/newton_${TAG}.json"

echo "=== run ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${ARGS[@]}"

echo "task $T ($TAG) done"
