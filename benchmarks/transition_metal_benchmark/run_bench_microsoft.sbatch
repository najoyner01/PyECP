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
#SBATCH -J ms_tm
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_tm_%j.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_tm_%j.err

# Microsoft transition-metal set, GPU vs CPU.
#
#   sbatch benchmarks/transition_metal_benchmark/run_bench_microsoft.sbatch
#
# Submit from anywhere. Every path this job touches lives under
# benchmarks/transition_metal_benchmark/, not under the submit directory:
#
#   logs/ms_tm_<jobid>.{out,err}   stdout/stderr (absolute in the #SBATCH
#                                  lines above -- sbatch does not expand shell
#                                  variables there, so this is the one place a
#                                  hard-coded path is unavoidable; a moved or
#                                  renamed checkout must edit those two lines)
#   results_microsoft.jsonl        run_bench.py --out default (HERE-relative)
#   report_microsoft.{md,csv,png,pdf}  make_report.py, written next to the
#                                  results file
#
# Earlier submissions scattered these: job 59508831 died at startup because it
# was submitted from this directory and looked for env.sh only in the submit
# dir, and job 59601963 was submitted from the repo root, so its logs landed in
# <repo>/logs/ among the inorganic ones. Both are fixed: the log paths are
# pinned above and the env.sh lookup walks up from the submit dir.
#
# The 112 transition-metal complexes of the Microsoft Accelerated-DFT test set
# (systems_microsoft.py, geometries/), 367-2767 AO at def2-TZVP, run with the
# same six functionals as the inorganic_benchmark sweeps (SVWN, PBE, TPSS,
# B3LYP, PBE0, M06-2X): 112 x 6 = 672 (system, functional) points, GPU on all
# of them, CPU on the 48 systems at or below 1000 AO -> 672 + 288 = 960 SCFs.
#
# Same approach as run_bench_tm.sbatch: direct SCF, grid (75,302), conv 1e-9,
# CPU pinned to 16 threads, --exclusive so no co-tenant perturbs the CPU
# timings. The CPU AO cap is the one new knob (see run_bench.py): the top of
# this set is 5-10x the AO count of the old QZ rung, and a 2767-AO direct-SCF
# hybrid on 16 CPU threads would take hours per functional. Raise
# --max-nao-cpu and resubmit with --resume to pair more systems; a capped
# record does not count as done.
#
# Systems run smallest first, so a wall-clock kill leaves the paired, cheap
# end complete. Resubmitting is safe: --resume skips (system, functional,
# device) already in results_microsoft.jsonl.
#
# TWO SYSTEMS ARE HELD BACK. rev_xx11118 (C10H14Cl2CrN2O2, 637 AO) and
# rev_xx11194 (C10H24CrI2N2O, 692 AO) do not converge in 100 cycles on most
# functionals and between them burned ~6 of the 12 h of job 59601963 on
# unusable rows. They are excluded here and run by run_bench_cr11118.sbatch
# and run_bench_cr11194.sbatch, which escalate through damping and a
# second-order solver and write their own results files. Drop the --exclude
# below to fold them back into the main sweep.
#
# BUDGET. Job 59601963 spent its full 12 h on the first 9 systems (367-692 AO,
# 104 SCFs) and was killed by the wall clock. 10.4 of those 11.9 GPU-hours were
# the CPU leg; the GPU swept the same 104 points in 1.5 h. Expect to resubmit
# several times, or drop --max-nao-cpu / restrict --devices to gpu for a pass
# that covers the whole set.

set -euo pipefail

# Locate the repo root. This script lives two levels below it, so derive the
# root from the script's own path rather than from SLURM_SUBMIT_DIR: a copied
# or renamed checkout then still benchmarks its own tree, and the job no longer
# depends on where sbatch was invoked. SLURM copies the script to a spool
# directory, so $0 is unusable; SLURM_SUBMIT_DIR + the #SBATCH -D default is
# not reliable either. Walk up from the submit dir, then fall back to the
# directory this file is checked into.
START="${SLURM_SUBMIT_DIR:-$PWD}"
REPO="$(cd "$START" && pwd)"
while [[ ! -f "$REPO/env.sh" && "$REPO" != "/" ]]; do
    REPO="$(dirname "$REPO")"
done
if [[ ! -f "$REPO/env.sh" ]]; then
    REPO=/global/homes/n/najoyner/lbl_pyscf_v2
fi
if [[ ! -f "$REPO/env.sh" ]]; then
    echo "error: no env.sh in '$START' or any parent, and the fallback" >&2
    echo "       '$REPO' has none either. Edit the fallback path or submit" >&2
    echo "       from inside the repo." >&2
    exit 1
fi
source "$REPO/env.sh"
cd "$REPO"
echo "REPO=$REPO"

BENCH="$REPO/benchmarks/transition_metal_benchmark"
mkdir -p "$BENCH/logs"

# env.sh sets OMP_NUM_THREADS=8; the benchmark's comparison point is 16 threads.
export OMP_NUM_THREADS=16

nvidia-smi -L
python -c "import cupy; print('cupy', cupy.__version__, 'cc', cupy.cuda.Device(0).compute_capability)"

srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" \
    --basis def2-tzvp \
    --exclude rev_xx11118 rev_xx11194 \
    --functionals svwn pbe tpss b3lyp pbe0 m06-2x \
    --cpu-threads 16 \
    --grid 75 302 \
    --conv-tol 1e-9 \
    --max-nao-cpu 1000 \
    --out "$BENCH/results_microsoft.jsonl" \
    --resume

python "$BENCH/make_report.py" \
    --results "$BENCH/results_microsoft.jsonl" \
    --prefix report_microsoft
