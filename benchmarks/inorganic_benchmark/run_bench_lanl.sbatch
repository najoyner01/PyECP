#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -G 1
#SBATCH --exclusive
#SBATCH -t 18:00:00
#SBATCH -J lanl_fblock
#SBATCH -o logs/lanl_fblock_%j.out
#SBATCH -e logs/lanl_fblock_%j.err

# LANL f-element benchmark, GPU vs CPU -- v2 engine (adaptive K decontraction +
# h1e cache, see docs/V2_REVISION_PLAN.md and commit 9f8e54755).
#
#   mkdir -p logs && sbatch benchmarks/inorganic_benchmark/run_bench_lanl.sbatch
#
# 39 lanthanide and actinide coordination complexes from lanl_benchmark.json at
# their experimental geometries -- 16 to 211 atoms, 570 to 3747 AO, 33 of them
# open shell, charges -2..+1. See systems_lanl.py for the table.
#
# BASIS. def2-TZVP throughout, the same as run_bench.sbatch, with exactly one
# substitution: the f-block metal takes the Stuttgart-Koeln RSC ECP and valence
# basis, because PySCF's def2 sets stop before the f block and cover neither
# the eight lanthanides nor the six actinides in this set. Iodine keeps its
# def2 ECP.
#
# FUNCTIONALS. pbe, b3lyp and pbe0 -- one GGA plus both global hybrids, up from
# this set's own default of pbe/b3lyp (see LANL_FUNCTIONALS in run_bench.py),
# to confirm single-point functionality across the whole requested set before
# moving on to full geometry optimizations.
#
# DENSITY FITTING is on (the default for this set). Direct SCF at 3747 AO is
# not tractable on the CPU side. The def2 auxiliary sets also omit the
# actinides, so the aux basis is generated per molecule by make_auxbasis.
#
# CPU AO CAP. --max-nao-cpu 1800 runs the CPU leg for 21 of the 39 systems and
# records a skip for the rest, so the GPU still sweeps everything while the
# paired GPU/CPU comparison stays inside the wall clock. Raise the cap and
# resubmit to pair more of them -- a skip does not count as done, so --resume
# will pick those up rather than step over them.
#
# --exclusive so no co-tenant job perturbs the CPU timings; the CPU side is
# still pinned to 16 threads (see below) because that is the comparison point,
# not because that is all the node has.
#
# Longer wall clock than either def2 job: these are 100x the AO count of the
# 36-element sets, most are unrestricted, 31 of the 39 rows are flagged in the
# source spreadsheet as hard to converge (those get a level shift, damping and
# a raised cycle cap, applied identically on both devices), and this run adds
# a third functional on top of the set's own pbe/b3lyp default.
#
# Resubmitting is safe: --resume skips (system, functional, basis, device,
# method) tuples already recorded, so a job killed at the wall clock loses
# nothing. Writes results_lanl.jsonl / report_lanl.{md,csv,png,pdf} and does
# not touch results.jsonl or results_neutral.jsonl.
#
# READING THE RESULTS. The two devices build their own initial guesses, and on
# an open-shell f element that is often enough to land them in different SCF
# solutions. A large dE here usually means "different solution", not "broken
# GPU kernel" -- check `converged`, `cycles` and <S^2> before concluding
# otherwise.

set -euo pipefail

# Resolve the repo from the submit directory rather than hardcoding it.
# Slurm copies this script to a spool dir, so $BASH_SOURCE is useless here;
# SLURM_SUBMIT_DIR is the directory sbatch was invoked from, which the header
# above already requires to be the repo root. Hardcoding the path meant a
# renamed checkout sourced a stale env.sh and benchmarked the wrong tree --
# job 59175582 is the cautionary tale (see run_bench_tm.sbatch).
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    REPO="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
else
    REPO="$PWD"
fi
if [[ ! -f "$REPO/env.sh" ]]; then
    echo "error: no env.sh in '$REPO'." >&2
    echo "Submit from the repo root: cd <repo> && sbatch benchmarks/inorganic_benchmark/run_bench_lanl.sbatch" >&2
    exit 1
fi
source "$REPO/env.sh"
cd "$REPO"

echo "REPO=$REPO"

# env.sh sets OMP_NUM_THREADS=8; the benchmark's comparison point is 16 threads.
export OMP_NUM_THREADS=16

nvidia-smi -L
python -c "import cupy; print('cupy', cupy.__version__, 'cc', cupy.cuda.Device(0).compute_capability)"

srun -n 1 --gpus-per-task=1 python benchmarks/inorganic_benchmark/run_bench.py \
    --systems lanl \
    --basis def2-tzvp \
    --functionals pbe b3lyp pbe0 \
    --cpu-threads 16 \
    --grid 75 302 \
    --conv-tol 1e-8 \
    --max-nao-cpu 1800 \
    --resume

python benchmarks/inorganic_benchmark/make_report.py \
    --results benchmarks/inorganic_benchmark/results_lanl.jsonl \
    --prefix report_lanl
