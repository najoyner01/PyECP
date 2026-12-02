#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -G 1
#SBATCH --exclusive
#SBATCH -t 48:00:00
#SBATCH -J lanl_pair
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/inorganic_benchmark/logs/lanl_t%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/inorganic_benchmark/logs/lanl_t%a_%A.err

# LANL f-element benchmark as a Slurm array: EVERY system paired GPU/CPU,
# PBE + PBE0 only (2026-11-09 decision; supersedes the serial 18 h
# run_bench_lanl.sbatch, whose CPU leg stopped at 1800 AO and which also ran
# b3lyp).
#
#   python benchmarks/inorganic_benchmark/make_lanl_tasks.py      # once
#   sbatch -t <wall> --array=<A>-<B> benchmarks/inorganic_benchmark/run_bench_lanl_array.sbatch
#
# make_lanl_tasks.py prints the exact sbatch lines (12 h / 24 h / 48 h
# buckets). Always pass --array. Submit from ANY directory: the repo is
# resolved from this script's real path, not from the submit dir -- the
# submit-dir requirement is what killed job 60809703 in 9 s.
#
# Task T reads row T of tasks_lanl.tsv (system, functionals, wall). Every
# task runs BOTH devices; run_bench.py orders functional -> device, so the
# GPU/CPU pair for one functional completes before the next functional
# starts, and a wall-clock kill leaves whole pairs behind.
#
# WHAT IS MEASURED. Unchanged from run_bench_lanl.sbatch except the
# functional list and the CPU cap: def2-TZVP with Stuttgart RSC on the
# f-block metal, density fitting with a per-molecule aux basis, UKS for the
# 33 open-shell rows, grid (75,302), conv_tol 1e-8, the LANL 200-cycle cap,
# and the per-row convergence aids (level shift 0.2 / damp 0.3) applied to
# both devices alike. --max-nao-cpu 4000 is above the largest system
# (3747 AO), so no CPU leg is skipped. 16 threads, --exclusive, GPU-node
# CPU: the same comparison point as every other benchmark in this tree.
#
# Resubmitting is safe: each task has its own results file and --resume
# skips (system, xc, basis, device, method) tuples already recorded in it.
# Re-submit a killed task id alone with the same -t.
#
# Afterwards (merge is a concatenation; every line is self-describing):
#   cat results_lanl_t*.jsonl > results_lanl.jsonl
#   python make_report.py --results results_lanl.jsonl --prefix report_lanl
#
# READING THE RESULTS: see the note at the top of run_bench_lanl.sbatch --
# on an open-shell f element the two devices can land in different SCF
# solutions from their own guesses; check converged / cycles / <S^2> before
# reading a large dE as a kernel problem.

set -euo pipefail

T="${SLURM_ARRAY_TASK_ID:?run as an array task: sbatch --array=A-B ...}"

# Resolve the repo from this script's real location (Slurm spools a copy, so
# $0 is useless; scontrol still knows the original path).
CMD="$(scontrol show job "$SLURM_JOB_ID" | sed -n 's/^ *Command=//p' | head -1 | awk '{print $1}')"
IB="$(dirname "$(readlink -f "$CMD")")"
REPO="$(cd "$IB/../.." && pwd)"
if [[ ! -f "$REPO/env.sh" ]]; then
    echo "error: no env.sh at '$REPO' (resolved from $CMD)" >&2
    exit 1
fi
source "$REPO/env.sh"
cd "$REPO"
export OMP_NUM_THREADS=16
echo "REPO=$REPO  job=${SLURM_ARRAY_JOB_ID}_${T}  wall=$(squeue -h -j "$SLURM_JOB_ID" -o %l | head -1)"
nvidia-smi -L
python -c "import cupy; print('cupy', cupy.__version__, 'cc', cupy.cuda.Device(0).compute_capability)"

TSV="$IB/tasks_lanl.tsv"
ROW="$(awk -F'\t' -v t="$T" '!/^#/ && $1==t {print; exit}' "$TSV")"
if [[ -z "$ROW" ]]; then
    echo "error: no task $T in $TSV" >&2
    exit 1
fi
# $UID is read-only in bash, hence UID_
IFS=$'\t' read -r TASK UID_ NAO NATM SPIN AIDS XCS_CSV WALL <<<"$ROW"
IFS=',' read -r -a XCS <<<"$XCS_CSV"

printf -v TT '%02d' "$T"
OUT="$IB/results_lanl_t${TT}_${UID_}.jsonl"
echo "task $T -> $UID_ (nao=$NAO natm=$NATM 2S=$SPIN aids=$AIDS) functionals=${XCS[*]} table_wall=$WALL"
echo "out=$OUT"

srun -n 1 --gpus-per-task=1 python "$IB/run_bench.py" \
    --systems lanl \
    --only "$UID_" \
    --basis def2-tzvp \
    --functionals "${XCS[@]}" \
    --devices gpu cpu \
    --cpu-threads 16 \
    --grid 75 302 \
    --conv-tol 1e-8 \
    --max-nao-cpu 4000 \
    --out "$OUT" \
    --resume

echo "task $T ($UID_ ${XCS[*]}) done -> $OUT"
