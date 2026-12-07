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
#SBATCH -J ms_cpubig
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cpubig_t%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/ms_cpubig_t%a_%A.err

# Microsoft TM set -- CPU leg for the 64 systems ABOVE the 1000 AO cap.
#
#   python benchmarks/transition_metal_benchmark/make_cpubig_tasks.py   # once
#   sbatch -t <wall> --array=<A>-<B> benchmarks/transition_metal_benchmark/run_bench_cpubig.sbatch
#
# make_cpubig_tasks.py prints the exact sbatch lines: one array per wall
# bucket (12 h / 24 h / 48 h) so the small tasks backfill instead of queueing
# as 48 h requests. The -t in the header is the ceiling for the biggest
# bucket; always pass --array explicitly.
#
# SHARD GROUP `cpubig`. One task per system (a few systems are split by
# functional so no task can outrun 48 h). Task T reads row T of
# tasks_cpubig.tsv: which system, which functionals. Only the functionals
# whose GPU plain run converged are listed -- the others cannot pair and are
# recorded in that file's header as DEFERRED.
#
# WHAT IS MEASURED. Identical to shard group `cpu` (run_bench_ms_cpu.sbatch):
# plain first-order RKS, library-default SCF, 16 threads, --exclusive, on the
# GPU-node EPYC 7763 every existing pair was measured on. These extend the
# CPU reference from 992 AO to 2767 AO; nothing else about the comparison
# changes. --max-nao-cpu 0 lifts the CPU cap for this task only.
#
# Resubmitting is safe: --resume skips points already in the task's own
# results file, so a task killed at the wall loses only the point in flight.
# Re-submit that task id alone with the same -t (or 48:00:00).
#
# Afterwards:
#   python make_manifest.py --check         # cpubig now counted in the owed set
#   python make_speedup_figure.py           # picks up results_microsoft_cpubig_*
#
# Do not regenerate tasks_cpubig.tsv while any cpubig task is queued or
# running: the array index is the row number.

set -euo pipefail

T="${SLURM_ARRAY_TASK_ID:?run as an array task: sbatch --array=A-B ...}"
export BENCH_GROUP=cpubig

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh
export OMP_NUM_THREADS=16

TSV="$BENCH/tasks_cpubig.tsv"
ROW="$(awk -F'\t' -v t="$T" '!/^#/ && $1==t {print; exit}' "$TSV")"
if [[ -z "$ROW" ]]; then
    echo "error: no task $T in $TSV" >&2
    exit 1
fi
# $UID is read-only in bash, hence UID_
IFS=$'\t' read -r TASK UID_ NAO NATM XCS_CSV CYC_CSV EST_H WALL <<<"$ROW"
IFS=',' read -r -a XCS <<<"$XCS_CSV"

printf -v TT '%02d' "$T"
TAG="t${TT}_${UID_}"
OUT="$BENCH/results_microsoft_cpubig_${TAG}.jsonl"
MAN="$BENCH/manifests/cpubig_${TAG}.json"
echo "task $T -> $UID_ (nao=$NAO natm=$NATM) functionals=${XCS[*]} est=${EST_H}h table_wall=$WALL"
echo "out=$OUT"

ARGS=(--only "$UID_"
      --basis def2-tzvp
      --functionals "${XCS[@]}"
      --devices cpu
      --cpu-threads 16
      --grid 75 302
      --conv-tol 1e-9
      --max-nao-cpu 0
      --out "$OUT"
      --resume)

echo "=== manifest ==="
python "$BENCH/run_bench.py" "${ARGS[@]}" --manifest "$MAN"

echo "=== run task $T ($TAG) ==="
srun -n 1 --gpus-per-task=1 python "$BENCH/run_bench.py" "${ARGS[@]}"

echo "=== refresh group manifest ==="
python "$BENCH/make_manifest.py" --group cpubig
echo "task $T ($TAG) done -> $OUT"
