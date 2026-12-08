#!/bin/bash
#SBATCH -A nstaff_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -G 1
#SBATCH -t 02:00:00
#SBATCH -J zora_adf_fam12
#SBATCH -o logs/zora_adf_fam12_%j.out
#SBATCH -e logs/zora_adf_fam12_%j.err

# All-electron Scalar ZORA (.sfzora()) f-element benchmark vs. ADF (29 Cm, Gd, Eu cases).
#
#   cd <repo>/benchmarks/f_element_benchmark
#   mkdir -p logs && sbatch run_zora_bench.sbatch

set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    START="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
else
    START="$PWD"
fi
REPO="$START"
while [[ ! -f "$REPO/env.sh" && "$REPO" != "/" ]]; do
    REPO="$(dirname "$REPO")"
done
if [[ ! -f "$REPO/env.sh" ]]; then
    echo "error: cannot locate env.sh from '$START'" >&2
    exit 1
fi
source "$REPO/env.sh"
BENCH="$REPO/benchmarks/f_element_benchmark"
cd "$BENCH"
mkdir -p "$BENCH/logs"

nvidia-smi -L

srun -n 1 --gpus-per-task=1 python -I "$BENCH/run_zora_adf_bench.py" \
    --manifest "$BENCH/manifest_fam12.json" \
    --out "$BENCH/results_fam12_v2.jsonl" \
    --log-dir "$BENCH/logs" \
    --atoms-for-cases \
    --resume

python -I "$BENCH/analyze_results.py" \
    --results "$BENCH/results_fam12_v2.jsonl" \
    --manifest "$BENCH/manifest_fam12.json" \
    --outdir "$BENCH"
