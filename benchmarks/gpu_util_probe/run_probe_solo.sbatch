#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH -G 1
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -J gpu_util_solo
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/gpu_util_probe/logs/solo_%j.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/gpu_util_probe/logs/solo_%j.err

# GPU-utilisation probe, SOLO phase: one SCF at a time on an exclusive
# A100, three systems (193 / 539 / 732 AO) x six functionals, sampled at
# 10 Hz and cut per SCF cycle.
# Level of theory == microsoft_benchmark (def2-TZVP/ECP, RKS, (75,302), 1e-9).
#
# Sampling is DCGM + nvidia-smi (--monitor both): `utilization.gpu` is a duty
# cycle (was any kernel resident?) and reads ~98% here, which is not the same
# claim as "the GPU is well used" -- SMACT/SMOCC/FP64A (dcgm) are what answer
# that, while nvidia-smi still supplies memory/power. --ecp-breakout times
# the ECP kernels against the SCF wall, since a plain SCF builds them once
# in get_hcore and so hides their cost.
set -euo pipefail
source /global/homes/n/najoyner/lbl_pyscf_v2/env.sh
cd /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/gpu_util_probe
mkdir -p results logs
export OMP_NUM_THREADS=16
nvidia-smi -L
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # should be empty

OUT=results/solo_${SLURM_JOB_ID}.jsonl
# srun with one GPU per task: without it the process sees all 4 devices and
# gpu4pyscf spreads over them (__config__.num_devices), which would stop
# this being a single-GPU measurement.
srun -n 1 --gpus-per-task=1 python run_probe.py \
    --sizes small medium large \
    --functionals svwn pbe tpss b3lyp pbe0 m06-2x \
    --sample-ms 100 --tag solo --monitor both --ecp-breakout --out "$OUT"

echo
echo "=== GPUs that appear in the trace (must be exactly one) ==="
python -c "
import sys; sys.path.insert(0, '.')
import gpu_monitor
for suffix in ('.dcgm.csv', '.nvsmi.csv'):
    path = 'results/solo_${SLURM_JOB_ID}' + suffix
    import os
    if os.path.exists(path):
        print(suffix, gpu_monitor.gpu_indices(path))
"

python summarize_probe.py "$OUT" --ecp
