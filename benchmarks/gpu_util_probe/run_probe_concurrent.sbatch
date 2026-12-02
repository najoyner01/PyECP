#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 64
#SBATCH -G 1
#SBATCH --exclusive
#SBATCH -t 00:30:00
#SBATCH -J gpu_util_conc
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/gpu_util_probe/logs/conc_%j.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/gpu_util_probe/logs/conc_%j.err

# GPU-utilisation probe, CONCURRENT phase: several independent SCF
# processes sharing ONE A100 at the same time (plain time-slicing, no MPS,
# no MIG). One external sampler; each process stamps its own windows.
# Compare per-process wall against the solo job.
#
#   trial A: small + medium + large together, PBE then B3LYP each
#   trial B: 3 x small together (same molecule), PBE then B3LYP
#   trial C: 2 x medium together, PBE then B3LYP
#
# Three things here are load-bearing; job 60006871 died for want of the
# first two and silently misreported because of the third:
#
#   1. NEVER `wait` with no arguments. The samplers below are background
#      children of this shell and never exit on their own, so a bare `wait`
#      blocks until the wall clock kills the job -- which is exactly what
#      happened after trial A. Wait on the PIDs of the SCF processes only.
#   2. Every python must go through `srun ... --gpus-per-task=1`. Run
#      directly on the batch shell it sees all 4 A100s on the node, and
#      gpu4pyscf's __config__.num_devices = getDeviceCount() makes it shard
#      across all of them -- so a "one GPU, shared" experiment quietly
#      becomes a 4-GPU one. CUDA_VISIBLE_DEVICES is set as a second guard.
#   3. The sampler trace carries a GPU index and the reader filters on it,
#      so even if (2) regresses the statistics cannot silently pool devices.
set -euo pipefail
source /global/homes/n/najoyner/lbl_pyscf_v2/env.sh
cd /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/gpu_util_probe
mkdir -p results logs
export OMP_NUM_THREADS=8
nvidia-smi -L
nvidia-smi --query-compute-apps=pid,used_memory --format=csv

J=$SLURM_JOB_ID
MON=results/conc_${J}.dcgm.csv
PMON=results/conc_${J}.pmon.txt

# Aggregate sampler: DCGM profiling fields (SMACT/SMOCC/DRAMA/FP64A), which
# say how much of the GPU was used, not merely whether it was busy.
python -c "
import sys, time; sys.path.insert(0, '.')
import gpu_monitor
mon, backend = gpu_monitor.make_monitor('dcgm', '$MON', 100, 0)
print('aggregate sampler backend:', backend, flush=True)
with mon:
    while True: time.sleep(3600)
" &
MONPID=$!

# Per-process attribution: pmon reports sm% per PID, which is the only way
# to see how the one GPU was split between the co-resident SCFs.
nvidia-smi pmon -i 0 -s um -d 1 > "$PMON" 2>/dev/null &
PMONPID=$!

trap 'kill $MONPID $PMONPID 2>/dev/null || true' EXIT
sleep 2

XC="pbe b3lyp"
run() {  # tag size
    srun -n 1 --gpus-per-task=1 --exact --overlap \
        python run_probe.py --sizes "$2" --functionals $XC --sample-ms 100 \
        --tag "$1" --external-monitor "$MON" --quick-warmup \
        --out "results/conc_${J}_$1.jsonl" > "logs/conc_${J}_$1.log" 2>&1
}

# Run a set of `run` calls concurrently and wait for THOSE ONLY.
trial() {
    local name=$1; shift
    echo "=== trial $name ==="; date
    local pids=()
    while (( $# )); do
        run "$1" "$2" & pids+=($!)
        shift 2
    done
    local rc=0
    for p in "${pids[@]}"; do
        wait "$p" || rc=$?
    done
    echo "=== trial $name done (rc=$rc) ==="; date
    return 0            # keep going even if one process failed
}

trial A  A-small small  A-medium medium  A-large large
trial B  B-small-1 small  B-small-2 small  B-small-3 small
trial C  C-medium-1 medium  C-medium-2 medium

kill $MONPID $PMONPID 2>/dev/null || true
sleep 1

cat results/conc_${J}_*.jsonl > results/conc_${J}.jsonl
cat logs/conc_${J}_*.log

echo
echo "=== GPUs that appear in the trace (must be exactly one) ==="
python -c "
import sys; sys.path.insert(0, '.')
import gpu_monitor
print(gpu_monitor.gpu_indices('$MON'))
"
echo "=== multi-GPU warnings in the logs (must be none) ==="
grep -c "PerformanceWarning" logs/conc_${J}_*.log || echo "none"

python summarize_probe.py results/conc_${J}.jsonl
