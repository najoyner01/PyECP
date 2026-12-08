#!/bin/bash -l
#SBATCH -A nstaff
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -G 4
#SBATCH --exclusive
#SBATCH -t 24:00:00
#SBATCH -J opt_scaling
#SBATCH -o /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/opt_scaling_g%a_%A.out
#SBATCH -e /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/logs/opt_scaling_g%a_%A.err
#SBATCH --array=1,2,4

# Single-node multi-GPU strong scaling of a full geometry optimisation.
#
#   sbatch benchmarks/transition_metal_benchmark/run_opt_scaling.sbatch
#
# SHARD GROUP `opt_scaling`. The array index IS the GPU count: tasks 1, 2
# and 4 each get a whole exclusive 4xA100 node and expose only the first
# $SLURM_ARRAY_TASK_ID devices to gpu4pyscf via CUDA_VISIBLE_DEVICES, so the
# three records differ only in `num_devices`. Whole node for all three so
# that host memory, PCIe and CPU threads are identical across the sweep.
#
# WHAT IS MEASURED (run_opt_scaling.py):
#   1. probes: one single-point SCF + analytic gradient at the upstream
#      geometry for PBE (pure) and PBE0 (hybrid), mf.verbose=5 so the
#      gpu4pyscf per-term timers (vj/vk, vxc, diag) land in the .out;
#   2. a full geomeTRIC optimisation of rev_xx11160 (W, 138 atoms, 2767 AO,
#      def2-TZVP, PBE0, direct SCF, (75,302) grid, conv_tol 1e-9) with
#      scf_wall / cycles / grad_wall recorded for every step.
#
# SIZING. From the single-GPU sweep PBE0 is 74 s/cycle cold (17 cycles,
# ~21 min) on this system; warm-started steps should be ~8-10 cycles.
# Gradient cost unmeasured here, assume 2-4 SCF cycles. So ~15 min/step on
# 1 GPU, ~60 steps fits in 24 h only if later steps are cheap; the 1-GPU
# leg may hit the wall limit before geomeTRIC converges. Every step is
# appended to the jsonl as it finishes, so a timeout still leaves a
# complete scaling dataset -- compare the three legs step-by-step, not by
# total wall.

set -euo pipefail

G="${SLURM_ARRAY_TASK_ID:-1}"
export BENCH_GROUP=opt_scaling

source /global/homes/n/najoyner/lbl_pyscf_v2/benchmarks/transition_metal_benchmark/_bench_common.sh

# Expose only the first G devices. gpu4pyscf.__config__.num_devices reads
# cudaGetDeviceCount, which honours this.
export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((G-1)))"
export OMP_NUM_THREADS=32
echo "G=$G CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi topo -m 2>/dev/null | head -8 || true

OUT="$BENCH/results_opt_scaling_rev_xx11160_g${G}.jsonl"
rm -f "$OUT"   # a rerun replaces the leg; the jsonl is append-only inside a run

python "$BENCH/run_opt_scaling.py" \
    --only rev_xx11160 \
    --basis def2-tzvp \
    --xc pbe0 \
    --probe-functionals pbe pbe0 \
    --grid 75 302 \
    --conv-tol 1e-9 \
    --max-steps 60 \
    --out "$OUT"

echo "leg G=$G done -> $OUT"
