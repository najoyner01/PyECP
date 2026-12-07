# Sourced by every run_bench_*.sbatch in this directory. Not executable on
# its own. Resolves the repo, loads env.sh, and exports the provenance
# variables that run_bench.py stamps into the meta header and the manifest.
#
# Usage from an sbatch (after the #SBATCH block):
#
#   source "$(dirname "$(scontrol show job "$SLURM_JOB_ID" | \
#       sed -n 's/^ *Command=//p' | head -1)")/_bench_common.sh"
#
# That looks baroque because SLURM copies the batch script into a spool dir,
# so $0 and BASH_SOURCE point there, not here. scontrol still knows the
# original path. Outside SLURM (dry runs, debugging) the fallback is the
# directory of the caller.

# ---- locate the repo ------------------------------------------------------
_bench_here() {
    if [[ -n "${SLURM_JOB_ID:-}" ]]; then
        local cmd
        cmd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
               | sed -n 's/^ *Command=//p' | head -1 | awk '{print $1}')"
        if [[ -n "$cmd" && -f "$cmd" ]]; then
            dirname "$(readlink -f "$cmd")"
            return
        fi
    fi
    dirname "$(readlink -f "${BASH_SOURCE[1]:-$0}")"
}

BENCH="$(_bench_here)"
REPO="$BENCH"
while [[ ! -f "$REPO/env.sh" && "$REPO" != "/" ]]; do
    REPO="$(dirname "$REPO")"
done
if [[ ! -f "$REPO/env.sh" ]]; then
    REPO=/global/homes/n/najoyner/lbl_pyscf_v2
    BENCH="$REPO/benchmarks/transition_metal_benchmark"
fi
if [[ ! -f "$REPO/env.sh" ]]; then
    echo "error: cannot locate env.sh from '$BENCH' or the fallback" >&2
    exit 1
fi

source "$REPO/env.sh"
cd "$REPO"
mkdir -p "$BENCH/logs" "$BENCH/manifests"

# ---- provenance exported to run_bench.py ---------------------------------
# These land in the meta header of every results file and in every manifest,
# so a reader can tell from the record alone how long the job was allowed to
# run and whether it had the node to itself.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export BENCH_WALL_LIMIT="$(squeue -h -j "$SLURM_JOB_ID" -o '%l' 2>/dev/null | head -1)"
    # OverSubscribe=NO on the job <=> --exclusive was requested
    _os="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null \
           | sed -n 's/.*OverSubscribe=\([A-Za-z]*\).*/\1/p' | head -1)"
    case "$_os" in
        NO) export BENCH_EXCLUSIVE=yes ;;
        '') export BENCH_EXCLUSIVE=unknown ;;
        *)  export BENCH_EXCLUSIVE=no ;;
    esac
else
    export BENCH_WALL_LIMIT=interactive
    export BENCH_EXCLUSIVE=unknown
fi

echo "REPO=$REPO"
echo "BENCH=$BENCH"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}"
echo "wall_limit=$BENCH_WALL_LIMIT exclusive=$BENCH_EXCLUSIVE"
nvidia-smi -L 2>/dev/null || echo "nvidia-smi unavailable"
python -c "import cupy; print('cupy', cupy.__version__, 'cc', cupy.cuda.Device(0).compute_capability)" 2>/dev/null || true
