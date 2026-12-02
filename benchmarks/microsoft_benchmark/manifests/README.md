# manifests/

Written automatically; do not edit by hand.

- `<group>_s<I>of<K>.json` / `cr_<uid>_<xc>_<pass>.json` — one per shard,
  written by `run_bench.py --manifest` from inside the sbatch task BEFORE its
  first SCF. Exact point list, settings, shard, provenance, estimate.
- `<group>.md` — per-group assembly by `make_manifest.py`; re-run it any time
  to fill in measured results next to the plan.

`python make_manifest.py --check` proves the gpu + cpu + cr shards together
cover every owed (system, functional, device) exactly once.
