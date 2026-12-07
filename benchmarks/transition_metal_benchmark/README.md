# Microsoft transition-metal benchmark

GPU4PySCF vs PySCF single points on the 112 transition-metal complexes of the
Microsoft Accelerated-DFT test set (microsoft/accelerated-dft, arXiv:2406.11185).
This replaces the 19-complex idealized ladder in `../inorganic_benchmark/systems_tm.py`
as the transition-metal benchmark; the 217 organic members of the upstream set are
not included.

## Layout

| file | role |
|---|---|
| `geometries/<id>.xyz` | 112 XYZ files, verbatim from upstream `geometries.tar.gz` |
| `microsoft_tm.json` | manifest: id, formula, metal, d block, charge/spin, coordination number, first shell, and Microsoft's own def2-TZVPP wB97X / M06-2X energy, iterations and wall time |
| `systems_microsoft.py` | system table module (`SYSTEMS`, `build_mol`, `iter_systems`); `python systems_microsoft.py` dumps AO counts without any SCF |
| `run_bench.py` | driver: records one JSONL line per (system, functional, device) to `results_microsoft.jsonl` |
| `make_report.py` | tables, CSV and figures from the JSONL; also sets gpu4pyscf GPU time next to Microsoft's time |
| `run_bench_microsoft.sbatch` | Perlmutter job, 1 A100 + 16 CPU threads, exclusive node; excludes the two hard Cr systems |
| `run_bench_ms_gpu.sbatch` | shard group **gpu**: all 110 systems, GPU, 4-task array |
| `run_bench_ms_cpu.sbatch` | shard group **cpu**: the 46 systems ≤1000 AO, CPU, 6-task array |
| `run_bench_cr.sbatch` | shard group **cr**: the two non-converging Cr complexes, 12-task array (one functional each), three escalating passes |
| `_bench_common.sh` | preamble sourced by every runner: repo/env resolution, provenance exports |
| `make_manifest.py` | assembles `manifests/<group>.md` from the per-shard JSON; `--check` proves the groups partition the set |
| `summarize_hard.py` | convergence/agreement summary for a `cr` results file |
| `manifests/` | per-shard JSON written before each shard's first SCF, and the per-group markdown |
| `PLAN.md` | execution plan: shard groups, sizing, cost model, open questions |
| `logs/`, `figures/` | job output and figures |

## Computational approach

Identical to the previous ladder except for the molecule table and the CPU cap:

* def2-TZVP on every atom, def2-ECP where the set defines one (Y, Mo, Ru, Rh, Pd, La, W, Pt, I).
  The 3d metals (Sc, Cr, Mn, Fe) are all-electron.
* SVWN, PBE, TPSS, B3LYP, PBE0, M06-2X. Direct SCF, grid (75, 302), conv_tol 1e-9, max 100 cycles.
* All neutral, closed-shell RKS, as in the upstream set.
* GPU runs all 112 systems; the CPU leg runs on the 48 systems at or below 1000 AO
  (`--max-nao-cpu`). Systems are swept smallest first.

## Set at a glance

| metal | n | treatment | | metal | n | treatment |
|---|---:|---|---|---|---:|---|
| Sc | 2 | all-electron | | Ru | 1 | ECP 28 |
| Cr | 23 | all-electron | | Rh | 1 | ECP 28 |
| Mn | 1 | all-electron | | Pd | 2 | ECP 28 |
| Fe | 2 | all-electron | | La | 2 | ECP 46 |
| Y | 7 | ECP 28 | | W | 26 | ECP 60 |
| Mo | 43 | ECP 28 | | Pt | 2 | ECP 60 |

18 to 143 atoms, 367 to 2767 AO at def2-TZVP, 139 572 AO in total.

## Running

```bash
# submit from anywhere -- the job resolves the repo itself and writes its
# logs, results and report under benchmarks/transition_metal_benchmark/
sbatch ~/PyM/benchmarks/transition_metal_benchmark/run_bench_microsoft.sbatch

# interactive subsets
python benchmarks/transition_metal_benchmark/run_bench.py --dry-run
python benchmarks/transition_metal_benchmark/run_bench.py --only Cr --functionals pbe --devices gpu
python benchmarks/transition_metal_benchmark/make_report.py
```

Resubmitting with `--resume` (the sbatch default) skips finished records; a CPU
record skipped by the AO cap does not count as finished, so raising the cap and
resubmitting pairs more systems. The resume key includes the run's `scf_opts`,
so a damped or second-order rerun of a point is never satisfied by the plain
record for that point, or the other way round.

## Running the full set: three shard groups

Every job in this benchmark belongs to one of three shard groups, and every
shard writes a **manifest** — the exact list of (system, functional, device)
it will attempt, with all settings — *before* it runs its first SCF. See
`PLAN.md` for the reasoning and `manifests/` for the artefacts.

```bash
cd ~/PyM/benchmarks/transition_metal_benchmark
sbatch run_bench_ms_gpu.sbatch     # gpu:  4 tasks, ~12 h each
sbatch run_bench_ms_cpu.sbatch     # cpu:  6 tasks, ~12-14 h each
sbatch run_bench_cr.sbatch         # cr:  12 tasks, one (system, xc) each

# while / after they run
python make_manifest.py --check    # manifests/{gpu,cpu,cr}.md + partition proof

# when all gpu and cpu tasks are done
cat results_microsoft_gpu_s*.jsonl results_microsoft_cpu_s*.jsonl > results_microsoft.jsonl
python make_report.py --results results_microsoft.jsonl
```

All 22 tasks are independent and can be in the queue at once. Each has its
own results file, its own log, and its own manifest; nothing is shared, so a
killed task is resubmitted alone and `--resume` picks up where it stopped.

| group | what | SCF settings | timing comparable? |
|---|---|---|---|
| gpu | 110 systems × 6 xc on GPU | library defaults | **yes** — these are the headline numbers |
| cpu | 46 systems ≤1000 AO × 6 xc on CPU | library defaults | **yes** — the reference |
| cr | 2 systems × 6 xc, both devices | pass A plain; **B Newton; C damped** | pass A only |

Only the `cr` group uses convergence aids, and only in passes B and C. Those
records carry a non-empty `scf_opts`, the resume key distinguishes them, and
the `cr.md` manifest says in its second section that they are not speedups.

`run_bench_microsoft.sbatch` (both devices in one job) remains for small
`--only` subsets; it is not used for the full sweep.

## Comparison to the previous ladder

See `~/microsoft_tm_benchmark_set/accelerated-dft/benchmarks/comparison/tm_set_comparison.md`
for the full structural comparison. In short: the ladder covered 19 elements at 46 to 492 AO
with idealized hydride/oxo/halide ligands; this set covers 12 elements at 367 to 2767 AO
with realistic carbonyl, phosphine, N-donor and pi-bound ligands.
