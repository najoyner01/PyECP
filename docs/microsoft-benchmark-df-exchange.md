# Density-fitted exchange for the Microsoft TM benchmark — findings + implementation plan

Status: measured and reasoned through; **nothing implemented**. No shard
group exists yet. The plumbing it would use (`mf.density_fit()`,
`--density-fit`/`--auxbasis` CLI flags) already exists in both gpu4pyscf and
`benchmarks/transition_metal_benchmark/run_bench.py` — this is a benchmarking
decision and a new shard group, not new gpu4pyscf code.

Written for whichever agent picks this up next. Read `benchmarks/
transition_metal_benchmark/PLAN.md` first for the shard-group / manifest machinery
this would plug into; this doc assumes that context.

## 1. Where this came from

Investigating why hybrid functionals (B3LYP, PBE0, M06-2X) show much smaller
GPU/CPU speedups than pure functionals (SVWN, PBE, TPSS) in the Microsoft
benchmark:

| Functional | Pairs | Median speedup | Min | Max |
|---|---|---|---|---|
| SVWN | 7 | 15.65x | 4.18x | 21.06x |
| PBE | 7 | 15.96x | 4.41x | 21.07x |
| TPSS | 7 | 18.74x | 5.45x | 31.89x |
| **B3LYP** | 8 | **4.56x** | 2.39x | 7.74x |
| **PBE0** | 7 | **5.33x** | 3.61x | 7.72x |
| **M06-2X** | 8 | **5.31x** | 2.70x | 9.42x |

(From `benchmarks/transition_metal_benchmark/results_microsoft.jsonl`, converged
GPU/CPU pairs only — see that directory's `PLAN.md` for how non-converged
pairs were excluded.)

The cause is **exact Hartree-Fock exchange**. In `gpu4pyscf/dft/rks.py:
get_veff` (line 62), when `ni.libxc.is_hybrid_xc(ks.xc)` is true, the code
calls `ks.get_k(...)` and mixes it in at the functional's hybrid coefficient
(e.g. 0.20 for B3LYP) — this is the *same* exact-exchange integral used by
plain HF, not a cheaper DFT-specific approximation. On GPU this resolves to
`gpu4pyscf/scf/jk.py:get_k` (line 167), which runs the `libgvhf_rys`/`libgint`
CUDA kernels directly on device memory — already fast in absolute terms, but
it scales much more steeply with system size than the pure-functional path.
The per-cycle cost model fitted in `benchmarks/transition_metal_benchmark/
run_bench.py` (`COST_MODEL`) has GPU pure at `nao^0.56` and GPU hybrid at
`nao^2.25` — the GPU's advantage over 16 CPU threads shrinks specifically
because of this term, not the XC grid integration.

## 2. The fix: density-fitted exchange (RI-K)

gpu4pyscf already implements this. `SCF.density_fit(auxbasis=None,
with_df=None, only_dfj=False)` at `gpu4pyscf/scf/hf.py:1046` wraps any SCF
object (RHF, RKS, ...) and routes `get_jk`/`get_k` through
`gpu4pyscf/df/df_jk.py`, which builds J and K from 3-center `(ia|P)`
integrals and an auxiliary basis instead of the exact 4-center `(pq|rs)`
tensor. This is the **standard RI/DF approximation**, published and
long-validated in the quantum chemistry literature — not something specific
to this port, and not a shortcut invented for this benchmark.

Two modes matter here, both already implemented:

- **Full DF** (`only_dfj=False`, the default): both J and K are
  density-fitted. This is what was measured below.
- **DF-J only** (`only_dfj=True`): only the Coulomb build is approximated;
  K stays exact (`gpu4pyscf/df/df_jk.py` line ~172: `if self.only_dfj: vk =
  hf.SCF.get_k(self, ...)`). This isolates how much of the DF speedup and
  DF error comes from J vs. K — not yet measured here (see §6).

`benchmarks/transition_metal_benchmark/run_bench.py` already exposes this on the
CLI: `--density-fit` (applies `mf.density_fit(auxbasis=args.auxbasis)` to
**both devices**, so the comparison stays fair) and `--auxbasis` (default
`def2-universal-jkfit`). It is wired into `build_mf`, the warmup pass, and
the metadata/record stamping (`density_fit`, `auxbasis` fields already exist
in every record). There is currently **no CLI flag for `only_dfj`** — that
would need adding if §6 is pursued.

## 3. Measurements

Done interactively against `rev_xx11161` (one of the benchmark's own
systems, 367 AO), B3LYP, same grid/conv_tol/max_cycle as the benchmark
(75,302 / 1e-9 / 100), with a JIT warmup pass first so kernel compilation
time doesn't pollute the first timed call.

**Caveat on the GPU numbers: measured on a login node with another user's
job holding 16.9 GB on the shared A100 (confirmed via `nvidia-smi
--query-compute-apps`).** Two independent attempts at "the same" GPU
measurement disagreed by ~6x in absolute wall time. The CPU numbers are
solid — reproduced twice, consistent with this system's already-recorded
exact-K CPU time (59.7s) in `results_microsoft.jsonl`. **Before acting on
this, re-run on an allocated exclusive compute node** (the same way the real
benchmark does — see `run_bench_ms_gpu.sbatch` / `run_bench_ms_cpu.sbatch` in
`benchmarks/transition_metal_benchmark/`) to get trustworthy absolute GPU numbers.
The qualitative conclusion (DF helps GPU more than CPU) reproduced across
both noisy attempts and is consistent with the mechanism in §1, so it's
reported with that confidence level — directional, not final.

| | GPU (noisy, see above) | CPU (solid) |
|---|---|---|
| exact-K (current benchmark) | 32.6 – 39.5 s | 64.7 s |
| RI-K, `def2-universal-jkfit` | 1.6 – 6.5 s | 17.9 s |
| DF internal speedup (same device) | ~6 – 20x | 3.6x |

GPU/CPU ratio, same method on both sides:

| | GPU/CPU ratio |
|---|---|
| both exact-K (today's benchmark) | ~1.6 – 2.0x |
| both RI-K (fair DF-vs-DF comparison) | ~2.8 – 20x (wide range — re-measure cleanly) |

Energy difference, RI-K vs exact-K, same molecule/functional:

```
dE = -1.56e-4 Ha  (-0.156 mHa)
```

This matches gpu4pyscf's own DF-RKS test suite (`gpu4pyscf/df/tests/
test_df_rks.py`), which validates DF-B3LYP against Q-Chem/PySCF references
to **1e-5 Ha** — i.e. this is the well-characterized RI approximation error,
reproduced here, not a bug or extra GPU-specific uncertainty.

## 4. The accuracy tradeoff — needs a decision before implementing

This is the one point that must not get silently decided by whoever
implements this. The benchmark's existing validation bar
(`CLAUDE.md` → "Validation requirements"): energies to **1e-8** Ha against
the CPU reference. The measured RI-K vs exact-K gap is **~1.5e-4 Ha — four
orders of magnitude looser.**

This is not a GPU correctness problem (RI-K vs exact-K differs by the same
amount on CPU — it's the method, not the device), but it does mean:

- A DF-K result is **not substitutable** for the existing exact-K rows in
  `results_microsoft.jsonl` — it answers a different, looser-accuracy
  question.
- It is **not directly comparable** to Microsoft's own reference numbers in
  `microsoft_tm.json` (`ms_wb97x`, `ms_m062x`), which used exact-K def2-TZVPP.
- It **is** directly comparable to itself across devices — a DF-K GPU run vs
  a DF-K CPU run is an apples-to-apples speedup question, just a different
  one than "how much faster is gpu4pyscf's exact exchange."

**Recommendation (not yet approved by the user): treat DF-K as an
additional, clearly-labeled track, not a replacement.** This mirrors the
pattern already established for the `cr` shard group's Newton/damped passes
(`PLAN.md` §3): those are stamped with a non-empty `scf_opts` and explicitly
marked "not comparable to the plain sweep" in the manifest. The same pattern
applies here — `density_fit: true` is already a field on every record
(§2), so the comparability flag already has a place to live; it just isn't
being surfaced into a labeled report section yet.

Before implementing, confirm this framing (or a different one) with the
user — the options are, roughly:

1. **Second track** (recommended): keep `gpu`/`cpu`/`cr` groups exactly as
   planned (exact-K, comparable to Microsoft and to pure-functional numbers
   already recorded); add new shard groups that run the same points with
   `--density-fit` and report their speedups in a separate, clearly-labeled
   table. Nothing already recorded changes meaning.
2. **Replace** hybrid-functional points with DF-K going forward. Faster
   overall, but silently changes what "B3LYP speedup" means mid-benchmark
   unless very clearly re-labeled everywhere, and breaks comparability with
   the 8 already-recorded exact-K hybrid points.
3. **Do nothing** — keep exact-K only. Leaves the hybrid speedup numbers as
   they are; no new accuracy question to manage.

## 5. If approved: implementation sketch (Option 1)

Assumes the "second track" framing above. Follows the exact pattern of the
existing `gpu`/`cpu`/`cr` shard groups in `benchmarks/transition_metal_benchmark/`
(see `PLAN.md` §3, §4, §5 for the shard/manifest conventions this reuses).

1. **Scope**: only the 3 hybrid functionals need a DF-K track — SVWN/PBE/
   TPSS have no exact-exchange term, so `--density-fit` would only touch
   their (already DF-capable, rarely bottlenecked) J-build. Don't widen
   scope to all 6 functionals without a reason.

2. **New shard groups** `gpu-df` and `cpu-df` (or fold into the existing
   `gpu`/`cpu` groups with an extra axis — second option needs the manifest
   schema in `run_bench.py`'s `--manifest` writer extended with a `density_fit`
   column, and `make_manifest.py`'s `render_group` to show it in the settings
   table and flag non-comparability the way it already does for `scf_opts`).
   Simpler to start as fully separate groups:
   ```
   run_bench.py --exclude rev_xx11118 rev_xx11194 \
       --functionals b3lyp pbe0 m06-2x \
       --devices gpu \
       --density-fit --auxbasis def2-universal-jkfit \
       --shard I/K --out results_microsoft_gpu_df_sIofK.jsonl \
       --manifest manifests/gpu-df_sIofK.json --resume
   ```
   Mirror for `cpu-df`. Re-run the per-cycle cost-model fit (§3 of `PLAN.md`)
   separately for DF — the exponents will differ substantially from the
   exact-K model (`COST_MODEL` in `run_bench.py`), so shard sizing needs
   fresh numbers, not reuse of the exact-K estimates.

3. **`make_manifest.py` already has the mechanism** to flag
   non-default/non-comparable settings (`scf_opts` → "NON-DEFAULT SCF
   settings... must NOT be quoted as speedups" in `render_group`). Check
   whether `density_fit`/`auxbasis` should be folded into that same
   comparability check, or kept as a visually separate "method" axis since
   DF-K is a legitimate standalone comparison (DF-GPU vs DF-CPU), unlike the
   `cr` group's damped/Newton passes which exist purely to get *an* answer,
   not to define a new measurement.

4. **`make_report.py`** will need a second speedup table (or a `method`
   column) so DF-K and exact-K rows don't get silently averaged together.
   Check its grouping logic before assuming it does the right thing with a
   `density_fit` field already present in the record schema.

5. **Validation before trusting any new number**:
   - Confirm the measured ΔE (~1.5e-4 Ha) reproduces on 2-3 more systems of
     different size/metal — one data point is not a characterization.
   - Re-measure the GPU timings on an **allocated exclusive node**, not the
     shared login node used for §3's numbers.
   - Consider also measuring `only_dfj=True` (DF-J, exact-K) as a third
     point between the two extremes — it isolates whether the speedup is
     coming from the J-build or the K-build, and may offer a smaller
     accuracy compromise if the K-build turns out not to be the dominant
     cost at every system size.

6. **Do not change** `run_bench_ms_gpu.sbatch`, `run_bench_ms_cpu.sbatch`,
   or `run_bench_cr.sbatch` to add `--density-fit` to the existing groups —
   that would be Option 2 from §4, silently change what's being measured,
   and invalidate the `PLAN.md` partition-check logic in `make_manifest.py`
   (`check_partition`'s `owed` set assumes one measurement per (system, xc,
   device); a DF/exact-K axis would need that set extended to
   (system, xc, device, method) first).

## 6. Open items for whoever implements this

- `only_dfj=True` (DF-J, exact-K) is unmeasured — likely a smaller
  speedup than full DF but a smaller accuracy cost too (only the Coulomb
  build is approximated). Worth a data point before committing to full DF
  as the second track's one setting.
- The accuracy decision in §4 needs explicit user sign-off before any shard
  group is built — this doc documents the finding and sketches
  the implementation, it does not authorize building it.
- No systematic survey of ΔE across the full AO range (367–2767) exists —
  the one measured point is 367 AO. DF error does not necessarily scale
  uniformly with system size; check before generalizing "~1.5e-4 Ha" to the
  whole set.
