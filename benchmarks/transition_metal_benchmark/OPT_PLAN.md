# Full geometry optimisation of the transition-metal set — execution plan

Drafted 2026-12-07 against branch `PyM.12.7.26`. Companion to `PLAN.md`
(single-point sweep) and `run_opt_scaling.py` (job 62836460, the 1/2/4-GPU
probe whose gradient timings this plan still needs).

## 1. Level of theory

| Item | Choice | Why |
|---|---|---|
| Functionals | **PBE0** and **M06-2X** | These are what the f-element benchmark that actually ran used: the ZORA-vs-ADF campaign in `~/work/zora_adf_benchmark` (job 62528959, 2026-12-03) ran 25 PBE0 cases and 4 M06-2X cases, mirroring the ADF reference set. (The repo driver `f_element_benchmark/run_bench.py` carries three stale lists, PBE+B3LYP, PBE+PBE0, PBE+B3LYP+PBE0; its LANL array never ran.) Both are hybrids, so the cost model is the B3LYP column of the sweep. |
| Basis | def2-TZVP, def2 ECPs (85 systems carry an ECP, 27 are all-electron) | Same as both existing TM sweeps; the single-point timings transfer directly. The f-element work was all-electron SARC-ZORA / jorge-TZP-ZORA with scalar ZORA; that is not transferable to a def2 TM set and is not proposed here. |
| SCF | RKS, direct (no DF), (75,302) grid, conv_tol 1e-9, max_cycle 100 | Identical to the single-point sweep so SCF cost per cycle is known. All 112 complexes are closed-shell singlets in the upstream table. (f-element: UKS, DF with auto aux, conv_tol 1e-7, same grid.) |
| Dispersion | **D3(zero) on PBE0, none on M06-2X** | Matches the f-element runs, which followed ADF: 22 of 25 PBE0 cases carried Grimme D3 zero-damping, M06-2X none. Costs nothing in time. |
| Optimiser | geomeTRIC 1.1, internal coordinates (TRIC), default convergence (ΔE 1e-6, rms g 3e-4, max g 4.5e-4, rms d 1.2e-3, max d 1.8e-3) | Already wired in `run_opt_scaling.py`; smoke-tested with ECP gradients. |
| Start geometry | upstream xyz, verbatim | "Realistic" but not minima at this level: expect 15–40 steps each. |

Scope: 112 systems × 2 functionals = **224 optimisations**. 367–2767 AO,
median 1090.

## 2. Convergence protocol (every calculation must converge)

The single-point sweep already showed where plain DIIS fails and what fixes it:

| System | Plain DIIS at PBE0 / M06-2X | What converged |
|---|---|---|
| rev_xx11118 (Cr) | pbe0 fails (100 cycles); m06-2x converges in 91 | Newton (pbe0 lands 1 mHa lower; m06-2x Newton 9 mHa lower than the 91-cycle DIIS state) |
| rev_xx11194 (Cr) | pbe0 converges in 55, m06-2x in 70 | plain works; Newton finds a solution 18 mHa lower at pbe0 |
| porphy (Fe) | both fail | not yet retried with Newton at hybrids (Newton fixed it at pbe) |
| pp5 (Mn) | pbe0 fails; m06-2x 70 cycles | not yet retried |
| FeBF4 | m06-2x fails | not yet retried (Newton fixed it at pbe) |
| rev_xx11135 (Cr) | 42 / 38 cycles, converges | watch list only |

Hybrids are far better behaved than the pure functionals in this set
(the pure-functional failures on rev_xx11146/11166/11193/11136 do not
recur at pbe0 or m06-2x). Five systems need care: rev_xx11118, rev_xx11194,
porphy, pp5, FeBF4.

Rules the driver enforces, per SCF:

1. **Step 1 (cold):** plain DIIS, 60 cycles. If not converged, Newton
   (`mf.newton()`) started from the 60-cycle DIIS density. The five
   systems above go straight to Newton-from-DIIS-density at step 1.
2. **Steps ≥ 2 (warm):** DIIS from the previous step's density (the scanner
   already does this), 60 cycles, Newton fallback as above.
3. Newton must start from a partially converged density, never from the
   atomic guess: on the AgCl smoke test Newton-from-guess landed 0.21 Ha
   *above* the DIIS solution. Only the Newton-from-DIIS route is allowed.
4. A step whose SCF did not converge by either route is recorded as
   `scf_converged=false` and the optimisation **stops** rather than feeding
   geomeTRIC a bad gradient. That system goes to the rescue pass (§5).
5. After the optimisation converges, for the eleven hard systems run an
   RKS internal stability check at the final geometry; if unstable, follow
   the instability and re-optimise. (Closed-shell is the benchmark
   definition, so no switch to UKS; the record just carries the flag.)

Optimiser-level: geomeTRIC `maxsteps` 60 per job, with **restart** from the
last trajectory frame in a continuation job (fresh Hessian). Three
continuations maximum before a system is declared a rescue case.

## 3. Cost model

From the single-point GPU sweep (1 A100, same settings). Per-cycle cost
summed over all 112 systems:

| Functional | Σ s/cycle (all systems) | Σ s/cycle (16 systems > 1800 AO) | largest single |
|---|---|---|---|
| PBE0 | 1829 | 732 | 74 s (rev_xx11160), 154 s (Sc2SC76) |
| M06-2X | 1841 | 754 | 74 s (rev_xx11160), 142 s (Sc2SC76) |

Per optimisation step: warm SCF ≈ 9 cycles (cold step ≈ 17) plus one
analytic gradient. Gradient cost is **not yet measured**; assumed 2.5
cycle-equivalents until the PBE0 probe in job 62836460 reports. Call it 12
cycle-equivalents per step.

| | PBE0 | M06-2X | total |
|---|---|---|---|
| set-wide cost per step | 6.1 GPU-h | 6.1 GPU-h | 12.2 GPU-h |
| 30 steps (median assumption) | 183 GPU-h | 184 GPU-h | 367 GPU-h |
| ×1.6 (hard systems, Newton, restarts, 40-step tail) | 290 | 295 | **≈ 590 GPU-h ≈ 150 node-h** |

Longest single tasks on 1 GPU at 30 steps: Sc2SC76 ≈ 16 h per functional,
rev_xx11160 ≈ 7 h, rev_xx11135 (42 cold cycles) ≈ 7 h. Only Sc2SC76 and
pp5 threaten a 24 h window on one GPU; those run on 4 GPUs.

## 3b. Stock baselines: PySCF (CPU) and upstream gpu4pyscf (GPU)

The claim to prove is "PyM optimises these complexes N× faster than the
stock codes". Three facts shape how to do that cheaply and defensibly:

- **The CPU reference is already stock.** This tree no longer vendors
  PySCF; every `device=cpu` record in the sweep ran pip PySCF 2.13.0. The
  existing 16-thread single points (46 systems ≤ 1000 AO plus the four
  cpubig systems) are reusable as-is.
- **The GPU reference is upstream gpu4pyscf 1.8.1**, the version string PyM
  carries (`gpu4pyscf/__init__.py`). Upstream already has GPU ECP integrals,
  gradients and Hessians (since v1.4), so PyM-vs-stock is a kernel-level
  comparison on the same algorithm, not GPU-vs-no-GPU. Install the pip wheel
  `gpu4pyscf-cuda13x==1.8.1` in a second venv (`venv_stock`), pinned to the
  same cupy/cutensor as `requirements.txt`; add 1.9.3 as a third environment
  so the report can say "and still faster than today's upstream".
- **With the same optimiser, SCF settings and start geometry, the three
  codes walk the same trajectory** up to numerical noise. So the
  optimisation speedup equals the per-step speedup, and per-step cost is
  one SCF plus one gradient. That is what must be measured on every system;
  full stock optimisations are only needed on a subset to prove the
  trajectories coincide.

| Tier | Codes | Systems | Functionals | Measures | Cost |
|---|---|---|---|---|---|
| B1 single point + gradient | PyM, stock 1.8.1, stock 1.9.3 | all 112 | PBE0, M06-2X | cold SCF wall, cycles, gradient wall, energy, gradient | ≈ 35 GPU-h per code, 1 GPU each, `gpu_shared` |
| B2 single point + gradient | stock PySCF, 128 threads (full CPU node) | all ≤ 1000 AO (46) + the 4 cpubig systems | PBE0, M06-2X | same | ≈ 80 node-h on CPU nodes; the 16-thread data stays as a second column |
| B3 full optimisation | stock 1.8.1 | 12-system subset: 4 small, 4 medium, 2 large, 2 hard (rev_xx11118, porphy) | PBE0 only | steps, per-step wall, final geometry and energy | ≈ 50 GPU-h |
| B4 full optimisation | stock PySCF, 128 threads | 4-system subset ≤ 600 AO | PBE0 only | same | ≈ 40 node-h |

Acceptance for the speedup claim: B3 and B4 final energies within 1e-6 Ha
and geometries within 1e-3 Å RMSD of the PyM result with the same step
count ±2; then the per-step ratios from B1/B2 extrapolate to the whole set.
Any system where the trajectories diverge is reported separately, not
averaged in.

One functional or two for the baselines. With PBE0 and M06-2X both global
hybrids, the per-cycle cost is the same to within 1 % across the set (1829
vs 1841 s summed), K dominates both, and PyM's changes against upstream
(ECP kernels and gradients, K build, DF int3c2e) touch them identically. A
PBE0-only baseline is therefore a defensible headline, and the full stock
optimisations (B3, B4) run at PBE0 only, which halves their cost. The
cheap per-step tier (B1, B2) still runs both: M06-2X exercises the meta-GGA
grid path, and the ratio between the two is what proves that the single
headline generalises. Had the pair been pure + hybrid, as earlier drafts
assumed, one functional would not have been acceptable: ECP and
one-electron work is a fixed cost per geometry and is a large fraction of
a pure-functional cycle.

Driver: `run_opt.py --mode sp` (SCF + gradient, no optimiser) under each
venv, selected by the sbatch (`source venv_stock/bin/activate`). The record
carries `gpu4pyscf_path` and `gpu4pyscf` version so a reader can tell the
codes apart from the jsonl alone. CPU runs use the same driver with
`--device cpu --cpu-threads 128`.

## 4. Job structure

One task = one (system, functional). Buckets by nao so each array has a
uniform wall limit. Reuse `_bench_common.sh`, manifests, append-only jsonl.

| Bucket | nao | systems | tasks | QoS / resources | wall | expected per task |
|---|---|---|---|---|---|---|
| S | ≤ 1200 | 62 | 124 | `gpu_shared`, 1 GPU, 32 cpus | 6 h | PBE < 20 min, B3LYP < 1.5 h |
| M | 1200–2000 | 39 | 78 | `gpu_shared`, 1 GPU, 32 cpus | 12 h | PBE < 1 h, B3LYP 2–5 h |
| L | > 2000 | 11 | 22 | `regular`, exclusive node, **4 GPUs** | 24 h + chained continuation | B3LYP 3–8 h on 4 GPUs |
| H (hard) | the 11 systems of §2, pulled out of S/M/L | 11 | 22 | as their size bucket, Newton-first | as bucket | +50 % |

`gpu_shared` is charged per GPU, so S+M cost ≈ 1/4 node-hour per GPU-hour;
L is charged per node and is where the 62836460 result decides 2 vs 4 GPUs.

Files to add (all in this directory, ~1 day of work):

- `run_opt.py` — `run_opt_scaling.py` generalised: task TSV row in, the
  convergence ladder of §2, trajectory restart, per-step records, final
  geometry + energy record, stability check flag.
- `make_opt_tasks.py` — writes `tasks_opt.tsv` (uid, nao, natm, xc, bucket,
  hard?, est_wall) from `systems_microsoft` + the cost model above; `--check`
  proves the four arrays partition the 224 tasks.
- `run_opt_S.sbatch`, `run_opt_M.sbatch`, `run_opt_L.sbatch` — arrays over
  the TSV rows; L submits its own continuation with `--dependency=afternotok`
  so a timeout resumes from the trajectory.
- `make_opt_report.py` — convergence table, steps, wall, RMSD vs upstream
  geometry, ΔE(opt − upstream), PBE-vs-B3LYP geometry RMSD, timing figures.

## 5. Timeline

| When | What | Gate |
|---|---|---|
| Day 0 (done) | 62836460 submitted: gradient cost + 1/2/4-GPU scaling on rev_xx11160 | — |
| Day 1 | write `run_opt.py`, `make_opt_tasks.py`, sbatch files; dry-run manifests | `make_opt_tasks.py --check` partitions 224 tasks |
| Day 1 | smoke on `gpu_debug` (30 min): one small PBE, one small B3LYP, rev_xx11118/PBE (Newton path), 5 steps each | per-step records + restart from trajectory work |
| Day 2 | read 62836460 probes: fix gradient cycle-equivalents, choose 2 vs 4 GPUs for L | cost table in §3 updated |
| Day 2 | submit S and M, PBE first (cheap, surfaces SCF trouble early), then B3LYP | 202 tasks queued on `gpu_shared` |
| Day 3 | submit L (+ hard systems) | 22 tasks |
| Day 3–6 | S/M complete; L complete or on first continuation | — |
| Day 1 | build `venv_stock` (gpu4pyscf-cuda13x 1.8.1) and `venv_stock193` (1.9.3) with the pinned cupy/cutensor; verify AgCl energy and gradient agree with PyM to 1e-8 | three environments import and agree |
| Day 2 | submit B1 for all three GPU codes (`gpu_shared`, 1 GPU, 336 tasks of minutes each) and B2 on CPU nodes (regular, 128 threads, 48 h for the four large) | per-step speedup table exists before the PyM optimisations finish |
| Day 3 | submit B3 (stock 1.8.1 optimisations, 24 tasks) and B4 (PySCF optimisations, 8 tasks, 48 h) alongside L | — |
| Day 6–9 | rescue pass: anything with `scf_converged=false`, > 120 total steps, or stability failure. Tools in order: Newton from previous-step density, tighter trust radius / Cartesian coordinates in geomeTRIC, start from the converged geometry of the *other* functional. Same rules apply to B3/B4 so the comparison is like-for-like | every (system, functional) has `converged=true` |
| Day 9–12 | report, figures, ARGUS entry; commit benchmark infrastructure | — |

Calendar: **about two weeks**, with the compute itself in days 2–6; the
second week is rescue and reporting. The baselines run concurrently with the
PyM optimisations and do not extend the calendar; B4 (CPU optimisations) is
the only piece that may still be running in week 2.

Allocation:

| Piece | GPU-h | CPU node-h | Perlmutter node-h |
|---|---|---|---|
| PyM optimisations (§3) | 360 | — | 90 |
| B1 three GPU codes | 75 | — | 19 |
| B3 stock GPU optimisations | 60 | — | 15 |
| B2 + B4 stock PySCF | — | 100 | 100 |
| **expected / budget** | | | **≈ 225 / 350** |

## 6. Risks

- **Gradient cost unknown** until 62836460 reports; if it is 5+ cycle-
  equivalents rather than 2.5 the B3LYP leg doubles (still inside two weeks,
  but L needs continuations).
- **Step count** is the biggest unknown: upstream geometries may be close to
  our minima (10 steps) or not (50+). PBE finishes first and calibrates the
  B3LYP sizing before most B3LYP tasks start.
- **Hard systems**: Newton converged every retried case so far, but a stuck
  DIIS state partway through an optimisation (not just at step 1) is
  plausible for the Fe and Cr complexes; the ladder in §2 handles it per
  step, and the stop-on-failure rule prevents silent garbage geometries.
- **Multiple SCF solutions**: rev_xx11118 / rev_xx11194 have DIIS and Newton
  minima 1–20 mHa apart. Optimising on the wrong surface is a real
  possibility; the stability check at the final geometry is the guard.
- **Queue**: `gpu_shared` turnaround is usually minutes; exclusive `regular`
  GPU nodes have run 1–3 days of wait recently (62836460 is still pending on
  priority). L should be submitted as early as possible.

## 7. Decisions to confirm

1. PBE + B3LYP, not PBE0 + M06-2X (matches the f-element benchmark; the
   single-point sweep has all six so cross-comparison stays possible).
2. No dispersion correction, to match the f-element benchmark. Adding
   D3(BJ) costs nothing in time and gives better geometries for these
   sizes; if added here it should be added to the f-element optimisations
   too.
3. Closed-shell RKS throughout, as in the upstream benchmark definition,
   with a stability flag rather than a UKS switch for the Fe/Cr complexes.
4. Baselines at both PBE and B3LYP (not PBE0 alone), on upstream gpu4pyscf
   1.8.1 and 1.9.3 plus pip PySCF 2.13.0 at 128 threads; full stock
   optimisations only on the 12/4-system subsets, per-step timings on all.
5. CPU thread count for the headline: full node (128) rather than the 16
   threads of the existing sweep. Both columns go in the report.
