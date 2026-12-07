# Microsoft TM benchmark — execution plan

Status as of 2026-10-12. Supersedes both the single-job approach of
job 59601963 and the first revision of this plan (GPU serial, CPU 4-way,
Cr as two sequential jobs). Priorities, in order: **accuracy, transparency,
efficiency.**

## 1. Where the benchmark stands

The Microsoft Accelerated-DFT transition-metal set: **112 complexes,
367–2767 AO at def2-TZVP**, six functionals (SVWN, PBE, TPSS, B3LYP, PBE0,
M06-2X), direct SCF, grid (75,302), `conv_tol` 1e-9, GPU vs 16 CPU threads.

One real sweep has run: **job 59601963**, A100-SXM4-40GB, cupy 14.2.0 with
cuTENSOR, pyscf 2.13.0 / gpu4pyscf 1.8.1, commit `9f8e54755`.

| | |
|---|---|
| Systems completed | 9 of 112 (367–692 AO, the small end) |
| Records | 104 (52 GPU + 52 CPU), all clean |
| Wall clock | 11.92 h — **1.52 h GPU, 10.40 h CPU** |
| Outcome | killed by the 12 h limit |
| Speedup (52 pairs) | **median 8.6×**, min 2.4×, max 31.9× |
| Non-converged rows | 12, all on two Cr complexes |

The job did not fail; it spent 87% of its clock on the CPU leg and roughly
half of that on two systems whose SCF never converged.

## 2. What the benchmark owes

| | systems | points |
|---|---|---|
| GPU, every system | 112 | 672 |
| CPU, systems ≤1000 AO | 48 | 288 |
| **total** | | **960** |

The CPU cap at 1000 AO is deliberate and not worth revisiting: the CPU leg on
the 64 systems above it would be ~930 node-hours for pairs nobody needs.

## 3. The plan: three shard groups, 22 independent tasks

Every task writes a **manifest** before its first SCF (§5), appends to its
**own** results file, and can be resubmitted alone. Nothing is shared between
tasks. All 22 may sit in the queue together.

### Group `gpu` — `run_bench_ms_gpu.sbatch`, array 1–4

110 systems (the two Cr excluded), GPU, library-default SCF. **These are the
headline timings.** `--exclusive`, 24 h.

| shard | systems | AO range | runs | est. |
|---|---|---|---|---|
| s1of4 | 28 | 367–2483 | 156 | 11.7 h |
| s2of4 | 28 | 539–2767 | 156 | 12.5 h |
| s3of4 | 27 | 608–2427 | 150 | 11.0 h |
| s4of4 | 27 | 639–2480 | 156 | 11.4 h |

618 runs, ~47 GPU-hours; ~2× margin per shard. 86% of the work is in the
64 systems above 1000 AO. Nothing above 692 AO has been run before, so the
first >2000 AO hybrid in each shard is the one to watch for memory.

### Group `cpu` — `run_bench_ms_cpu.sbatch`, array 1–6

46 systems ≤1000 AO, CPU at 16 threads, library-default SCF. **These are the
reference timings.** `--exclusive` (mandatory — a co-tenant would corrupt
them), 24 h.

| shard | systems | AO range | runs | est. |
|---|---|---|---|---|
| s1of6 | 8 | 367–981 | 36 | 12.3 h |
| s2of6 | 8 | 539–981 | 42 | 13.8 h |
| s3of6 | 8 | 608–983 | 42 | 14.1 h |
| s4of6 | 8 | 639–992 | 42 | 14.3 h |
| s5of6 | 7 | 645–977 | 36 | 11.7 h |
| s6of6 | 7 | 645–979 | 36 | 12.0 h |

234 runs, ~78 h. K=4 would fit (20.6 h longest) but the estimate assumes 20
cycles and converged systems in the data went to 42; K=6 gives 1.7× margin
at the same node-hours.

### Group `cr` — `run_bench_cr.sbatch`, array 1–12

The two non-converging Cr complexes, one (system, functional) per task, both
devices, 12 h each. Three passes in escalating order, all into the task's own
file:

| pass | settings | purpose | timing comparable? |
|---|---|---|---|
| A | plain, `max_cycle` 100 | the library-default record; fills the 2 points job 59601963 never reached | **yes** |
| B | `--second-order` | Newton/CIAH — most likely to converge, decisive for B3LYP | **no** |
| C | `--damp 0.3 --level-shift 0.3 --diis-start-cycle 8`, `max_cycle` 300 | independent first-order route | **no** |

B precedes C so the pass most likely to produce an answer is never starved
by the clock. A plain-300-cycle pass was dropped: ~1.7–2.5 h per functional
on the CPU for a trajectory that had already diverged at 100.

### Merge

```bash
cat results_microsoft_gpu_s*.jsonl results_microsoft_cpu_s*.jsonl > results_microsoft.jsonl
python make_report.py --results results_microsoft.jsonl
```

Safe because every line is an independent record and the report keys on
(system, functional, device). The `cr` files are kept separate and read by
`summarize_hard.py`; their passes B/C must never enter the speedup table.

## 4. Where sharding is honest and where it is not

`--shard I/K` deals systems **round-robin down the AO-sorted list**, so every
shard gets the same mix of cheap and expensive work. Contiguous slicing
would hand one job every large system. Each shard writes its own file
because concurrent appends to one JSONL interleave.

Each shard file is **seeded** at start with the prior plain records for its
device (the 52 GPU or 52 CPU lines from job 59601963), so `--resume` sees
them. That is why the per-shard manifests show 6–12 `already_recorded`
points: those are the real, kept results, not re-runs.

## 5. Transparency: the manifest system

Every sbatch task calls `run_bench.py --manifest` **before `srun`**. The
manifest is produced inside `main()` from the *same* sized/filtered/sharded
list and the *same* resume set the run loop is about to use — it is not a
parallel reimplementation and cannot drift. It records:

- every (system, functional, device) the task will touch, with status
  `run` / `already_recorded` / `over_cpu_cap`, nao, natm, ECP presence, and
  the per-point cost estimate;
- the complete SCF settings, with `scf_opts` and an explicit
  `timing_comparable_to_plain_sweep` boolean;
- the shard assignment, `--only`/`--exclude`, the wall limit, whether the
  node was exclusive (read back from the Slurm job record, not assumed),
  the array job and task ids, the git commit, library versions, GPU model,
  the full `argv`.

`make_manifest.py` assembles one markdown per group with the settings, the
SCF-aid declaration up front, provenance, a per-shard table, and every point
— filled in with measured E/cycles/wall once results exist. `--check`
proves gpu + cpu + cr together cover **all 960 owed points exactly once**
(stabilised reruns are listed but do not count toward or against). It has
been run against the generated manifests: `PARTITION OK`.

The provenance variables (`BENCH_WALL_LIMIT`, `BENCH_EXCLUSIVE`,
`BENCH_GROUP`) also land in the `meta` header of every results file, so a
record is self-describing without the manifest.

## 6. Cost model and its limits

Fitted from job 59601963 **per SCF cycle**, converged runs only, the two Cr
systems excluded, at 20 cycles (median observed 17, max 42):

| device | pure | hybrid |
|---|---|---|
| GPU | `nao^0.56` | `nao^2.25` |
| CPU | `nao^2.98` | `nao^3.01` |

**Lower bounds.** Fitted on 367–692 AO; the set reaches 2767. The model
lives in `run_bench.py` as `COST_MODEL` and is recorded in every manifest;
nothing measured depends on it. A naive fit on raw wall time gives GPU
`nao^2.93` and ~127 h — inflated by the two non-converged Cr systems.

## 7. Open question — B3LYP on rev_xx11118

**Both devices converged** and differ by **3.1e-3 Ha** (GPU −2614.75633,
CPU −2614.75319). At `conv_tol` 1e-9 that is not tolerance. Most likely two
SCF solutions on a near-degenerate Cr d manifold (85 / 73 cycles, both
struggling), but unproven. `rev_xx11194`/B3LYP shows a gap of the same size.

Group `cr` passes B and C drive both devices to a stable solution by two
independent routes. **If B3LYP still disagrees once both sides are properly
converged, that is a gpu4pyscf bug and leaves the benchmark.** For contrast,
M06-2X on the same molecule converged on both devices and agrees to 8e-10.

## 8. Risks not covered by the plan

- **Memory at the top of the set.** No run above 692 AO exists; the first
  >2000 AO hybrid on a 40 GB A100 is untested. No `hbm80g` nodes are
  visible in this partition, so the fallback is a smaller `--max-nao` and
  a separate pass.
- **New non-convergers.** A system that hits 100 cycles is recorded as done.
  After the gpu/cpu groups finish, `grep -l NOT.CONVERGED logs/ms_*.out`;
  any new ones go through the `cr` escalation by adding them to its arrays.

## 9. Verification already done

- Manifest point list == `--dry-run` decision list, set-compared, identical.
- `make_manifest.py --check` on the generated manifests: 960 owed, 960
  claimed, `PARTITION OK`; the cr passes correctly counted as reruns.
- All seven SCF-knob combinations converge to the same energy on both
  devices (H₂O/STO-3G, PBE0), including `newton()` on GPU.
- Full 367-AO system end-to-end with stabilisation flags: −601.38141061,
  matching the plain value from job 59601963.
- `_bench_common.sh` sourced outside Slurm from an unrelated cwd resolves
  REPO/BENCH correctly.
- All sbatch files and the preamble pass `bash -n`.

**Not verified:** no job has been submitted. The Slurm directives, the array
indexing, the `scontrol`-derived `BENCH_EXCLUSIVE`, and the manifest's
`slurm_*` fields are unexercised at runtime. The first thing to check after
submission is that `manifests/gpu_s1of4.json` exists and has
`"exclusive": "yes"`.

## 10. Revision 2026-11-09 — the CPU leg above 1000 AO (`cpubig`)

§2's "not worth revisiting" is withdrawn. The headline figure
(`make_speedup_figure.py`) claims speedup grows with system size, and its
CPU reference ends at 992 AO — the 64 largest systems (1002–2767 AO) have no
pair and are absent from the plot that makes the claim. They are now owed.

**Shard group `cpubig`** — `run_bench_cpubig.sbatch`, driven by
`tasks_cpubig.tsv` (written by `make_cpubig_tasks.py`). Same measurement as
group `cpu` in every respect: plain first-order RKS, library-default SCF,
16 threads, `--exclusive`, GPU-node EPYC 7763, `--max-nao-cpu 0` to lift the
cap. One task per system, split by functional wherever the estimate exceeds
12 h, so every splittable task fits a **24 h** request even at ~2× the
estimate. 48 h requests were avoided on purpose: they backfill poorly and
sit behind any maintenance reservation (the one starting 2026-11-11 06:00 is
seven days long), whereas the 24 h / 12 h tasks were eligible the moment
they were submitted. Only three single points too large to split
(Sc2SC76/pbe, pp5/m06-2x, porphy/b3lyp, ~16–22 h each) are in the 48 h
bucket and will wait for the window.

| | |
|---|---|
| tasks | 104 (3 at 48 h, 79 at 24 h, 22 at 12 h) |
| CPU points | **363** |
| estimate | ~820 node-hours (per-cycle fit on the 267 converged CPU records, 367–992 AO, × the GPU plain cycle count of the same point; max fit residual 1.7×) |
| owed set | now 1323 = 960 + 363 |

**What is owed above 1000 AO:** CPU wherever the GPU plain record
*converged*. A pair needs a converged plain run on both sides, and a CPU
run of a point the GPU could not converge can never be one. The **21 such
points** (porphy ×5, pp5 ×5, FeBF4 ×4, rev_xx11136 ×3, rev_xx11135 ×2,
Sc2SC76 ×1, rev_xx11193 ×1) are **deferred, not owed** — listed in the header
of `tasks_cpubig.tsv`, reported by `make_manifest.py --check`, and would have
cost ~330 node-hours at 100 cycles for rows the figure excludes.

Each task has its own results file (`results_microsoft_cpubig_t<NN>_<uid>.jsonl`)
and manifest; `--resume` makes a wall-clock kill lose only the point in
flight. `make_speedup_figure.py` globs the new files by default. Do not
regenerate `tasks_cpubig.tsv` while any cpubig task is queued: the array
index is the row number.
