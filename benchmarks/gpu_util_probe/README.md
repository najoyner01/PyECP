# GPU-utilisation probe (can several SCFs share one A100?)

Three transition-metal complexes at the Microsoft-benchmark level of theory
(RKS, def2-TZVP + def2-ECP, direct SCF, grid (75,302), conv_tol 1e-9,
max_cycle 100, no density fitting), run with `nvidia-smi` sampled at 10 Hz
in the background and the trace cut per SCF cycle via `mf.callback`.

| size | system | formula | natm | nao | origin |
|---|---|---|---:|---:|---|
| small | TiCl4 | TiCl4 | 5 | 193 | exp. Td geometry (the Microsoft set starts at 367 AO) |
| medium | rev_xx11158 | C6H14Cl2O5W | 28 | 539 | Microsoft set, verbatim |
| large | rev_xx11175 | C13H11NO5SW | 32 | 732 | Microsoft set, verbatim |

| file | role |
|---|---|
| `systems_probe.py` | the three entries; reuses `microsoft_benchmark/systems_microsoft.build_mol` |
| `gpu_monitor.py` | background `nvidia-smi --query-gpu ... -lms` sampler + window statistics |
| `run_probe.py` | driver: one JSONL record per (system, xc) with whole-SCF, steady-state and per-cycle GPU stats |
| `summarize_probe.py` | tables; `--solo` adds slowdown and throughput-gain columns for concurrent runs |
| `run_probe_solo.sbatch` | phase 1: one SCF at a time, 3 systems x 6 functionals, exclusive node, debug QoS |
| `run_probe_concurrent.sbatch` | phase 2: several processes on the same GPU (A: S+M+L, B: 3xS, C: 2xM), PBE + B3LYP |
| `results/*.jsonl`, `results/*.nvsmi.csv` | records and the raw samples |

```bash
sbatch run_probe_solo.sbatch
sbatch run_probe_concurrent.sbatch
python summarize_probe.py results/solo_<job>.jsonl --cycles
python summarize_probe.py results/conc_<job>.jsonl --solo results/solo_<job>.jsonl
```

What the columns mean: `util%` is the mean of `utilization.gpu` over the
SCF (fraction of the sample period in which at least one kernel was
running; it says nothing about how many SMs were busy), `steady%` the same
from the 2nd cycle on, `ge90`/`le10` the fraction of samples at or above 90 %
and at or below 10 %, `memBW%` the mean `utilization.memory`, `peakGB` the
peak device memory in use (includes the cupy pool). Concurrency is plain
CUDA time-slicing between processes; MPS is not enabled on Perlmutter
compute nodes by default.
