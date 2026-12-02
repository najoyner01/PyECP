# Manifest — shard group `cr`

## What this group runs

Shards in this group differ in which system/functional they cover (one pair per shard); the union is shown here and the per-shard table below has the breakdown.

| setting | value |
|---|---|
| basis | `def2-tzvp` on every atom, def2-ECP where the set defines one |
| functionals | b3lyp, m06-2x, pbe0, pbe, svwn, tpss |
| devices | gpu, cpu |
| method | RKS, direct SCF |
| grid | (75, 302) |
| conv_tol | 1e-09 |
| max_cycle | 100 / 300 |
| CPU threads | 16 |
| wall limit | 12:00:00 |
| exclusive node | yes |
| restricted to | rev_xx11118, rev_xx11194 |

## SCF convergence aids

**This group uses NON-DEFAULT SCF settings.** Wall times from these shards are reference-energy runs and must NOT be quoted as GPU-vs-CPU speedups. The settings are stamped into every result record as `scf_opts` and are part of the resume key.

| scf_opts | shards |
|---|---|
| `{}` | rev_xx11118_b3lyp_A_plain, rev_xx11118_m06-2x_A_plain, rev_xx11118_pbe0_A_plain, rev_xx11118_pbe_A_plain, rev_xx11118_svwn_A_plain, rev_xx11118_tpss_A_plain, rev_xx11194_b3lyp_A_plain, rev_xx11194_m06-2x_A_plain, rev_xx11194_pbe0_A_plain, rev_xx11194_pbe_A_plain, rev_xx11194_svwn_A_plain, rev_xx11194_tpss_A_plain |
| `{"second_order": true}` | rev_xx11118_b3lyp_B_newton, rev_xx11118_m06-2x_B_newton, rev_xx11118_pbe0_B_newton, rev_xx11118_pbe_B_newton, rev_xx11118_svwn_B_newton, rev_xx11118_tpss_B_newton, rev_xx11194_b3lyp_B_newton, rev_xx11194_m06-2x_B_newton, rev_xx11194_pbe0_B_newton, rev_xx11194_pbe_B_newton, rev_xx11194_svwn_B_newton, rev_xx11194_tpss_B_newton |
| `{"damp": 0.3, "diis_start_cycle": 8, "level_shift": 0.3, "max_cycle": 300}` | rev_xx11118_b3lyp_C_damped, rev_xx11118_m06-2x_C_damped, rev_xx11118_pbe0_C_damped, rev_xx11118_pbe_C_damped, rev_xx11118_svwn_C_damped, rev_xx11118_tpss_C_damped, rev_xx11194_b3lyp_C_damped, rev_xx11194_m06-2x_C_damped, rev_xx11194_pbe0_C_damped, rev_xx11194_pbe_C_damped, rev_xx11194_svwn_C_damped, rev_xx11194_tpss_C_damped |

## Provenance (from the first shard manifest)

- git_commit: `9f8e54755`
- gpu4pyscf: `1.8.1`
- pyscf: `2.13.0`
- cupy: `14.2.0`
- contract_engine: `cutensor`
- gpu: `NVIDIA A100-SXM4-40GB`
- cuda_runtime: `13020`
- python: `3.13.15`
- numpy: `2.2.6`
- hostname: `nid002113`

## Shards

| shard | systems | AO range | run | recorded | over cap | est. wall | results file | slurm |
|---|---|---|---|---|---|---|---|---|
| rev_xx11118_b3lyp_A_plain | 1 | 637–637 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11118_b3lyp.jsonl` | 59714590_4 |
| rev_xx11118_b3lyp_B_newton | 1 | 637–637 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11118_b3lyp.jsonl` | 59714590_4 |
| rev_xx11118_b3lyp_C_damped | 1 | 637–637 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11118_b3lyp.jsonl` | 59714590_4 |
| rev_xx11118_m06-2x_A_plain | 1 | 637–637 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11118_m06-2x.jsonl` | 59714590_6 |
| rev_xx11118_m06-2x_B_newton | 1 | 637–637 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11118_m06-2x.jsonl` | 59714590_6 |
| rev_xx11118_m06-2x_C_damped | 1 | 637–637 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11118_m06-2x.jsonl` | 59714590_6 |
| rev_xx11118_pbe0_A_plain | 1 | 637–637 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11118_pbe0.jsonl` | 59714590_5 |
| rev_xx11118_pbe0_B_newton | 1 | 637–637 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11118_pbe0.jsonl` | 59714590_5 |
| rev_xx11118_pbe0_C_damped | 1 | 637–637 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11118_pbe0.jsonl` | 59714590_5 |
| rev_xx11118_pbe_A_plain | 1 | 637–637 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11118_pbe.jsonl` | 59714590_2 |
| rev_xx11118_pbe_B_newton | 1 | 637–637 | 2 | 0 | 0 | 0.1 h | `results_cr_rev_xx11118_pbe.jsonl` | 59714590_2 |
| rev_xx11118_pbe_C_damped | 1 | 637–637 | 2 | 0 | 0 | 0.1 h | `results_cr_rev_xx11118_pbe.jsonl` | 59714590_2 |
| rev_xx11118_svwn_A_plain | 1 | 637–637 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11118_svwn.jsonl` | 59714590_1 |
| rev_xx11118_svwn_B_newton | 1 | 637–637 | 2 | 0 | 0 | 0.1 h | `results_cr_rev_xx11118_svwn.jsonl` | 59714590_1 |
| rev_xx11118_svwn_C_damped | 1 | 637–637 | 2 | 0 | 0 | 0.1 h | `results_cr_rev_xx11118_svwn.jsonl` | 59714590_1 |
| rev_xx11118_tpss_A_plain | 1 | 637–637 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11118_tpss.jsonl` | 59714590_3 |
| rev_xx11118_tpss_B_newton | 1 | 637–637 | 2 | 0 | 0 | 0.1 h | `results_cr_rev_xx11118_tpss.jsonl` | 59714590_3 |
| rev_xx11118_tpss_C_damped | 1 | 637–637 | 2 | 0 | 0 | 0.1 h | `results_cr_rev_xx11118_tpss.jsonl` | 59714590_3 |
| rev_xx11194_b3lyp_A_plain | 1 | 692–692 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11194_b3lyp.jsonl` | 60046551_10 |
| rev_xx11194_b3lyp_B_newton | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_b3lyp.jsonl` | 60046551_10 |
| rev_xx11194_b3lyp_C_damped | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_b3lyp.jsonl` | 60046551_10 |
| rev_xx11194_m06-2x_A_plain | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_m06-2x.jsonl` | 60046551_12 |
| rev_xx11194_m06-2x_B_newton | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_m06-2x.jsonl` | 60046551_12 |
| rev_xx11194_m06-2x_C_damped | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_m06-2x.jsonl` | 60046551_12 |
| rev_xx11194_pbe0_A_plain | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_pbe0.jsonl` | 60046551_11 |
| rev_xx11194_pbe0_B_newton | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_pbe0.jsonl` | 60046551_11 |
| rev_xx11194_pbe0_C_damped | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_pbe0.jsonl` | 60046551_11 |
| rev_xx11194_pbe_A_plain | 1 | 692–692 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11194_pbe.jsonl` | 60046551_8 |
| rev_xx11194_pbe_B_newton | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_pbe.jsonl` | 60046551_8 |
| rev_xx11194_pbe_C_damped | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_pbe.jsonl` | 60046551_8 |
| rev_xx11194_svwn_A_plain | 1 | 692–692 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11194_svwn.jsonl` | 60046551_7 |
| rev_xx11194_svwn_B_newton | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_svwn.jsonl` | 60046551_7 |
| rev_xx11194_svwn_C_damped | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_svwn.jsonl` | 60046551_7 |
| rev_xx11194_tpss_A_plain | 1 | 692–692 | 0 | 2 | 0 | 0.0 h | `results_cr_rev_xx11194_tpss.jsonl` | 60046551_9 |
| rev_xx11194_tpss_B_newton | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_tpss.jsonl` | 60046551_9 |
| rev_xx11194_tpss_C_damped | 1 | 692–692 | 2 | 0 | 0 | 0.2 h | `results_cr_rev_xx11194_tpss.jsonl` | 60046551_9 |

Estimates use the per-cycle model `{'gpu/pure': [0.03517, 0.56], 'gpu/hybrid': [2.064e-06, 2.25], 'cpu/pure': [9.689e-08, 2.98], 'cpu/hybrid': [9.128e-08, 3.01]}` at 20 cycles (job 59601963, 367-692 AO, converged runs; LOWER BOUND above 692 AO).

## Every point, by shard

Status is what the manifest planned. Where a result exists in the shard's output file, the measured energy, cycles and wall are shown; `NC` marks a run that hit max_cycle. A row with a plan but no result has not run yet (or the shard was killed before reaching it).

### shard rev_xx11118_b3lyp_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | b3lyp | gpu | already_recorded | -2614.75633351 | 85 | 10:29 |  |
| rev_xx11118 | Cr | 637 | - | b3lyp | cpu | already_recorded | -2614.75318971 | 73 | 25:04 |  |

### shard rev_xx11118_b3lyp_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | b3lyp | gpu | run | -2614.76069605 | 0 | 15:27 |  |
| rev_xx11118 | Cr | 637 | - | b3lyp | cpu | run | -2614.76069605 | 0 | 55:33 |  |

### shard rev_xx11118_b3lyp_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | b3lyp | gpu | run | -2614.76069605 | 87 | 10:20 |  |
| rev_xx11118 | Cr | 637 | - | b3lyp | cpu | run | -2614.76069605 | 99 | 29:37 |  |

### shard rev_xx11118_m06-2x_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | m06-2x | gpu | already_recorded | -2614.35031346 | 91 | 10:22 |  |
| rev_xx11118 | Cr | 637 | - | m06-2x | cpu | already_recorded | -2614.35031346 | 79 | 27:59 |  |

### shard rev_xx11118_m06-2x_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | m06-2x | gpu | run | -2614.35933904 | 0 | 14:03 |  |
| rev_xx11118 | Cr | 637 | - | m06-2x | cpu | run | -2614.35933904 | 0 | 56:55 |  |

### shard rev_xx11118_m06-2x_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | m06-2x | gpu | run | -2614.35031245 | 300 | 33:59 | **NC** |
| rev_xx11118 | Cr | 637 | - | m06-2x | cpu | run |  |  |  |  |

### shard rev_xx11118_pbe0_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | pbe0 | gpu | already_recorded | -2613.41905679 | 100 | 12:03 | **NC** |
| rev_xx11118 | Cr | 637 | - | pbe0 | cpu | already_recorded | -2613.41905679 | 91 | 28:41 |  |

### shard rev_xx11118_pbe0_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | pbe0 | gpu | run | -2613.42018258 | 0 | 13:55 |  |
| rev_xx11118 | Cr | 637 | - | pbe0 | cpu | run | -2613.42018258 | 0 | 32:12 |  |

### shard rev_xx11118_pbe0_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | pbe0 | gpu | run | -2613.41906392 | 300 | 34:26 | **NC** |
| rev_xx11118 | Cr | 637 | - | pbe0 | cpu | run | -2613.40983386 | 300 | 1:29:11 | **NC** |

### shard rev_xx11118_pbe_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | pbe | gpu | already_recorded | -2394.69499230 | 100 | 2:01 | **NC** |
| rev_xx11118 | Cr | 637 | - | pbe | cpu | already_recorded | -2613.29973095 | 100 | 33:27 | **NC** |

### shard rev_xx11118_pbe_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | pbe | gpu | run | -2613.31792827 | 0 | 4:01 |  |
| rev_xx11118 | Cr | 637 | - | pbe | cpu | run | -2613.31792827 | 0 | 42:20 |  |

### shard rev_xx11118_pbe_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | pbe | gpu | run | -2613.31792744 | 300 | 5:43 | **NC** |
| rev_xx11118 | Cr | 637 | - | pbe | cpu | run | -2613.31451680 | 300 | 1:19:54 | **NC** |

### shard rev_xx11118_svwn_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | svwn | gpu | already_recorded | -1504.02785087 | 100 | 1:58 | **NC** |
| rev_xx11118 | Cr | 637 | - | svwn | cpu | already_recorded | -2604.02931096 | 100 | 30:51 | **NC** |

### shard rev_xx11118_svwn_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | svwn | gpu | run | -2604.04664346 | 0 | 4:12 |  |
| rev_xx11118 | Cr | 637 | - | svwn | cpu | run | -2604.04664346 | 0 | 1:05:00 |  |

### shard rev_xx11118_svwn_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | svwn | gpu | run | -2604.04663653 | 300 | 5:37 | **NC** |
| rev_xx11118 | Cr | 637 | - | svwn | cpu | run | -2604.04663749 | 300 | 1:15:06 | **NC** |

### shard rev_xx11118_tpss_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | tpss | gpu | already_recorded | -2614.90536944 | 68 | 1:26 |  |
| rev_xx11118 | Cr | 637 | - | tpss | cpu | already_recorded | -2614.90536899 | 71 | 27:18 | **NC** |

### shard rev_xx11118_tpss_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | tpss | gpu | run | -2614.90134908 | 0 | 3:23 |  |
| rev_xx11118 | Cr | 637 | - | tpss | cpu | run | -2614.90536944 | 0 | 1:00:05 |  |

### shard rev_xx11118_tpss_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11118 | Cr | 637 | - | tpss | gpu | run | -2614.90535999 | 274 | 5:36 | **NC** |
| rev_xx11118 | Cr | 637 | - | tpss | cpu | run | -2614.90134685 | 300 | 1:39:53 | **NC** |

### shard rev_xx11194_b3lyp_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | b3lyp | gpu | already_recorded | -2220.58498946 | 100 | 14:52 | **NC** |
| rev_xx11194 | Cr | 692 | y | b3lyp | cpu | already_recorded | -2220.58812858 | 93 | 47:15 |  |

### shard rev_xx11194_b3lyp_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | b3lyp | gpu | run | -2220.60299352 | 0 | 22:53 |  |
| rev_xx11194 | Cr | 692 | y | b3lyp | cpu | run | -2220.60299352 | 0 | 1:29:14 |  |

### shard rev_xx11194_b3lyp_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | b3lyp | gpu | run | -2220.60299352 | 138 | 19:26 |  |
| rev_xx11194 | Cr | 692 | y | b3lyp | cpu | run | -2220.59623769 | 300 | 2:05:53 | **NC** |

### shard rev_xx11194_m06-2x_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | m06-2x | gpu | run | -2219.95209971 | 70 | 10:03 |  |
| rev_xx11194 | Cr | 692 | y | m06-2x | cpu | run | -2219.95209971 | 61 | 37:38 |  |

### shard rev_xx11194_m06-2x_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | m06-2x | gpu | run | -2219.95209971 | 0 | 26:03 |  |
| rev_xx11194 | Cr | 692 | y | m06-2x | cpu | run | -2219.95209971 | 0 | 2:30:49 |  |

### shard rev_xx11194_m06-2x_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | m06-2x | gpu | run | -2219.95209971 | 121 | 17:58 |  |
| rev_xx11194 | Cr | 692 | y | m06-2x | cpu | run | -2219.94693640 | 156 | 1:31:37 |  |

### shard rev_xx11194_pbe0_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | pbe0 | gpu | run | -2219.48331300 | 55 | 7:47 |  |
| rev_xx11194 | Cr | 692 | y | pbe0 | cpu | run | -2219.50098698 | 72 | 35:54 |  |

### shard rev_xx11194_pbe0_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | pbe0 | gpu | run | -2219.50098698 | 0 | 23:10 |  |
| rev_xx11194 | Cr | 692 | y | pbe0 | cpu | run | -2219.50098698 | 0 | 1:29:03 |  |

### shard rev_xx11194_pbe0_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | pbe0 | gpu | run | -2219.49489802 | 300 | 40:26 | **NC** |
| rev_xx11194 | Cr | 692 | y | pbe0 | cpu | run | -2219.50098696 | 135 | 1:03:34 |  |

### shard rev_xx11194_pbe_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | pbe | gpu | already_recorded | -2201.66524753 | 100 | 2:21 | **NC** |
| rev_xx11194 | Cr | 692 | y | pbe | cpu | already_recorded | -2219.34153634 | 100 | 51:57 | **NC** |

### shard rev_xx11194_pbe_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | pbe | gpu | run | -2219.35424459 | 0 | 4:01 |  |
| rev_xx11194 | Cr | 692 | y | pbe | cpu | run | -2219.35424460 | 0 | 1:30:35 |  |

### shard rev_xx11194_pbe_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | pbe | gpu | run | -2219.35422636 | 300 | 6:20 | **NC** |
| rev_xx11194 | Cr | 692 | y | pbe | cpu | run | -2219.35424362 | 300 | 2:00:37 | **NC** |

### shard rev_xx11194_svwn_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | svwn | gpu | already_recorded | -2212.21086871 | 100 | 2:13 | **NC** |
| rev_xx11194 | Cr | 692 | y | svwn | cpu | already_recorded | -2212.20214132 | 100 | 50:53 | **NC** |

### shard rev_xx11194_svwn_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | svwn | gpu | run | -2212.24156765 | 0 | 3:45 |  |
| rev_xx11194 | Cr | 692 | y | svwn | cpu | run | -2212.24156764 | 0 | 1:43:56 |  |

### shard rev_xx11194_svwn_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | svwn | gpu | run | -2212.24156746 | 300 | 6:08 | **NC** |
| rev_xx11194 | Cr | 692 | y | svwn | cpu | run | -2212.24059305 | 300 | 2:14:19 | **NC** |

### shard rev_xx11194_tpss_A_plain

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | tpss | gpu | already_recorded | -2220.31009116 | 100 | 2:31 | **NC** |
| rev_xx11194 | Cr | 692 | y | tpss | cpu | already_recorded | -2220.31014058 | 46 | 28:37 |  |

### shard rev_xx11194_tpss_B_newton

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | tpss | gpu | run | -2220.31014058 | 0 | 4:03 |  |
| rev_xx11194 | Cr | 692 | y | tpss | cpu | run | -2220.31014058 | 0 | 2:47:30 |  |

### shard rev_xx11194_tpss_C_damped

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11194 | Cr | 692 | y | tpss | gpu | run | -2220.30680380 | 300 | 6:54 | **NC** |
| rev_xx11194 | Cr | 692 | y | tpss | cpu | run | -2220.30699030 | 300 | 2:40:31 | **NC** |

