# Manifest — shard group `cpu`

## What this group runs

| setting | value |
|---|---|
| basis | `def2-tzvp` on every atom, def2-ECP where the set defines one |
| functionals | svwn, pbe, tpss, b3lyp, pbe0, m06-2x |
| devices | cpu |
| method | RKS, direct SCF |
| grid | (75, 302) |
| conv_tol | 1e-09 |
| max_cycle | 100 |
| CPU threads | 16 |
| CPU leg skipped above | 1000 AO |
| systems dropped above | 1000 AO |
| wall limit | 1-00:00:00 |
| exclusive node | yes |
| excluded | rev_xx11118, rev_xx11194 |

## SCF convergence aids

**None.** Every shard uses the library defaults: minao guess, DIIS from the start, no damping, no level shift, first-order SCF. Wall times are directly comparable to every other plain record in this benchmark.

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
- hostname: `nid003672`

## Shards

| shard | systems | AO range | run | recorded | over cap | est. wall | results file | slurm |
|---|---|---|---|---|---|---|---|---|
| s1of6 | 8 | 367–981 | 36 | 12 | 0 | 12.3 h | `results_microsoft_cpu_s1of6.jsonl` | 59714596_1 |
| s2of6 | 8 | 539–981 | 42 | 6 | 0 | 13.8 h | `results_microsoft_cpu_s2of6.jsonl` | 59714596_2 |
| s3of6 | 8 | 608–983 | 17 | 31 | 0 | 7.5 h | `results_microsoft_cpu_s3of6.jsonl` | 60046549_3 |
| s4of6 | 8 | 639–992 | 42 | 6 | 0 | 14.3 h | `results_microsoft_cpu_s4of6.jsonl` | 60046549_4 |
| s5of6 | 7 | 645–977 | 36 | 6 | 0 | 11.7 h | `results_microsoft_cpu_s5of6.jsonl` | 60046549_5 |
| s6of6 | 7 | 645–979 | 36 | 6 | 0 | 12.0 h | `results_microsoft_cpu_s6of6.jsonl` | 60046549_6 |

Estimates use the per-cycle model `{'gpu/pure': [0.03517, 0.56], 'gpu/hybrid': [2.064e-06, 2.25], 'cpu/pure': [9.689e-08, 2.98], 'cpu/hybrid': [9.128e-08, 3.01]}` at 20 cycles (job 59601963, 367-692 AO, converged runs; LOWER BOUND above 692 AO).

## Every point, by shard

Status is what the manifest planned. Where a result exists in the shard's output file, the measured energy, cycles and wall are shown; `NC` marks a run that hit max_cycle. A row with a plan but no result has not run yet (or the shard was killed before reaching it).

### shard s1of6

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11161 | Mo | 367 | y | svwn | cpu | already_recorded | -597.76419363 | 15 | 0:58 |  |
| rev_xx11161 | Mo | 367 | y | pbe | cpu | already_recorded | -601.38141061 | 15 | 1:02 |  |
| rev_xx11161 | Mo | 367 | y | tpss | cpu | already_recorded | -602.01348031 | 15 | 1:16 |  |
| rev_xx11161 | Mo | 367 | y | b3lyp | cpu | already_recorded | -601.94483959 | 13 | 1:00 |  |
| rev_xx11161 | Mo | 367 | y | pbe0 | cpu | already_recorded | -601.32172509 | 13 | 0:59 |  |
| rev_xx11161 | Mo | 367 | y | m06-2x | cpu | already_recorded | -601.57387682 | 14 | 1:15 |  |
| rev_xx11198 | Cr | 681 | - | svwn | cpu | already_recorded | -2273.29023143 | 32 | 13:34 |  |
| rev_xx11198 | Cr | 681 | - | pbe | cpu | already_recorded | -2282.34231337 | 32 | 14:17 |  |
| rev_xx11198 | Cr | 681 | - | tpss | cpu | already_recorded | -2283.91031602 | 42 | 22:09 |  |
| rev_xx11198 | Cr | 681 | - | b3lyp | cpu | already_recorded | -2283.68568351 | 17 | 8:34 |  |
| rev_xx11198 | Cr | 681 | - | pbe0 | cpu | already_recorded | -2282.34642963 | 17 | 8:25 |  |
| rev_xx11198 | Cr | 681 | - | m06-2x | cpu | already_recorded | -2283.19052409 | 19 | 10:46 |  |
| rev_xx11103 | Mo | 763 | y | svwn | cpu | run | -1429.11359947 | 18 | 8:24 |  |
| rev_xx11103 | Mo | 763 | y | pbe | cpu | run | -1437.41603080 | 18 | 8:56 |  |
| rev_xx11103 | Mo | 763 | y | tpss | cpu | run | -1438.88547938 | 18 | 10:25 |  |
| rev_xx11103 | Mo | 763 | y | b3lyp | cpu | run | -1438.72219031 | 14 | 8:08 |  |
| rev_xx11103 | Mo | 763 | y | pbe0 | cpu | run | -1437.39804203 | 14 | 7:59 |  |
| rev_xx11103 | Mo | 763 | y | m06-2x | cpu | run | -1438.13887806 | 14 | 9:13 |  |
| rev_xx11177 | Mo | 805 | y | svwn | cpu | run | -2360.24280770 | 24 | 15:09 |  |
| rev_xx11177 | Mo | 805 | y | pbe | cpu | run | -2370.45150100 | 21 | 14:30 |  |
| rev_xx11177 | Mo | 805 | y | tpss | cpu | run | -2372.20692615 | 20 | 16:10 |  |
| rev_xx11177 | Mo | 805 | y | b3lyp | cpu | run | -2372.02342125 | 20 | 14:51 |  |
| rev_xx11177 | Mo | 805 | y | pbe0 | cpu | run | -2370.58416103 | 18 | 13:33 |  |
| rev_xx11177 | Mo | 805 | y | m06-2x | cpu | run | -2371.49394195 | 18 | 15:39 |  |
| rev_xx11156 | W | 847 | y | svwn | cpu | run | -2042.38991301 | 19 | 12:48 |  |
| rev_xx11156 | W | 847 | y | pbe | cpu | run | -2052.12001214 | 20 | 14:07 |  |
| rev_xx11156 | W | 847 | y | tpss | cpu | run | -2053.83954017 | 16 | 14:17 |  |
| rev_xx11156 | W | 847 | y | b3lyp | cpu | run | -2053.66985142 | 15 | 12:32 |  |
| rev_xx11156 | W | 847 | y | pbe0 | cpu | run | -2052.20905047 | 14 | 11:52 |  |
| rev_xx11156 | W | 847 | y | m06-2x | cpu | run | -2053.07047618 | 14 | 13:44 |  |
| rev_xx11153 | Mo | 883 | y | svwn | cpu | run | -6082.37811653 | 20 | 19:02 |  |
| rev_xx11153 | Mo | 883 | y | pbe | cpu | run | -6095.40855101 | 20 | 20:13 |  |
| rev_xx11153 | Mo | 883 | y | tpss | cpu | run | -6097.22667504 | 20 | 22:33 |  |
| rev_xx11153 | Mo | 883 | y | b3lyp | cpu | run | -6097.28801054 | 16 | 18:25 |  |
| rev_xx11153 | Mo | 883 | y | pbe0 | cpu | run | -6095.60065588 | 15 | 17:42 |  |
| rev_xx11153 | Mo | 883 | y | m06-2x | cpu | run | -6096.83996169 | 17 | 21:14 |  |
| rev_xx11131 | Mo | 939 | y | svwn | cpu | run | -2192.06050255 | 18 | 16:37 |  |
| rev_xx11131 | Mo | 939 | y | pbe | cpu | run | -2202.91903515 | 17 | 17:19 |  |
| rev_xx11131 | Mo | 939 | y | tpss | cpu | run | -2204.86478685 | 17 | 19:27 |  |
| rev_xx11131 | Mo | 939 | y | b3lyp | cpu | run | -2204.70817045 | 14 | 16:22 |  |
| rev_xx11131 | Mo | 939 | y | pbe0 | cpu | run | -2203.03403459 | 14 | 16:06 |  |
| rev_xx11131 | Mo | 939 | y | m06-2x | cpu | run | -2204.00383807 | 14 | 18:01 |  |
| rev_xx11147 | Cr | 981 | - | svwn | cpu | run | -2421.41634197 | 34 | 46:33 |  |
| rev_xx11147 | Cr | 981 | - | pbe | cpu | run | -2415.41891779 | 100 | 2:40:26 | **NC** |
| rev_xx11147 | Cr | 981 | - | tpss | cpu | run | -2433.75313003 | 85 | 2:22:34 |  |
| rev_xx11147 | Cr | 981 | - | b3lyp | cpu | run | -2433.52112959 | 43 | 1:08:25 |  |
| rev_xx11147 | Cr | 981 | - | pbe0 | cpu | run | -2431.99406548 | 67 | 1:48:28 |  |
| rev_xx11147 | Cr | 981 | - | m06-2x | cpu | run | -2432.98009641 | 28 | 42:01 |  |

### shard s2of6

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11158 | W | 539 | y | svwn | cpu | already_recorded | -1593.27277417 | 16 | 3:08 |  |
| rev_xx11158 | W | 539 | y | pbe | cpu | already_recorded | -1600.11236652 | 16 | 3:19 |  |
| rev_xx11158 | W | 539 | y | tpss | cpu | already_recorded | -1601.30333702 | 16 | 4:12 |  |
| rev_xx11158 | W | 539 | y | b3lyp | cpu | already_recorded | -1601.20144386 | 14 | 3:15 |  |
| rev_xx11158 | W | 539 | y | pbe0 | cpu | already_recorded | -1600.14470842 | 13 | 3:05 |  |
| rev_xx11158 | W | 539 | y | m06-2x | cpu | already_recorded | -1600.75561849 | 14 | 4:00 |  |
| rev_xx11144 | Cr | 718 | - | svwn | cpu | run | -1953.24098346 | 43 | 21:41 |  |
| rev_xx11144 | Cr | 718 | - | pbe | cpu | run | -1961.71457959 | 30 | 15:41 |  |
| rev_xx11144 | Cr | 718 | - | tpss | cpu | run | -1963.20487887 | 20 | 12:21 |  |
| rev_xx11144 | Cr | 718 | - | b3lyp | cpu | run | -1962.98455724 | 16 | 9:32 |  |
| rev_xx11144 | Cr | 718 | - | pbe0 | cpu | run | -1961.70422183 | 17 | 9:51 |  |
| rev_xx11144 | Cr | 718 | - | m06-2x | cpu | run | -1962.49158797 | 19 | 12:51 |  |
| Pd-P4 | Pd | 776 | y | svwn | cpu | run | -1962.85209413 | 16 | 8:40 |  |
| Pd-P4 | Pd | 776 | y | pbe | cpu | run | -1971.31717731 | 14 | 8:48 |  |
| Pd-P4 | Pd | 776 | y | tpss | cpu | run | -1972.78155373 | 14 | 10:35 |  |
| Pd-P4 | Pd | 776 | y | b3lyp | cpu | run | -1972.76499772 | 14 | 9:36 |  |
| Pd-P4 | Pd | 776 | y | pbe0 | cpu | run | -1971.50470996 | 13 | 9:11 |  |
| Pd-P4 | Pd | 776 | y | m06-2x | cpu | run | -1972.17148083 | 14 | 11:26 |  |
| rev_xx11167 | Mo | 823 | y | svwn | cpu | run | -1188.36014586 | 18 | 19:11 |  |
| rev_xx11167 | Mo | 823 | y | pbe | cpu | run | -1195.46226119 | 17 | 19:04 |  |
| rev_xx11167 | Mo | 823 | y | tpss | cpu | run | -1196.79545793 | 18 | 23:03 |  |
| rev_xx11167 | Mo | 823 | y | b3lyp | cpu | run | -1196.58584471 | 15 | 19:07 |  |
| rev_xx11167 | Mo | 823 | y | pbe0 | cpu | run | -1195.54808959 | 15 | 18:54 |  |
| rev_xx11167 | Mo | 823 | y | m06-2x | cpu | run | -1196.15927217 | 15 | 21:45 |  |
| rev_xx11184 | Mo | 850 | y | svwn | cpu | run | -5559.88480254 | 15 | 15:13 |  |
| rev_xx11184 | Mo | 850 | y | pbe | cpu | run | -5571.60840275 | 15 | 16:05 |  |
| rev_xx11184 | Mo | 850 | y | tpss | cpu | run | -5573.25354432 | 15 | 18:10 |  |
| rev_xx11184 | Mo | 850 | y | b3lyp | cpu | run | -5573.31901680 | 14 | 16:33 |  |
| rev_xx11184 | Mo | 850 | y | pbe0 | cpu | run | -5571.82711988 | 13 | 15:44 |  |
| rev_xx11184 | Mo | 850 | y | m06-2x | cpu | run | -5572.87735667 | 16 | 20:21 |  |
| rev_xx11154 | Cr | 886 | - | svwn | cpu | run | -2659.86494710 | 28 | 23:07 |  |
| rev_xx11154 | Cr | 886 | - | pbe | cpu | run | -2671.40837109 | 25 | 22:08 | **NC** |
| rev_xx11154 | Cr | 886 | - | tpss | cpu | run | -2673.42319367 | 34 | 34:05 |  |
| rev_xx11154 | Cr | 886 | - | b3lyp | cpu | run | -2673.14177119 | 22 | 21:35 |  |
| rev_xx11154 | Cr | 886 | - | pbe0 | cpu | run | -2671.41905966 | 20 | 19:02 |  |
| rev_xx11154 | Cr | 886 | - | m06-2x | cpu | run | -2672.55218944 | 23 | 24:16 |  |
| rev_xx11192 | Mo | 959 | y | svwn | cpu | run | -1240.97027584 | 20 | 20:16 |  |
| rev_xx11192 | Mo | 959 | y | pbe | cpu | run | -1249.56244508 | 19 | 20:48 |  |
| rev_xx11192 | Mo | 959 | y | tpss | cpu | run | -1251.14062906 | 19 | 22:55 |  |
| rev_xx11192 | Mo | 959 | y | b3lyp | cpu | run | -1250.95061185 | 16 | 20:15 |  |
| rev_xx11192 | Mo | 959 | y | pbe0 | cpu | run | -1249.56677525 | 16 | 20:02 |  |
| rev_xx11192 | Mo | 959 | y | m06-2x | cpu | run | -1250.32964067 | 17 | 22:42 |  |
| rev_xx11191 | Mo | 981 | y | svwn | cpu | run | -1670.07786492 | 19 | 21:20 |  |
| rev_xx11191 | Mo | 981 | y | pbe | cpu | run | -1679.34113179 | 19 | 22:44 |  |
| rev_xx11191 | Mo | 981 | y | tpss | cpu | run | -1681.03869613 | 19 | 25:34 |  |
| rev_xx11191 | Mo | 981 | y | b3lyp | cpu | run | -1680.87306751 | 17 | 22:47 |  |
| rev_xx11191 | Mo | 981 | y | pbe0 | cpu | run | -1679.45076850 | 17 | 22:19 |  |
| rev_xx11191 | Mo | 981 | y | m06-2x | cpu | run | -1680.22106896 | 16 | 24:06 |  |

### shard s3of6

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11188 | Mo | 608 | y | svwn | cpu | already_recorded | -819.92539199 | 18 | 5:29 |  |
| rev_xx11188 | Mo | 608 | y | pbe | cpu | already_recorded | -825.47416841 | 18 | 5:40 |  |
| rev_xx11188 | Mo | 608 | y | tpss | cpu | already_recorded | -826.46895883 | 19 | 7:10 |  |
| rev_xx11188 | Mo | 608 | y | b3lyp | cpu | already_recorded | -826.34223666 | 17 | 5:55 |  |
| rev_xx11188 | Mo | 608 | y | pbe0 | cpu | already_recorded | -825.43446132 | 16 | 5:41 |  |
| rev_xx11188 | Mo | 608 | y | m06-2x | cpu | already_recorded | -825.88108372 | 16 | 6:43 |  |
| rev_xx11175 | W | 732 | y | svwn | cpu | already_recorded | -1389.58862463 | 22 | 8:49 |  |
| rev_xx11175 | W | 732 | y | pbe | cpu | already_recorded | -1397.46046573 | 22 | 9:23 |  |
| rev_xx11175 | W | 732 | y | tpss | cpu | already_recorded | -1398.84927506 | 19 | 10:11 |  |
| rev_xx11175 | W | 732 | y | b3lyp | cpu | already_recorded | -1398.67750490 | 17 | 8:30 |  |
| rev_xx11175 | W | 732 | y | pbe0 | cpu | already_recorded | -1397.43446156 | 16 | 8:06 |  |
| rev_xx11175 | W | 732 | y | m06-2x | cpu | already_recorded | -1398.12468951 | 15 | 8:54 |  |
| rev_xx11197 | Cr | 779 | - | svwn | cpu | already_recorded | -1936.58880346 | 47 | 34:53 |  |
| rev_xx11197 | Cr | 779 | - | pbe | cpu | already_recorded | -1945.16028250 | 41 | 31:35 |  |
| rev_xx11197 | Cr | 779 | - | tpss | cpu | already_recorded | -1946.68882462 | 19 | 17:10 |  |
| rev_xx11197 | Cr | 779 | - | b3lyp | cpu | already_recorded | -1946.46260199 | 16 | 13:42 |  |
| rev_xx11197 | Cr | 779 | - | pbe0 | cpu | already_recorded | -1945.18072050 | 16 | 13:46 |  |
| rev_xx11197 | Cr | 779 | - | m06-2x | cpu | already_recorded | -1945.96707230 | 19 | 18:28 |  |
| rev_xx11134 | Mo | 824 | y | svwn | cpu | already_recorded | -1110.78685089 | 20 | 12:32 |  |
| rev_xx11134 | Mo | 824 | y | pbe | cpu | already_recorded | -1118.37676177 | 22 | 14:29 |  |
| rev_xx11134 | Mo | 824 | y | tpss | cpu | already_recorded | -1119.75976151 | 19 | 15:29 |  |
| rev_xx11134 | Mo | 824 | y | b3lyp | cpu | already_recorded | -1119.60024474 | 16 | 12:31 |  |
| rev_xx11134 | Mo | 824 | y | pbe0 | cpu | already_recorded | -1118.36012319 | 16 | 12:19 |  |
| rev_xx11134 | Mo | 824 | y | m06-2x | cpu | already_recorded | -1119.02305236 | 15 | 13:31 |  |
| rev_xx11129 | Mo | 860 | y | svwn | cpu | already_recorded | -1832.06207420 | 20 | 16:39 |  |
| rev_xx11129 | Mo | 860 | y | pbe | cpu | already_recorded | -1841.31009232 | 22 | 19:30 |  |
| rev_xx11129 | Mo | 860 | y | tpss | cpu | already_recorded | -1842.94949736 | 21 | 21:05 |  |
| rev_xx11129 | Mo | 860 | y | b3lyp | cpu | already_recorded | -1842.77908293 | 16 | 16:43 |  |
| rev_xx11129 | Mo | 860 | y | pbe0 | cpu | already_recorded | -1841.37822672 | 16 | 16:43 |  |
| rev_xx11129 | Mo | 860 | y | m06-2x | cpu | already_recorded | -1842.20164896 | 16 | 18:18 |  |
| rev_xx11139 | Mo | 902 | y | svwn | cpu | already_recorded | -1970.17789133 | 17 | 16:24 |  |
| rev_xx11139 | Mo | 902 | y | pbe | cpu | run | -1980.01080825 | 17 | 17:36 |  |
| rev_xx11139 | Mo | 902 | y | tpss | cpu | run | -1981.77139598 | 17 | 20:09 |  |
| rev_xx11139 | Mo | 902 | y | b3lyp | cpu | run | -1981.60652607 | 15 | 17:43 |  |
| rev_xx11139 | Mo | 902 | y | pbe0 | cpu | run | -1980.12845591 | 15 | 17:33 |  |
| rev_xx11139 | Mo | 902 | y | m06-2x | cpu | run | -1980.97739538 | 14 | 18:56 |  |
| rev_xx11166 | Mo | 963 | y | svwn | cpu | run | -3630.27609659 | 100 | 1:47:49 | **NC** |
| rev_xx11166 | Mo | 963 | y | pbe | cpu | run | -3641.03822969 | 100 | 1:54:49 | **NC** |
| rev_xx11166 | Mo | 963 | y | tpss | cpu | run | -3642.62604965 | 100 | 2:05:46 | **NC** |
| rev_xx11166 | Mo | 963 | y | b3lyp | cpu | run | -3642.94674385 | 41 | 49:34 | **NC** |
| rev_xx11166 | Mo | 963 | y | pbe0 | cpu | run | -3641.40990444 | 30 | 35:30 | **NC** |
| rev_xx11166 | Mo | 963 | y | m06-2x | cpu | run | -3642.35323365 | 23 | 31:26 | **NC** |
| rev_xx11112 | Cr | 983 | - | svwn | cpu | run | -2451.95630928 | 32 | 37:51 |  |
| rev_xx11112 | Cr | 983 | - | pbe | cpu | run | -2463.17811333 | 26 | 32:09 |  |
| rev_xx11112 | Cr | 983 | - | tpss | cpu | run | -2465.17903930 | 36 | 49:10 |  |
| rev_xx11112 | Cr | 983 | - | b3lyp | cpu | run | -2464.90722811 | 19 | 26:03 |  |
| rev_xx11112 | Cr | 983 | - | pbe0 | cpu | run | -2463.21777104 | 19 | 26:07 |  |
| rev_xx11112 | Cr | 983 | - | m06-2x | cpu | run | -2464.27634209 | 19 | 28:20 |  |

### shard s4of6

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11163 | W | 639 | y | svwn | cpu | already_recorded | -864.24224884 | 18 | 6:35 |  |
| rev_xx11163 | W | 639 | y | pbe | cpu | already_recorded | -870.09722336 | 16 | 6:21 |  |
| rev_xx11163 | W | 639 | y | tpss | cpu | already_recorded | -871.14942721 | 18 | 8:11 |  |
| rev_xx11163 | W | 639 | y | b3lyp | cpu | already_recorded | -870.99334987 | 14 | 6:12 |  |
| rev_xx11163 | W | 639 | y | pbe0 | cpu | already_recorded | -870.07250822 | 14 | 6:07 |  |
| rev_xx11163 | W | 639 | y | m06-2x | cpu | already_recorded | -870.55306468 | 14 | 7:13 |  |
| rev_xx11164 | Mo | 738 | y | svwn | cpu | run | -1367.73793870 | 19 | 8:52 |  |
| rev_xx11164 | Mo | 738 | y | pbe | cpu | run | -1375.64188931 | 20 | 9:45 |  |
| rev_xx11164 | Mo | 738 | y | tpss | cpu | run | -1377.04358410 | 17 | 10:22 |  |
| rev_xx11164 | Mo | 738 | y | b3lyp | cpu | run | -1376.87445635 | 14 | 7:50 |  |
| rev_xx11164 | Mo | 738 | y | pbe0 | cpu | run | -1375.63364179 | 13 | 7:25 |  |
| rev_xx11164 | Mo | 738 | y | m06-2x | cpu | run | -1376.32534832 | 13 | 8:48 |  |
| rev_xx11159 | W | 781 | y | svwn | cpu | run | -1070.62826980 | 18 | 10:33 |  |
| rev_xx11159 | W | 781 | y | pbe | cpu | run | -1077.94084361 | 18 | 10:59 |  |
| rev_xx11159 | W | 781 | y | tpss | cpu | run | -1079.26899213 | 18 | 13:19 |  |
| rev_xx11159 | W | 781 | y | b3lyp | cpu | run | -1079.08983751 | 14 | 10:09 |  |
| rev_xx11159 | W | 781 | y | pbe0 | cpu | run | -1077.90160447 | 14 | 10:02 |  |
| rev_xx11159 | W | 781 | y | m06-2x | cpu | run | -1078.53618599 | 14 | 11:52 |  |
| rev_xx11133 | Cr | 828 | - | svwn | cpu | run | -2372.20955716 | 27 | 21:48 |  |
| rev_xx11133 | Cr | 828 | - | pbe | cpu | run | -2382.25958281 | 31 | 26:27 |  |
| rev_xx11133 | Cr | 828 | - | tpss | cpu | run | -2384.05626342 | 46 | 45:51 |  |
| rev_xx11133 | Cr | 828 | - | b3lyp | cpu | run | -2383.80755515 | 16 | 15:40 |  |
| rev_xx11133 | Cr | 828 | - | pbe0 | cpu | run | -2382.29565473 | 16 | 15:29 |  |
| rev_xx11133 | Cr | 828 | - | m06-2x | cpu | run | -2383.24811981 | 17 | 18:14 |  |
| rev_xx11121 | W | 861 | y | svwn | cpu | run | -3676.92724694 | 19 | 10:36 |  |
| rev_xx11121 | W | 861 | y | pbe | cpu | run | -3687.79892193 | 18 | 10:57 |  |
| rev_xx11121 | W | 861 | y | tpss | cpu | run | -3689.47912620 | 17 | 12:13 |  |
| rev_xx11121 | W | 861 | y | b3lyp | cpu | run | -3689.40679469 | 16 | 10:52 |  |
| rev_xx11121 | W | 861 | y | pbe0 | cpu | run | -3687.83992909 | 16 | 10:49 |  |
| rev_xx11121 | W | 861 | y | m06-2x | cpu | run | -3688.84601060 | 17 | 13:07 |  |
| rev_xx11126 | Cr | 909 | - | svwn | cpu | run | -2108.56591976 | 25 | 25:18 |  |
| rev_xx11126 | Cr | 909 | - | pbe | cpu | run | -2118.39915860 | 27 | 28:28 |  |
| rev_xx11126 | Cr | 909 | - | tpss | cpu | run | -2120.16539704 | 29 | 35:36 |  |
| rev_xx11126 | Cr | 909 | - | b3lyp | cpu | run | -2119.88748842 | 21 | 24:59 |  |
| rev_xx11126 | Cr | 909 | - | pbe0 | cpu | run | -2118.41387978 | 19 | 22:48 |  |
| rev_xx11126 | Cr | 909 | - | m06-2x | cpu | run | -2119.31549076 | 20 | 25:53 |  |
| rev_xx11130 | Mo | 968 | y | svwn | cpu | run | -1419.90595015 | 22 | 19:19 |  |
| rev_xx11130 | Mo | 968 | y | pbe | cpu | run | -1429.57378452 | 23 | 21:21 |  |
| rev_xx11130 | Mo | 968 | y | tpss | cpu | run | -1431.30420231 | 25 | 25:15 |  |
| rev_xx11130 | Mo | 968 | y | b3lyp | cpu | run | -1431.06429859 | 18 | 19:27 |  |
| rev_xx11130 | Mo | 968 | y | pbe0 | cpu | run | -1429.51424310 | 18 | 19:16 |  |
| rev_xx11130 | Mo | 968 | y | m06-2x | cpu | run | -1430.39576160 | 18 | 20:58 |  |
| rev_xx11109 | Mo | 992 | y | svwn | cpu | run | -3654.25552814 | 31 | 22:27 |  |
| rev_xx11109 | Mo | 992 | y | pbe | cpu | run | -3669.44278982 | 27 | 21:07 |  |
| rev_xx11109 | Mo | 992 | y | tpss | cpu | run | -3672.02248847 | 25 | 21:55 |  |
| rev_xx11109 | Mo | 992 | y | b3lyp | cpu | run | -3671.79720605 | 17 | 15:19 |  |
| rev_xx11109 | Mo | 992 | y | pbe0 | cpu | run | -3669.58487674 | 16 | 14:35 |  |
| rev_xx11109 | Mo | 992 | y | m06-2x | cpu | run | -3671.01647679 | 20 | 19:04 |  |

### shard s5of6

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11105 | Mo | 645 | y | svwn | cpu | already_recorded | -919.42543689 | 21 | 6:54 |  |
| rev_xx11105 | Mo | 645 | y | pbe | cpu | already_recorded | -925.49927457 | 21 | 7:11 |  |
| rev_xx11105 | Mo | 645 | y | tpss | cpu | already_recorded | -926.59680343 | 21 | 8:46 |  |
| rev_xx11105 | Mo | 645 | y | b3lyp | cpu | already_recorded | -926.45627216 | 17 | 6:39 |  |
| rev_xx11105 | Mo | 645 | y | pbe0 | cpu | already_recorded | -925.45713648 | 17 | 6:37 |  |
| rev_xx11105 | Mo | 645 | y | m06-2x | cpu | already_recorded | -925.95305956 | 17 | 7:49 |  |
| rev_xx11187 | Mo | 738 | y | svwn | cpu | run | -1407.92129018 | 20 | 8:48 |  |
| rev_xx11187 | Mo | 738 | y | pbe | cpu | run | -1415.86928412 | 17 | 8:14 |  |
| rev_xx11187 | Mo | 738 | y | tpss | cpu | run | -1417.27669761 | 19 | 10:50 |  |
| rev_xx11187 | Mo | 738 | y | b3lyp | cpu | run | -1417.11401543 | 16 | 8:31 |  |
| rev_xx11187 | Mo | 738 | y | pbe0 | cpu | run | -1415.85765249 | 16 | 8:19 |  |
| rev_xx11187 | Mo | 738 | y | m06-2x | cpu | run | -1416.55966194 | 15 | 9:22 |  |
| rev_xx11183 | Cr | 787 | - | svwn | cpu | run | -2023.42236444 | 26 | 15:05 |  |
| rev_xx11183 | Cr | 787 | - | pbe | cpu | run | -2032.58392096 | 26 | 15:41 |  |
| rev_xx11183 | Cr | 787 | - | tpss | cpu | run | -2034.18959849 | 23 | 16:09 |  |
| rev_xx11183 | Cr | 787 | - | b3lyp | cpu | run | -2033.93950340 | 18 | 11:54 |  |
| rev_xx11183 | Cr | 787 | - | pbe0 | cpu | run | -2032.56860859 | 18 | 11:57 |  |
| rev_xx11183 | Cr | 787 | - | m06-2x | cpu | run | -2033.42431831 | 19 | 14:29 |  |
| rev_xx11138 | Cr | 842 | - | svwn | cpu | run | -2067.29835772 | 24 | 16:00 |  |
| rev_xx11138 | Cr | 842 | - | pbe | cpu | run | -2076.80732001 | 31 | 21:43 |  |
| rev_xx11138 | Cr | 842 | - | tpss | cpu | run | -2078.49269012 | 26 | 21:05 |  |
| rev_xx11138 | Cr | 842 | - | b3lyp | cpu | run | -2078.24231473 | 18 | 13:52 |  |
| rev_xx11138 | Cr | 842 | - | pbe0 | cpu | run | -2076.80468969 | 18 | 14:00 |  |
| rev_xx11138 | Cr | 842 | - | m06-2x | cpu | run | -2077.69835857 | 20 | 17:23 |  |
| rev_xx11146 | Mo | 872 | y | svwn | cpu | run | -7044.58218963 | 100 | 1:30:34 | **NC** |
| rev_xx11146 | Mo | 872 | y | pbe | cpu | run | -7059.24029098 | 100 | 1:35:44 | **NC** |
| rev_xx11146 | Mo | 872 | y | tpss | cpu | run | -7061.32745744 | 100 | 1:49:06 | **NC** |
| rev_xx11146 | Mo | 872 | y | b3lyp | cpu | run | -7061.47755005 | 20 | 19:21 |  |
| rev_xx11146 | Mo | 872 | y | pbe0 | cpu | run | -7059.61174701 | 16 | 16:31 |  |
| rev_xx11146 | Mo | 872 | y | m06-2x | cpu | run | -7060.96914442 | 14 | 17:41 |  |
| rev_xx11172 | Mo | 921 | y | svwn | cpu | run | -1060.63949221 | 18 | 19:24 |  |
| rev_xx11172 | Mo | 921 | y | pbe | cpu | run | -1068.25320844 | 18 | 20:42 |  |
| rev_xx11172 | Mo | 921 | y | tpss | cpu | run | -1069.67544621 | 18 | 23:07 |  |
| rev_xx11172 | Mo | 921 | y | b3lyp | cpu | run | -1069.50396379 | 15 | 20:22 |  |
| rev_xx11172 | Mo | 921 | y | pbe0 | cpu | run | -1068.29289808 | 16 | 21:04 |  |
| rev_xx11172 | Mo | 921 | y | m06-2x | cpu | run | -1068.92770370 | 17 | 24:31 |  |
| rev_xx11141 | W | 977 | y | svwn | cpu | run | -3964.20213302 | 19 | 17:34 |  |
| rev_xx11141 | W | 977 | y | pbe | cpu | run | -3976.58410752 | 18 | 18:05 |  |
| rev_xx11141 | W | 977 | y | tpss | cpu | run | -3978.55309641 | 18 | 20:32 |  |
| rev_xx11141 | W | 977 | y | b3lyp | cpu | run | -3978.44802972 | 16 | 17:58 |  |
| rev_xx11141 | W | 977 | y | pbe0 | cpu | run | -3976.66675208 | 14 | 16:25 |  |
| rev_xx11141 | W | 977 | y | m06-2x | cpu | run | -3977.81184275 | 14 | 18:19 |  |

### shard s6of6

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11128 | Mo | 645 | y | svwn | cpu | already_recorded | -1265.93346751 | 21 | 7:04 |  |
| rev_xx11128 | Mo | 645 | y | pbe | cpu | already_recorded | -1272.70183920 | 21 | 7:24 |  |
| rev_xx11128 | Mo | 645 | y | tpss | cpu | already_recorded | -1273.89433635 | 21 | 8:57 |  |
| rev_xx11128 | Mo | 645 | y | b3lyp | cpu | already_recorded | -1273.75372576 | 18 | 7:04 |  |
| rev_xx11128 | Mo | 645 | y | pbe0 | cpu | already_recorded | -1272.70261472 | 17 | 6:45 |  |
| rev_xx11128 | Mo | 645 | y | m06-2x | cpu | already_recorded | -1273.27069694 | 18 | 8:23 |  |
| rev_xx11178 | W | 757 | y | svwn | cpu | run | -1537.97868202 | 16 | 7:30 |  |
| rev_xx11178 | W | 757 | y | pbe | cpu | run | -1546.67374128 | 16 | 7:48 |  |
| rev_xx11178 | W | 757 | y | tpss | cpu | run | -1548.21446055 | 16 | 9:38 |  |
| rev_xx11178 | W | 757 | y | b3lyp | cpu | run | -1548.03485244 | 14 | 7:40 |  |
| rev_xx11178 | W | 757 | y | pbe0 | cpu | run | -1546.64917084 | 13 | 7:15 |  |
| rev_xx11178 | W | 757 | y | m06-2x | cpu | run | -1547.43855443 | 14 | 9:14 |  |
| rev_xx11196 | W | 800 | y | svwn | cpu | run | -1062.62964713 | 18 | 11:56 |  |
| rev_xx11196 | W | 800 | y | pbe | cpu | run | -1070.03050468 | 18 | 12:24 |  |
| rev_xx11196 | W | 800 | y | tpss | cpu | run | -1071.36705392 | 18 | 14:30 |  |
| rev_xx11196 | W | 800 | y | b3lyp | cpu | run | -1071.16650967 | 16 | 12:13 |  |
| rev_xx11196 | W | 800 | y | pbe0 | cpu | run | -1069.98777387 | 16 | 12:02 |  |
| rev_xx11196 | W | 800 | y | m06-2x | cpu | run | -1070.62793563 | 16 | 14:03 |  |
| rev_xx11110 | Mo | 843 | y | svwn | cpu | run | -1114.55899219 | 20 | 16:13 |  |
| rev_xx11110 | Mo | 843 | y | pbe | cpu | run | -1122.27654771 | 22 | 18:23 |  |
| rev_xx11110 | Mo | 843 | y | tpss | cpu | run | -1123.68105118 | 20 | 19:34 |  |
| rev_xx11110 | Mo | 843 | y | b3lyp | cpu | run | -1123.50216889 | 17 | 16:33 |  |
| rev_xx11110 | Mo | 843 | y | pbe0 | cpu | run | -1122.26854531 | 17 | 16:32 |  |
| rev_xx11110 | Mo | 843 | y | m06-2x | cpu | run | -1122.94238765 | 17 | 18:37 |  |
| rev_xx11101 | Cr | 879 | - | svwn | cpu | run | -2290.19319017 | 24 | 20:42 |  |
| rev_xx11101 | Cr | 879 | - | pbe | cpu | run | -2300.68675954 | 24 | 23:26 |  |
| rev_xx11101 | Cr | 879 | - | tpss | cpu | run | -2302.55384393 | 35 | 37:22 |  |
| rev_xx11101 | Cr | 879 | - | b3lyp | cpu | run | -2302.29463698 | 20 | 20:32 |  |
| rev_xx11101 | Cr | 879 | - | pbe0 | cpu | run | -2300.68610809 | 21 | 21:36 |  |
| rev_xx11101 | Cr | 879 | - | m06-2x | cpu | run | -2301.70992789 | 22 | 24:00 |  |
| rev_xx11111 | Cr | 927 | - | svwn | cpu | run | -4301.37680770 | 25 | 24:13 |  |
| rev_xx11111 | Cr | 927 | - | pbe | cpu | run | -4313.95926025 | 52 | 56:53 |  |
| rev_xx11111 | Cr | 927 | - | tpss | cpu | run | -4315.96037425 | 24 | 27:43 |  |
| rev_xx11111 | Cr | 927 | - | b3lyp | cpu | run | -4315.78779292 | 18 | 20:26 |  |
| rev_xx11111 | Cr | 927 | - | pbe0 | cpu | run | -4314.03415138 | 18 | 20:26 |  |
| rev_xx11111 | Cr | 927 | - | m06-2x | cpu | run | -4315.22461028 | 19 | 23:40 |  |
| rev_xx11117 | Mo | 979 | y | svwn | cpu | run | -1332.41800800 | 18 | 21:23 |  |
| rev_xx11117 | Mo | 979 | y | pbe | cpu | run | -1341.59095435 | 18 | 22:39 |  |
| rev_xx11117 | Mo | 979 | y | tpss | cpu | run | -1343.26926823 | 18 | 24:39 |  |
| rev_xx11117 | Mo | 979 | y | b3lyp | cpu | run | -1343.03976848 | 16 | 22:50 |  |
| rev_xx11117 | Mo | 979 | y | pbe0 | cpu | run | -1341.57716805 | 15 | 21:50 |  |
| rev_xx11117 | Mo | 979 | y | m06-2x | cpu | run | -1342.42746990 | 16 | 24:52 |  |

