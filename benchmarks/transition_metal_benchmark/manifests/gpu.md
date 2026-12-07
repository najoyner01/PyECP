# Manifest — shard group `gpu`

## What this group runs

| setting | value |
|---|---|
| basis | `def2-tzvp` on every atom, def2-ECP where the set defines one |
| functionals | svwn, pbe, tpss, b3lyp, pbe0, m06-2x |
| devices | gpu |
| method | RKS, direct SCF |
| grid | (75, 302) |
| conv_tol | 1e-09 |
| max_cycle | 100 |
| CPU threads | 16 |
| CPU leg skipped above | 1000 AO |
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
- hostname: `nid001780`

## Shards

| shard | systems | AO range | run | recorded | over cap | est. wall | results file | slurm |
|---|---|---|---|---|---|---|---|---|
| s1of4 | 28 | 367–2483 | 156 | 12 | 0 | 11.7 h | `results_microsoft_gpu_s1of4.jsonl` | 59714600_1 |
| s2of4 | 28 | 539–2767 | 20 | 148 | 0 | 4.9 h | `results_microsoft_gpu_s2of4.jsonl` | 60046507_2 |
| s3of4 | 27 | 608–2427 | 150 | 12 | 0 | 11.0 h | `results_microsoft_gpu_s3of4.jsonl` | 60046548_3 |
| s4of4 | 27 | 639–2480 | 156 | 6 | 0 | 11.4 h | `results_microsoft_gpu_s4of4.jsonl` | 60046548_4 |

Estimates use the per-cycle model `{'gpu/pure': [0.03517, 0.56], 'gpu/hybrid': [2.064e-06, 2.25], 'cpu/pure': [9.689e-08, 2.98], 'cpu/hybrid': [9.128e-08, 3.01]}` at 20 cycles (job 59601963, 367-692 AO, converged runs; LOWER BOUND above 692 AO).

## Every point, by shard

Status is what the manifest planned. Where a result exists in the shard's output file, the measured energy, cycles and wall are shown; `NC` marks a run that hit max_cycle. A row with a plan but no result has not run yet (or the shard was killed before reaching it).

### shard s1of4

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11161 | Mo | 367 | y | svwn | gpu | already_recorded | -597.76419363 | 15 | 0:14 |  |
| rev_xx11161 | Mo | 367 | y | pbe | gpu | already_recorded | -601.38141061 | 15 | 0:14 |  |
| rev_xx11161 | Mo | 367 | y | tpss | gpu | already_recorded | -602.01348031 | 14 | 0:14 |  |
| rev_xx11161 | Mo | 367 | y | b3lyp | gpu | already_recorded | -601.94483959 | 13 | 0:16 |  |
| rev_xx11161 | Mo | 367 | y | pbe0 | gpu | already_recorded | -601.32172509 | 13 | 0:16 |  |
| rev_xx11161 | Mo | 367 | y | m06-2x | gpu | already_recorded | -601.57387682 | 14 | 0:17 |  |
| rev_xx11105 | Mo | 645 | y | svwn | gpu | already_recorded | -919.42543689 | 21 | 0:26 |  |
| rev_xx11105 | Mo | 645 | y | pbe | gpu | already_recorded | -925.49927457 | 21 | 0:26 |  |
| rev_xx11105 | Mo | 645 | y | tpss | gpu | already_recorded | -926.59680343 | 21 | 0:28 |  |
| rev_xx11105 | Mo | 645 | y | b3lyp | gpu | already_recorded | -926.45627216 | 17 | 0:52 |  |
| rev_xx11105 | Mo | 645 | y | pbe0 | gpu | already_recorded | -925.45713648 | 17 | 0:51 |  |
| rev_xx11105 | Mo | 645 | y | m06-2x | gpu | already_recorded | -925.95305956 | 16 | 0:50 |  |
| rev_xx11175 | W | 732 | y | svwn | gpu | run | -1389.58862463 | 22 | 0:28 |  |
| rev_xx11175 | W | 732 | y | pbe | gpu | run | -1397.46046573 | 21 | 0:28 |  |
| rev_xx11175 | W | 732 | y | tpss | gpu | run | -1398.84927506 | 20 | 0:28 |  |
| rev_xx11175 | W | 732 | y | b3lyp | gpu | run | -1398.67750490 | 16 | 1:22 |  |
| rev_xx11175 | W | 732 | y | pbe0 | gpu | run | -1397.43446156 | 16 | 1:22 |  |
| rev_xx11175 | W | 732 | y | m06-2x | gpu | run | -1398.12468951 | 16 | 1:21 |  |
| rev_xx11103 | Mo | 763 | y | svwn | gpu | run | -1429.11359947 | 18 | 0:24 |  |
| rev_xx11103 | Mo | 763 | y | pbe | gpu | run | -1437.41603080 | 18 | 0:25 |  |
| rev_xx11103 | Mo | 763 | y | tpss | gpu | run | -1438.88547938 | 18 | 0:26 |  |
| rev_xx11103 | Mo | 763 | y | b3lyp | gpu | run | -1438.72219031 | 14 | 1:16 |  |
| rev_xx11103 | Mo | 763 | y | pbe0 | gpu | run | -1437.39804203 | 14 | 1:15 |  |
| rev_xx11103 | Mo | 763 | y | m06-2x | gpu | run | -1438.13887806 | 14 | 1:16 |  |
| rev_xx11183 | Cr | 787 | - | svwn | gpu | run | -2023.42236444 | 26 | 0:39 |  |
| rev_xx11183 | Cr | 787 | - | pbe | gpu | run | -2032.58392096 | 25 | 0:38 |  |
| rev_xx11183 | Cr | 787 | - | tpss | gpu | run | -2034.18959849 | 22 | 0:35 |  |
| rev_xx11183 | Cr | 787 | - | b3lyp | gpu | run | -2033.93950340 | 18 | 2:07 |  |
| rev_xx11183 | Cr | 787 | - | pbe0 | gpu | run | -2032.56860859 | 18 | 2:07 |  |
| rev_xx11183 | Cr | 787 | - | m06-2x | gpu | run | -2033.42431831 | 20 | 2:21 |  |
| rev_xx11134 | Mo | 824 | y | svwn | gpu | run | -1110.78685089 | 20 | 0:30 |  |
| rev_xx11134 | Mo | 824 | y | pbe | gpu | run | -1118.37676177 | 22 | 0:33 |  |
| rev_xx11134 | Mo | 824 | y | tpss | gpu | run | -1119.75976151 | 21 | 0:34 |  |
| rev_xx11134 | Mo | 824 | y | b3lyp | gpu | run | -1119.60024474 | 16 | 1:10 |  |
| rev_xx11134 | Mo | 824 | y | pbe0 | gpu | run | -1118.36012319 | 16 | 1:09 |  |
| rev_xx11134 | Mo | 824 | y | m06-2x | gpu | run | -1119.02305236 | 15 | 1:06 |  |
| rev_xx11156 | W | 847 | y | svwn | gpu | run | -2042.38991301 | 18 | 0:27 |  |
| rev_xx11156 | W | 847 | y | pbe | gpu | run | -2052.12001214 | 18 | 0:28 |  |
| rev_xx11156 | W | 847 | y | tpss | gpu | run | -2053.83954017 | 18 | 0:30 |  |
| rev_xx11156 | W | 847 | y | b3lyp | gpu | run | -2053.66985142 | 15 | 1:41 |  |
| rev_xx11156 | W | 847 | y | pbe0 | gpu | run | -2052.20905047 | 15 | 1:41 |  |
| rev_xx11156 | W | 847 | y | m06-2x | gpu | run | -2053.07047618 | 14 | 1:37 |  |
| rev_xx11146 | Mo | 872 | y | svwn | gpu | run | -7044.58132843 | 100 | 2:40 | **NC** |
| rev_xx11146 | Mo | 872 | y | pbe | gpu | run | -7059.24039419 | 100 | 2:45 | **NC** |
| rev_xx11146 | Mo | 872 | y | tpss | gpu | run | -7061.32717787 | 100 | 3:00 | **NC** |
| rev_xx11146 | Mo | 872 | y | b3lyp | gpu | run | -7061.47755005 | 20 | 3:54 |  |
| rev_xx11146 | Mo | 872 | y | pbe0 | gpu | run | -7059.61174700 | 16 | 3:12 |  |
| rev_xx11146 | Mo | 872 | y | m06-2x | gpu | run | -7060.96914442 | 14 | 2:55 |  |
| rev_xx11139 | Mo | 902 | y | svwn | gpu | run | -1970.17789133 | 17 | 0:29 |  |
| rev_xx11139 | Mo | 902 | y | pbe | gpu | run | -1980.01080825 | 17 | 0:30 |  |
| rev_xx11139 | Mo | 902 | y | tpss | gpu | run | -1981.77139599 | 17 | 0:33 |  |
| rev_xx11139 | Mo | 902 | y | b3lyp | gpu | run | -1981.60652607 | 15 | 1:54 |  |
| rev_xx11139 | Mo | 902 | y | pbe0 | gpu | run | -1980.12845591 | 15 | 1:53 |  |
| rev_xx11139 | Mo | 902 | y | m06-2x | gpu | run | -1980.97739538 | 14 | 1:49 |  |
| rev_xx11131 | Mo | 939 | y | svwn | gpu | run | -2192.06050255 | 18 | 0:31 |  |
| rev_xx11131 | Mo | 939 | y | pbe | gpu | run | -2202.91903515 | 17 | 0:30 |  |
| rev_xx11131 | Mo | 939 | y | tpss | gpu | run | -2204.86478686 | 17 | 0:33 |  |
| rev_xx11131 | Mo | 939 | y | b3lyp | gpu | run | -2204.70817045 | 14 | 1:45 |  |
| rev_xx11131 | Mo | 939 | y | pbe0 | gpu | run | -2203.03403459 | 14 | 1:44 |  |
| rev_xx11131 | Mo | 939 | y | m06-2x | gpu | run | -2204.00383807 | 14 | 1:46 |  |
| rev_xx11141 | W | 977 | y | svwn | gpu | run | -3964.20213302 | 18 | 0:32 |  |
| rev_xx11141 | W | 977 | y | pbe | gpu | run | -3976.58410752 | 18 | 0:33 |  |
| rev_xx11141 | W | 977 | y | tpss | gpu | run | -3978.55309641 | 17 | 0:33 |  |
| rev_xx11141 | W | 977 | y | b3lyp | gpu | run | -3978.44802972 | 16 | 3:40 |  |
| rev_xx11141 | W | 977 | y | pbe0 | gpu | run | -3976.66675208 | 16 | 3:39 |  |
| rev_xx11141 | W | 977 | y | m06-2x | gpu | run | -3977.81184275 | 15 | 3:28 |  |
| rev_xx11112 | Cr | 983 | - | svwn | gpu | run | -2451.95630928 | 32 | 1:05 |  |
| rev_xx11112 | Cr | 983 | - | pbe | gpu | run | -2463.17811333 | 26 | 0:53 |  |
| rev_xx11112 | Cr | 983 | - | tpss | gpu | run | -2465.17903930 | 64 | 2:26 |  |
| rev_xx11112 | Cr | 983 | - | b3lyp | gpu | run | -2464.90722811 | 19 | 4:03 |  |
| rev_xx11112 | Cr | 983 | - | pbe0 | gpu | run | -2463.21777104 | 19 | 4:04 |  |
| rev_xx11112 | Cr | 983 | - | m06-2x | gpu | run | -2464.27634209 | 19 | 4:07 |  |
| rev_xx11149 | Cr | 1036 | - | svwn | gpu | run | -2074.28084447 | 49 | 1:44 |  |
| rev_xx11149 | Cr | 1036 | - | pbe | gpu | run | -2084.24524409 | 53 | 1:59 |  |
| rev_xx11149 | Cr | 1036 | - | tpss | gpu | run | -2086.07545306 | 20 | 0:46 |  |
| rev_xx11149 | Cr | 1036 | - | b3lyp | gpu | run | -2085.82735934 | 26 | 4:37 |  |
| rev_xx11149 | Cr | 1036 | - | pbe0 | gpu | run | -2084.30664738 | 25 | 4:25 |  |
| rev_xx11149 | Cr | 1036 | - | m06-2x | gpu | run | -2085.19608445 | 21 | 3:35 |  |
| rev_xx11176 | Mo | 1065 | y | svwn | gpu | run | -1373.72358221 | 21 | 0:40 |  |
| rev_xx11176 | Mo | 1065 | y | pbe | gpu | run | -1383.41553999 | 21 | 0:41 |  |
| rev_xx11176 | Mo | 1065 | y | tpss | gpu | run | -1385.19184556 | 19 | 0:41 |  |
| rev_xx11176 | Mo | 1065 | y | b3lyp | gpu | run | -1384.97307836 | 17 | 1:48 |  |
| rev_xx11176 | Mo | 1065 | y | pbe0 | gpu | run | -1383.42093579 | 18 | 1:53 |  |
| rev_xx11176 | Mo | 1065 | y | m06-2x | gpu | run | -1384.28589123 | 18 | 1:56 |  |
| rev_xx11162 | Mo | 1114 | y | svwn | gpu | run | -2414.85954687 | 34 | 1:19 |  |
| rev_xx11162 | Mo | 1114 | y | pbe | gpu | run | -2427.19629344 | 23 | 0:53 |  |
| rev_xx11162 | Mo | 1114 | y | tpss | gpu | run | -2429.37627956 | 30 | 1:17 |  |
| rev_xx11162 | Mo | 1114 | y | b3lyp | gpu | run | -2429.14563430 | 20 | 3:31 |  |
| rev_xx11162 | Mo | 1114 | y | pbe0 | gpu | run | -2427.29455750 | 18 | 3:09 |  |
| rev_xx11162 | Mo | 1114 | y | m06-2x | gpu | run | -2428.43705719 | 18 | 3:07 |  |
| rev_xx11106 | W | 1197 | y | svwn | gpu | run | -4328.62488237 | 22 | 0:52 |  |
| rev_xx11106 | W | 1197 | y | pbe | gpu | run | -4343.17418573 | 21 | 0:52 |  |
| rev_xx11106 | W | 1197 | y | tpss | gpu | run | -4345.57559429 | 20 | 0:54 |  |
| rev_xx11106 | W | 1197 | y | b3lyp | gpu | run | -4345.44316383 | 18 | 5:12 |  |
| rev_xx11106 | W | 1197 | y | pbe0 | gpu | run | -4343.36830024 | 17 | 4:56 |  |
| rev_xx11106 | W | 1197 | y | m06-2x | gpu | run | -4344.69972208 | 18 | 5:15 |  |
| rev_xx11140 | W | 1245 | y | svwn | gpu | run | -1961.58418233 | 18 | 0:51 |  |
| rev_xx11140 | W | 1245 | y | pbe | gpu | run | -1974.06064144 | 18 | 0:52 |  |
| rev_xx11140 | W | 1245 | y | tpss | gpu | run | -1976.32264418 | 16 | 0:51 |  |
| rev_xx11140 | W | 1245 | y | b3lyp | gpu | run | -1976.03284892 | 14 | 3:18 |  |
| rev_xx11140 | W | 1245 | y | pbe0 | gpu | run | -1974.08435699 | 14 | 3:16 |  |
| rev_xx11140 | W | 1245 | y | m06-2x | gpu | run | -1975.26916815 | 14 | 3:18 |  |
| rev_xx1116 | Y | 1341 | y | svwn | gpu | run | -1736.98356054 | 26 | 1:32 |  |
| rev_xx1116 | Y | 1341 | y | pbe | gpu | run | -1748.71440639 | 25 | 1:29 |  |
| rev_xx1116 | Y | 1341 | y | tpss | gpu | run | -1750.91833680 | 22 | 1:26 |  |
| rev_xx1116 | Y | 1341 | y | b3lyp | gpu | run | -1750.68595168 | 21 | 5:37 |  |
| rev_xx1116 | Y | 1341 | y | pbe0 | gpu | run | -1748.87771253 | 30 | 8:26 |  |
| rev_xx1116 | Y | 1341 | y | m06-2x | gpu | run | -1750.00413669 | 19 | 5:05 |  |
| rev_xx11182 | W | 1385 | y | svwn | gpu | run | -2053.56137906 | 27 | 1:44 |  |
| rev_xx11182 | W | 1385 | y | pbe | gpu | run | -2065.00995262 | 27 | 1:46 |  |
| rev_xx11182 | W | 1385 | y | tpss | gpu | run | -2066.82462647 | 26 | 1:50 |  |
| rev_xx11182 | W | 1385 | y | b3lyp | gpu | run | -2066.98190550 | 24 | 8:06 |  |
| rev_xx11182 | W | 1385 | y | pbe0 | gpu | run | -2065.14420562 | 23 | 7:52 |  |
| rev_xx11182 | W | 1385 | y | m06-2x | gpu | run | -2065.95100643 | 23 | 7:26 |  |
| rev_xx11155 | Mo | 1482 | y | svwn | gpu | run | -1784.73911147 | 21 | 1:12 |  |
| rev_xx11155 | Mo | 1482 | y | pbe | gpu | run | -1797.48941749 | 21 | 1:13 |  |
| rev_xx11155 | Mo | 1482 | y | tpss | gpu | run | -1799.89692890 | 21 | 1:20 |  |
| rev_xx11155 | Mo | 1482 | y | b3lyp | gpu | run | -1799.63856767 | 18 | 3:51 |  |
| rev_xx11155 | Mo | 1482 | y | pbe0 | gpu | run | -1797.57908795 | 17 | 3:40 |  |
| rev_xx11155 | Mo | 1482 | y | m06-2x | gpu | run | -1798.75785723 | 15 | 3:17 |  |
| rev_xx11113 | W | 1530 | y | svwn | gpu | run | -3581.17438457 | 16 | 1:03 |  |
| rev_xx11113 | W | 1530 | y | pbe | gpu | run | -3598.04534253 | 16 | 1:05 |  |
| rev_xx11113 | W | 1530 | y | tpss | gpu | run | -3601.08274729 | 15 | 1:07 |  |
| rev_xx11113 | W | 1530 | y | b3lyp | gpu | run | -3600.81303368 | 14 | 4:24 |  |
| rev_xx11113 | W | 1530 | y | pbe0 | gpu | run | -3598.36643863 | 14 | 4:22 |  |
| rev_xx11113 | W | 1530 | y | m06-2x | gpu | run | -3599.94542997 | 16 | 4:56 |  |
| rev_xx11127 | Mo | 1569 | y | svwn | gpu | run | -2211.55002351 | 23 | 1:41 |  |
| rev_xx11127 | Mo | 1569 | y | pbe | gpu | run | -2225.99888912 | 21 | 1:38 |  |
| rev_xx11127 | Mo | 1569 | y | tpss | gpu | run | -2228.69260522 | 21 | 1:42 |  |
| rev_xx11127 | Mo | 1569 | y | b3lyp | gpu | run | -2228.38113908 | 21 | 6:45 |  |
| rev_xx11127 | Mo | 1569 | y | pbe0 | gpu | run | -2226.10022054 | 20 | 6:31 |  |
| rev_xx11127 | Mo | 1569 | y | m06-2x | gpu | run | -2227.47869676 | 20 | 6:34 |  |
| rev_xx11108 | W | 1694 | y | svwn | gpu | run | -2742.04963903 | 19 | 1:39 |  |
| rev_xx11108 | W | 1694 | y | pbe | gpu | run | -2758.30348571 | 19 | 1:41 |  |
| rev_xx11108 | W | 1694 | y | tpss | gpu | run | -2761.27719792 | 18 | 1:43 |  |
| rev_xx11108 | W | 1694 | y | b3lyp | gpu | run | -2760.95311715 | 15 | 6:11 |  |
| rev_xx11108 | W | 1694 | y | pbe0 | gpu | run | -2758.48763467 | 15 | 6:05 |  |
| rev_xx11108 | W | 1694 | y | m06-2x | gpu | run | -2760.06691051 | 15 | 6:09 |  |
| dipt2 | Pt | 1798 | y | svwn | gpu | run | -2284.35485917 | 28 | 3:14 |  |
| dipt2 | Pt | 1798 | y | pbe | gpu | run | -2300.22585780 | 24 | 2:51 |  |
| dipt2 | Pt | 1798 | y | tpss | gpu | run | -2303.00393742 | 23 | 2:53 |  |
| dipt2 | Pt | 1798 | y | b3lyp | gpu | run | -2302.71741954 | 21 | 10:25 |  |
| dipt2 | Pt | 1798 | y | pbe0 | gpu | run | -2300.23402247 | 21 | 10:30 |  |
| dipt2 | Pt | 1798 | y | m06-2x | gpu | run | -2301.62091557 | 20 | 9:51 |  |
| rev_xx11179 | W | 1952 | y | svwn | gpu | run | -3075.22678693 | 20 | 2:10 |  |
| rev_xx11179 | W | 1952 | y | pbe | gpu | run | -3093.77128278 | 19 | 2:06 |  |
| rev_xx11179 | W | 1952 | y | tpss | gpu | run | -3097.17942467 | 19 | 2:12 |  |
| rev_xx11179 | W | 1952 | y | b3lyp | gpu | run | -3096.78756801 | 15 | 7:33 |  |
| rev_xx11179 | W | 1952 | y | pbe0 | gpu | run | -3093.95273450 | 16 | 7:46 |  |
| rev_xx11179 | W | 1952 | y | m06-2x | gpu | run | -3095.72566960 | 18 | 8:41 |  |
| rev_xx1112 | Y | 2022 | y | svwn | gpu | run | -2824.90712706 | 22 | 3:03 |  |
| rev_xx1112 | Y | 2022 | y | pbe | gpu | run | -2842.78314798 | 23 | 3:15 |  |
| rev_xx1112 | Y | 2022 | y | tpss | gpu | run | -2846.18432825 | 22 | 3:21 |  |
| rev_xx1112 | Y | 2022 | y | b3lyp | gpu | run | -2845.88821059 | 20 | 12:27 |  |
| rev_xx1112 | Y | 2022 | y | pbe0 | gpu | run | -2843.13439099 | 20 | 12:28 |  |
| rev_xx1112 | Y | 2022 | y | m06-2x | gpu | run | -2844.86223381 | 20 | 12:26 |  |
| rev_xx1115 | Y | 2272 | y | svwn | gpu | run | -3690.26693052 | 24 | 4:08 |  |
| rev_xx1115 | Y | 2272 | y | pbe | gpu | run | -3711.40609917 | 21 | 3:48 |  |
| rev_xx1115 | Y | 2272 | y | tpss | gpu | run | -3715.42950601 | 22 | 4:12 |  |
| rev_xx1115 | Y | 2272 | y | b3lyp | gpu | run | -3715.12672431 | 29 | 22:52 |  |
| rev_xx1115 | Y | 2272 | y | pbe0 | gpu | run | -3711.89147114 | 25 | 19:34 |  |
| rev_xx1115 | Y | 2272 | y | m06-2x | gpu | run | -3713.97587003 | 15 | 11:05 |  |
| Sc2SC76 | Sc | 2483 | - | svwn | gpu | run | -4786.21197550 | 33 | 16:53 |  |
| Sc2SC76 | Sc | 2483 | - | pbe | gpu | run | -4812.81439673 | 79 | 47:22 |  |
| Sc2SC76 | Sc | 2483 | - | tpss | gpu | run | -3519.18727881 | 100 | 1:16:34 | **NC** |
| Sc2SC76 | Sc | 2483 | - | b3lyp | gpu | run | -4816.70631615 | 35 | 1:31:20 |  |
| Sc2SC76 | Sc | 2483 | - | pbe0 | gpu | run | -4813.04394985 | 34 | 1:26:59 |  |
| Sc2SC76 | Sc | 2483 | - | m06-2x | gpu | run | -4815.81541961 | 22 | 52:10 |  |

### shard s2of4

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11158 | W | 539 | y | svwn | gpu | already_recorded | -1593.27277417 | 16 | 0:19 |  |
| rev_xx11158 | W | 539 | y | pbe | gpu | already_recorded | -1600.11236652 | 16 | 0:18 |  |
| rev_xx11158 | W | 539 | y | tpss | gpu | already_recorded | -1601.30333702 | 16 | 0:20 |  |
| rev_xx11158 | W | 539 | y | b3lyp | gpu | already_recorded | -1601.20144386 | 14 | 0:54 |  |
| rev_xx11158 | W | 539 | y | pbe0 | gpu | already_recorded | -1600.14470842 | 13 | 0:51 |  |
| rev_xx11158 | W | 539 | y | m06-2x | gpu | already_recorded | -1600.75561849 | 14 | 0:55 |  |
| rev_xx11128 | Mo | 645 | y | svwn | gpu | already_recorded | -1265.93346751 | 22 | 0:27 |  |
| rev_xx11128 | Mo | 645 | y | pbe | gpu | already_recorded | -1272.70183920 | 22 | 0:28 |  |
| rev_xx11128 | Mo | 645 | y | tpss | gpu | already_recorded | -1273.89433635 | 21 | 0:28 |  |
| rev_xx11128 | Mo | 645 | y | b3lyp | gpu | already_recorded | -1273.75372576 | 18 | 1:20 |  |
| rev_xx11128 | Mo | 645 | y | pbe0 | gpu | already_recorded | -1272.70261472 | 17 | 1:16 |  |
| rev_xx11128 | Mo | 645 | y | m06-2x | gpu | already_recorded | -1273.27069694 | 18 | 1:21 |  |
| rev_xx11164 | Mo | 738 | y | svwn | gpu | already_recorded | -1367.73793870 | 19 | 0:26 |  |
| rev_xx11164 | Mo | 738 | y | pbe | gpu | already_recorded | -1375.64188931 | 20 | 0:27 |  |
| rev_xx11164 | Mo | 738 | y | tpss | gpu | already_recorded | -1377.04358410 | 17 | 0:25 |  |
| rev_xx11164 | Mo | 738 | y | b3lyp | gpu | already_recorded | -1376.87445635 | 14 | 1:15 |  |
| rev_xx11164 | Mo | 738 | y | pbe0 | gpu | already_recorded | -1375.63364179 | 14 | 1:14 |  |
| rev_xx11164 | Mo | 738 | y | m06-2x | gpu | already_recorded | -1376.32534832 | 13 | 1:11 |  |
| Pd-P4 | Pd | 776 | y | svwn | gpu | already_recorded | -1962.85209413 | 16 | 0:21 |  |
| Pd-P4 | Pd | 776 | y | pbe | gpu | already_recorded | -1971.31717731 | 14 | 0:20 |  |
| Pd-P4 | Pd | 776 | y | tpss | gpu | already_recorded | -1972.78155373 | 14 | 0:22 |  |
| Pd-P4 | Pd | 776 | y | b3lyp | gpu | already_recorded | -1972.76499772 | 14 | 1:20 |  |
| Pd-P4 | Pd | 776 | y | pbe0 | gpu | already_recorded | -1971.50470996 | 13 | 1:15 |  |
| Pd-P4 | Pd | 776 | y | m06-2x | gpu | already_recorded | -1972.17148083 | 14 | 1:22 |  |
| rev_xx11196 | W | 800 | y | svwn | gpu | already_recorded | -1062.62964713 | 19 | 0:28 |  |
| rev_xx11196 | W | 800 | y | pbe | gpu | already_recorded | -1070.03050468 | 19 | 0:29 |  |
| rev_xx11196 | W | 800 | y | tpss | gpu | already_recorded | -1071.36705392 | 19 | 0:31 |  |
| rev_xx11196 | W | 800 | y | b3lyp | gpu | already_recorded | -1071.16650967 | 17 | 1:19 |  |
| rev_xx11196 | W | 800 | y | pbe0 | gpu | already_recorded | -1069.98777387 | 16 | 1:15 |  |
| rev_xx11196 | W | 800 | y | m06-2x | gpu | already_recorded | -1070.62793563 | 17 | 1:20 |  |
| rev_xx11133 | Cr | 828 | - | svwn | gpu | already_recorded | -2372.20955716 | 28 | 0:46 |  |
| rev_xx11133 | Cr | 828 | - | pbe | gpu | already_recorded | -2382.25958281 | 31 | 0:52 |  |
| rev_xx11133 | Cr | 828 | - | tpss | gpu | already_recorded | -2384.05626342 | 39 | 1:12 |  |
| rev_xx11133 | Cr | 828 | - | b3lyp | gpu | already_recorded | -2383.80755516 | 17 | 3:07 |  |
| rev_xx11133 | Cr | 828 | - | pbe0 | gpu | already_recorded | -2382.29565473 | 16 | 2:58 |  |
| rev_xx11133 | Cr | 828 | - | m06-2x | gpu | already_recorded | -2383.24811981 | 17 | 3:10 |  |
| rev_xx11184 | Mo | 850 | y | svwn | gpu | already_recorded | -5559.88480254 | 15 | 0:27 |  |
| rev_xx11184 | Mo | 850 | y | pbe | gpu | already_recorded | -5571.60840275 | 16 | 0:29 |  |
| rev_xx11184 | Mo | 850 | y | tpss | gpu | already_recorded | -5573.25354432 | 15 | 0:30 |  |
| rev_xx11184 | Mo | 850 | y | b3lyp | gpu | already_recorded | -5573.31901680 | 14 | 2:20 |  |
| rev_xx11184 | Mo | 850 | y | pbe0 | gpu | already_recorded | -5571.82711988 | 13 | 2:11 |  |
| rev_xx11184 | Mo | 850 | y | m06-2x | gpu | already_recorded | -5572.87735667 | 16 | 2:38 |  |
| rev_xx11101 | Cr | 879 | - | svwn | gpu | already_recorded | -2290.19319017 | 24 | 0:41 |  |
| rev_xx11101 | Cr | 879 | - | pbe | gpu | already_recorded | -2300.68675954 | 25 | 0:45 |  |
| rev_xx11101 | Cr | 879 | - | tpss | gpu | already_recorded | -2302.55384393 | 38 | 1:13 |  |
| rev_xx11101 | Cr | 879 | - | b3lyp | gpu | already_recorded | -2302.29463698 | 22 | 3:05 |  |
| rev_xx11101 | Cr | 879 | - | pbe0 | gpu | already_recorded | -2300.68610809 | 21 | 3:01 |  |
| rev_xx11101 | Cr | 879 | - | m06-2x | gpu | already_recorded | -2301.70992789 | 22 | 3:08 |  |
| rev_xx11126 | Cr | 909 | - | svwn | gpu | already_recorded | -2108.56591976 | 26 | 0:47 |  |
| rev_xx11126 | Cr | 909 | - | pbe | gpu | already_recorded | -2118.39915860 | 27 | 0:50 |  |
| rev_xx11126 | Cr | 909 | - | tpss | gpu | already_recorded | -2120.16539704 | 29 | 0:58 |  |
| rev_xx11126 | Cr | 909 | - | b3lyp | gpu | already_recorded | -2119.88748842 | 21 | 3:14 |  |
| rev_xx11126 | Cr | 909 | - | pbe0 | gpu | already_recorded | -2118.41387978 | 19 | 2:55 |  |
| rev_xx11126 | Cr | 909 | - | m06-2x | gpu | already_recorded | -2119.31549076 | 20 | 3:03 |  |
| rev_xx11192 | Mo | 959 | y | svwn | gpu | already_recorded | -1240.97027584 | 20 | 0:36 |  |
| rev_xx11192 | Mo | 959 | y | pbe | gpu | already_recorded | -1249.56244508 | 19 | 0:36 |  |
| rev_xx11192 | Mo | 959 | y | tpss | gpu | already_recorded | -1251.14062906 | 19 | 0:38 |  |
| rev_xx11192 | Mo | 959 | y | b3lyp | gpu | already_recorded | -1250.95061186 | 16 | 1:34 |  |
| rev_xx11192 | Mo | 959 | y | pbe0 | gpu | already_recorded | -1249.56677525 | 16 | 1:34 |  |
| rev_xx11192 | Mo | 959 | y | m06-2x | gpu | already_recorded | -1250.32964067 | 17 | 1:40 |  |
| rev_xx11117 | Mo | 979 | y | svwn | gpu | already_recorded | -1332.41800800 | 18 | 0:36 |  |
| rev_xx11117 | Mo | 979 | y | pbe | gpu | already_recorded | -1341.59095435 | 18 | 0:37 |  |
| rev_xx11117 | Mo | 979 | y | tpss | gpu | already_recorded | -1343.26926823 | 18 | 0:39 |  |
| rev_xx11117 | Mo | 979 | y | b3lyp | gpu | already_recorded | -1343.03976848 | 16 | 1:47 |  |
| rev_xx11117 | Mo | 979 | y | pbe0 | gpu | already_recorded | -1341.57716805 | 15 | 1:41 |  |
| rev_xx11117 | Mo | 979 | y | m06-2x | gpu | already_recorded | -1342.42746990 | 16 | 1:49 |  |
| rev_xx11109 | Mo | 992 | y | svwn | gpu | already_recorded | -3654.25552815 | 30 | 0:48 |  |
| rev_xx11109 | Mo | 992 | y | pbe | gpu | already_recorded | -3669.44278982 | 26 | 0:43 |  |
| rev_xx11109 | Mo | 992 | y | tpss | gpu | already_recorded | -3672.02248847 | 25 | 0:43 |  |
| rev_xx11109 | Mo | 992 | y | b3lyp | gpu | already_recorded | -3671.79720606 | 17 | 1:57 |  |
| rev_xx11109 | Mo | 992 | y | pbe0 | gpu | already_recorded | -3669.58487674 | 17 | 1:56 |  |
| rev_xx11109 | Mo | 992 | y | m06-2x | gpu | already_recorded | -3671.01647679 | 20 | 2:17 |  |
| rev_xx11123 | Mo | 1045 | y | svwn | gpu | already_recorded | -1285.82580908 | 21 | 0:41 |  |
| rev_xx11123 | Mo | 1045 | y | pbe | gpu | already_recorded | -1294.88683574 | 21 | 0:42 |  |
| rev_xx11123 | Mo | 1045 | y | tpss | gpu | already_recorded | -1296.56899729 | 18 | 0:40 |  |
| rev_xx11123 | Mo | 1045 | y | b3lyp | gpu | already_recorded | -1296.38233037 | 16 | 1:47 |  |
| rev_xx11123 | Mo | 1045 | y | pbe0 | gpu | already_recorded | -1294.92326638 | 17 | 1:52 |  |
| rev_xx11123 | Mo | 1045 | y | m06-2x | gpu | already_recorded | -1295.72266657 | 15 | 1:41 |  |
| rev_xx11132 | W | 1070 | y | svwn | gpu | already_recorded | -2143.98330942 | 17 | 0:34 |  |
| rev_xx11132 | W | 1070 | y | pbe | gpu | already_recorded | -2155.65959609 | 16 | 0:33 |  |
| rev_xx11132 | W | 1070 | y | tpss | gpu | already_recorded | -2157.76006180 | 16 | 0:36 |  |
| rev_xx11132 | W | 1070 | y | b3lyp | gpu | already_recorded | -2157.54380007 | 14 | 2:13 |  |
| rev_xx11132 | W | 1070 | y | pbe0 | gpu | already_recorded | -2155.73645904 | 14 | 2:12 |  |
| rev_xx11132 | W | 1070 | y | m06-2x | gpu | already_recorded | -2156.80874272 | 14 | 2:15 |  |
| FeBF4 | Fe | 1145 | - | svwn | gpu | already_recorded | -2646.14742771 | 100 | 5:10 | **NC** |
| FeBF4 | Fe | 1145 | - | pbe | gpu | already_recorded | -2658.57345508 | 100 | 5:07 | **NC** |
| FeBF4 | Fe | 1145 | - | tpss | gpu | already_recorded | -2660.86659043 | 100 | 5:28 | **NC** |
| FeBF4 | Fe | 1145 | - | b3lyp | gpu | already_recorded | -2660.61530949 | 65 | 15:47 |  |
| FeBF4 | Fe | 1145 | - | pbe0 | gpu | already_recorded | -2658.74879962 | 63 | 15:00 |  |
| FeBF4 | Fe | 1145 | - | m06-2x | gpu | already_recorded | -2659.81450904 | 100 | 21:16 | **NC** |
| rev_xx11107 | W | 1209 | y | svwn | gpu | already_recorded | -2184.95821204 | 21 | 0:53 |  |
| rev_xx11107 | W | 1209 | y | pbe | gpu | already_recorded | -2196.76163567 | 21 | 0:55 |  |
| rev_xx11107 | W | 1209 | y | tpss | gpu | already_recorded | -2198.92182204 | 21 | 1:00 |  |
| rev_xx11107 | W | 1209 | y | b3lyp | gpu | already_recorded | -2198.70427227 | 15 | 3:10 |  |
| rev_xx11107 | W | 1209 | y | pbe0 | gpu | already_recorded | -2196.92677984 | 15 | 3:08 |  |
| rev_xx11107 | W | 1209 | y | m06-2x | gpu | already_recorded | -2197.94721495 | 17 | 3:31 |  |
| rev_xx11114 | W | 1255 | y | svwn | gpu | already_recorded | -1811.27063585 | 21 | 1:04 |  |
| rev_xx11114 | W | 1255 | y | pbe | gpu | already_recorded | -1822.88452055 | 20 | 1:03 |  |
| rev_xx11114 | W | 1255 | y | tpss | gpu | already_recorded | -1825.02389741 | 20 | 1:07 |  |
| rev_xx11114 | W | 1255 | y | b3lyp | gpu | already_recorded | -1824.75217002 | 17 | 4:11 |  |
| rev_xx11114 | W | 1255 | y | pbe0 | gpu | already_recorded | -1822.95341725 | 15 | 3:42 |  |
| rev_xx11114 | W | 1255 | y | m06-2x | gpu | already_recorded | -1824.01949714 | 17 | 4:08 |  |
| rev_xx11170 | Mo | 1349 | y | svwn | gpu | already_recorded | -1985.02526044 | 23 | 1:16 |  |
| rev_xx11170 | Mo | 1349 | y | pbe | gpu | already_recorded | -1997.91129020 | 22 | 1:14 |  |
| rev_xx11170 | Mo | 1349 | y | tpss | gpu | already_recorded | -2000.27325783 | 20 | 1:13 |  |
| rev_xx11170 | Mo | 1349 | y | b3lyp | gpu | already_recorded | -1999.98910136 | 17 | 4:24 |  |
| rev_xx11170 | Mo | 1349 | y | pbe0 | gpu | already_recorded | -1997.97308484 | 17 | 4:22 |  |
| rev_xx11170 | Mo | 1349 | y | m06-2x | gpu | already_recorded | -1999.18053985 | 16 | 4:14 |  |
| diPt | Pt | 1414 | y | svwn | gpu | already_recorded | -2472.84779845 | 23 | 1:33 |  |
| diPt | Pt | 1414 | y | pbe | gpu | already_recorded | -2486.66311891 | 23 | 1:35 |  |
| diPt | Pt | 1414 | y | tpss | gpu | already_recorded | -2489.00782320 | 25 | 1:49 |  |
| diPt | Pt | 1414 | y | b3lyp | gpu | already_recorded | -2488.80729603 | 20 | 6:55 |  |
| diPt | Pt | 1414 | y | pbe0 | gpu | already_recorded | -2486.70581580 | 20 | 6:51 |  |
| diPt | Pt | 1414 | y | m06-2x | gpu | already_recorded | -2487.85182426 | 19 | 6:29 |  |
| rev_xx11142 | Mo | 1484 | y | svwn | gpu | already_recorded | -3030.82630089 | 20 | 1:17 |  |
| rev_xx11142 | Mo | 1484 | y | pbe | gpu | already_recorded | -3046.80617362 | 20 | 1:19 |  |
| rev_xx11142 | Mo | 1484 | y | tpss | gpu | already_recorded | -3049.66397378 | 19 | 1:20 |  |
| rev_xx11142 | Mo | 1484 | y | b3lyp | gpu | already_recorded | -3049.36209639 | 17 | 5:00 |  |
| rev_xx11142 | Mo | 1484 | y | pbe0 | gpu | already_recorded | -3046.99672035 | 16 | 4:46 |  |
| rev_xx11142 | Mo | 1484 | y | m06-2x | gpu | already_recorded | -3048.49867931 | 17 | 5:05 |  |
| rev_xx11171 | Cr | 1531 | - | svwn | gpu | already_recorded | -3119.57150572 | 28 | 1:49 |  |
| rev_xx11171 | Cr | 1531 | - | pbe | gpu | already_recorded | -3135.59893896 | 25 | 1:44 |  |
| rev_xx11171 | Cr | 1531 | - | tpss | gpu | already_recorded | -3138.53713113 | 25 | 1:54 |  |
| rev_xx11171 | Cr | 1531 | - | b3lyp | gpu | already_recorded | -3138.18172501 | 20 | 7:47 |  |
| rev_xx11171 | Cr | 1531 | - | pbe0 | gpu | already_recorded | -3135.71002053 | 21 | 8:07 |  |
| rev_xx11171 | Cr | 1531 | - | m06-2x | gpu | already_recorded | -3137.28089891 | 20 | 7:33 |  |
| rev_xx11173 | Mo | 1613 | y | svwn | gpu | already_recorded | -2738.02405624 | 19 | 1:25 |  |
| rev_xx11173 | Mo | 1613 | y | pbe | gpu | already_recorded | -2753.85933742 | 19 | 1:28 |  |
| rev_xx11173 | Mo | 1613 | y | tpss | gpu | already_recorded | -2756.75988260 | 18 | 1:30 |  |
| rev_xx11173 | Mo | 1613 | y | b3lyp | gpu | already_recorded | -2756.45991291 | 14 | 4:50 |  |
| rev_xx11173 | Mo | 1613 | y | pbe0 | gpu | already_recorded | -2754.02738467 | 15 | 5:01 |  |
| rev_xx11173 | Mo | 1613 | y | m06-2x | gpu | already_recorded | -2755.56390922 | 15 | 5:05 |  |
| rev_xx11116 | Mo | 1741 | y | svwn | gpu | already_recorded | -3224.38527139 | 22 | 1:44 |  |
| rev_xx11116 | Mo | 1741 | y | pbe | gpu | already_recorded | -3244.35701431 | 23 | 1:52 |  |
| rev_xx11116 | Mo | 1741 | y | tpss | gpu | already_recorded | -3248.00469388 | 23 | 1:56 |  |
| rev_xx11116 | Mo | 1741 | y | b3lyp | gpu | already_recorded | -3247.66844677 | 20 | 6:05 |  |
| rev_xx11116 | Mo | 1741 | y | pbe0 | gpu | already_recorded | -3244.37665438 | 17 | 5:12 |  |
| rev_xx11116 | Mo | 1741 | y | m06-2x | gpu | already_recorded | -3246.46161173 | 20 | 6:04 |  |
| rev_xx1110 | Y | 1867 | y | svwn | gpu | already_recorded | -2367.44286658 | 27 | 3:06 |  |
| rev_xx1110 | Y | 1867 | y | pbe | gpu | already_recorded | -2383.20726683 | 24 | 2:53 |  |
| rev_xx1110 | Y | 1867 | y | tpss | gpu | already_recorded | -2386.24572201 | 23 | 2:53 |  |
| rev_xx1110 | Y | 1867 | y | b3lyp | gpu | already_recorded | -2385.98874149 | 24 | 12:59 |  |
| rev_xx1110 | Y | 1867 | y | pbe0 | gpu | already_recorded | -2383.51916449 | 21 | 11:05 |  |
| rev_xx1110 | Y | 1867 | y | m06-2x | gpu | already_recorded | -2385.03063087 | 18 | 9:33 |  |
| rev_xx1114 | La | 1959 | y | svwn | gpu | already_recorded | -7009.56442452 | 20 | 2:25 |  |
| rev_xx1114 | La | 1959 | y | pbe | gpu | already_recorded | -7033.32820871 | 20 | 2:28 |  |
| rev_xx1114 | La | 1959 | y | tpss | gpu | already_recorded | -7037.22415120 | 20 | 2:35 |  |
| rev_xx1114 | La | 1959 | y | b3lyp | gpu | already_recorded | -7036.94491595 | 18 | 11:37 |  |
| rev_xx1114 | La | 1959 | y | pbe0 | gpu | run | -7033.50590320 | 17 | 10:47 |  |
| rev_xx1114 | La | 1959 | y | m06-2x | gpu | run | -7035.90413862 | 16 | 9:56 |  |
| rev_xx1111 | Y | 2055 | y | svwn | gpu | run | -2393.40812916 | 45 | 6:59 |  |
| rev_xx1111 | Y | 2055 | y | pbe | gpu | run | -2410.64259944 | 47 | 7:34 |  |
| rev_xx1111 | Y | 2055 | y | tpss | gpu | run | -2413.92999632 | 34 | 5:38 |  |
| rev_xx1111 | Y | 2055 | y | b3lyp | gpu | run | -2413.59679994 | 42 | 30:48 |  |
| rev_xx1111 | Y | 2055 | y | pbe0 | gpu | run | -2410.91653536 | 32 | 22:49 |  |
| rev_xx1111 | Y | 2055 | y | m06-2x | gpu | run | -2412.59046919 | 20 | 12:57 |  |
| rev_xx1117 | La | 2356 | y | svwn | gpu | run | -3525.89722679 | 20 | 3:30 |  |
| rev_xx1117 | La | 2356 | y | pbe | gpu | run | -3549.10413841 | 21 | 3:40 |  |
| rev_xx1117 | La | 2356 | y | tpss | gpu | run | -3553.44052092 | 20 | 3:41 |  |
| rev_xx1117 | La | 2356 | y | b3lyp | gpu | run | -3552.93036493 | 16 | 12:32 |  |
| rev_xx1117 | La | 2356 | y | pbe0 | gpu | run | -3549.27038662 | 15 | 11:46 |  |
| rev_xx1117 | La | 2356 | y | m06-2x | gpu | run | -3551.69821809 | 14 | 10:58 |  |
| rev_xx11160 | W | 2767 | y | svwn | gpu | run | -4820.90236490 | 21 | 5:47 |  |
| rev_xx11160 | W | 2767 | y | pbe | gpu | run | -4848.87844911 | 20 | 5:41 |  |
| rev_xx11160 | W | 2767 | y | tpss | gpu | run | -4854.00587002 | 20 | 5:55 |  |
| rev_xx11160 | W | 2767 | y | b3lyp | gpu | run | -4853.46242689 | 18 | 21:44 |  |
| rev_xx11160 | W | 2767 | y | pbe0 | gpu | run | -4849.24070831 | 17 | 20:54 |  |
| rev_xx11160 | W | 2767 | y | m06-2x | gpu | run | -4852.01905590 | 18 | 22:12 |  |

### shard s3of4

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11188 | Mo | 608 | y | svwn | gpu | already_recorded | -819.92539199 | 18 | 0:22 |  |
| rev_xx11188 | Mo | 608 | y | pbe | gpu | already_recorded | -825.47416842 | 17 | 0:21 |  |
| rev_xx11188 | Mo | 608 | y | tpss | gpu | already_recorded | -826.46895883 | 18 | 0:24 |  |
| rev_xx11188 | Mo | 608 | y | b3lyp | gpu | already_recorded | -826.34223666 | 17 | 0:49 |  |
| rev_xx11188 | Mo | 608 | y | pbe0 | gpu | already_recorded | -825.43446132 | 16 | 0:47 |  |
| rev_xx11188 | Mo | 608 | y | m06-2x | gpu | already_recorded | -825.88108372 | 16 | 0:48 |  |
| rev_xx11198 | Cr | 681 | - | svwn | gpu | already_recorded | -2273.29023143 | 29 | 0:39 |  |
| rev_xx11198 | Cr | 681 | - | pbe | gpu | already_recorded | -2282.34231337 | 30 | 0:41 |  |
| rev_xx11198 | Cr | 681 | - | tpss | gpu | already_recorded | -2283.91031602 | 29 | 0:42 |  |
| rev_xx11198 | Cr | 681 | - | b3lyp | gpu | already_recorded | -2283.68568351 | 17 | 2:22 |  |
| rev_xx11198 | Cr | 681 | - | pbe0 | gpu | already_recorded | -2282.34642963 | 17 | 2:20 |  |
| rev_xx11198 | Cr | 681 | - | m06-2x | gpu | already_recorded | -2283.19052409 | 19 | 2:37 |  |
| rev_xx11187 | Mo | 738 | y | svwn | gpu | run | -1407.92129018 | 19 | 0:26 |  |
| rev_xx11187 | Mo | 738 | y | pbe | gpu | run | -1415.86928412 | 17 | 0:24 |  |
| rev_xx11187 | Mo | 738 | y | tpss | gpu | run | -1417.27669762 | 19 | 0:28 |  |
| rev_xx11187 | Mo | 738 | y | b3lyp | gpu | run | -1417.11401543 | 16 | 1:23 |  |
| rev_xx11187 | Mo | 738 | y | pbe0 | gpu | run | -1415.85765249 | 15 | 1:17 |  |
| rev_xx11187 | Mo | 738 | y | m06-2x | gpu | run | -1416.55966194 | 15 | 1:17 |  |
| rev_xx11197 | Cr | 779 | - | svwn | gpu | run | -1936.58880346 | 53 | 1:24 |  |
| rev_xx11197 | Cr | 779 | - | pbe | gpu | run | -1945.16028250 | 45 | 1:13 |  |
| rev_xx11197 | Cr | 779 | - | tpss | gpu | run | -1946.68882463 | 19 | 0:33 |  |
| rev_xx11197 | Cr | 779 | - | b3lyp | gpu | run | -1946.46260199 | 16 | 2:03 |  |
| rev_xx11197 | Cr | 779 | - | pbe0 | gpu | run | -1945.18072050 | 16 | 2:03 |  |
| rev_xx11197 | Cr | 779 | - | m06-2x | gpu | run | -1945.96707230 | 19 | 2:26 |  |
| rev_xx11177 | Mo | 805 | y | svwn | gpu | run | -2360.24280770 | 23 | 0:36 |  |
| rev_xx11177 | Mo | 805 | y | pbe | gpu | run | -2370.45150100 | 21 | 0:33 |  |
| rev_xx11177 | Mo | 805 | y | tpss | gpu | run | -2372.20692616 | 20 | 0:34 |  |
| rev_xx11177 | Mo | 805 | y | b3lyp | gpu | run | -2372.02342125 | 20 | 2:04 |  |
| rev_xx11177 | Mo | 805 | y | pbe0 | gpu | run | -2370.58416103 | 18 | 1:52 |  |
| rev_xx11177 | Mo | 805 | y | m06-2x | gpu | run | -2371.49394195 | 18 | 1:54 |  |
| rev_xx11138 | Cr | 842 | - | svwn | gpu | run | -2067.29835772 | 25 | 0:38 |  |
| rev_xx11138 | Cr | 842 | - | pbe | gpu | run | -2076.80732001 | 27 | 0:42 |  |
| rev_xx11138 | Cr | 842 | - | tpss | gpu | run | -2078.49269012 | 25 | 0:42 |  |
| rev_xx11138 | Cr | 842 | - | b3lyp | gpu | run | -2078.24231473 | 18 | 2:13 |  |
| rev_xx11138 | Cr | 842 | - | pbe0 | gpu | run | -2076.80468969 | 18 | 2:13 |  |
| rev_xx11138 | Cr | 842 | - | m06-2x | gpu | run | -2077.69835857 | 20 | 2:29 |  |
| rev_xx11129 | Mo | 860 | y | svwn | gpu | run | -1832.06207420 | 19 | 0:32 |  |
| rev_xx11129 | Mo | 860 | y | pbe | gpu | run | -1841.31009232 | 22 | 0:37 |  |
| rev_xx11129 | Mo | 860 | y | tpss | gpu | run | -1842.94949736 | 21 | 0:38 |  |
| rev_xx11129 | Mo | 860 | y | b3lyp | gpu | run | -1842.77908293 | 16 | 1:57 |  |
| rev_xx11129 | Mo | 860 | y | pbe0 | gpu | run | -1841.37822672 | 16 | 1:56 |  |
| rev_xx11129 | Mo | 860 | y | m06-2x | gpu | run | -1842.20164896 | 16 | 1:57 |  |
| rev_xx11153 | Mo | 883 | y | svwn | gpu | run | -6082.37811653 | 20 | 0:37 |  |
| rev_xx11153 | Mo | 883 | y | pbe | gpu | run | -6095.40855101 | 20 | 0:37 |  |
| rev_xx11153 | Mo | 883 | y | tpss | gpu | run | -6097.22667504 | 20 | 0:39 |  |
| rev_xx11153 | Mo | 883 | y | b3lyp | gpu | run | -6097.28801054 | 16 | 2:40 |  |
| rev_xx11153 | Mo | 883 | y | pbe0 | gpu | run | -6095.60065588 | 15 | 2:33 |  |
| rev_xx11153 | Mo | 883 | y | m06-2x | gpu | run | -6096.83996168 | 17 | 2:50 |  |
| rev_xx11172 | Mo | 921 | y | svwn | gpu | run | -1060.63949221 | 18 | 0:33 |  |
| rev_xx11172 | Mo | 921 | y | pbe | gpu | run | -1068.25320844 | 18 | 0:34 |  |
| rev_xx11172 | Mo | 921 | y | tpss | gpu | run | -1069.67544621 | 18 | 0:37 |  |
| rev_xx11172 | Mo | 921 | y | b3lyp | gpu | run | -1069.50396379 | 15 | 1:31 |  |
| rev_xx11172 | Mo | 921 | y | pbe0 | gpu | run | -1068.29289808 | 16 | 1:35 |  |
| rev_xx11172 | Mo | 921 | y | m06-2x | gpu | run | -1068.92770370 | 17 | 1:43 |  |
| rev_xx11166 | Mo | 963 | y | svwn | gpu | run | -3630.13456378 | 100 | 3:07 | **NC** |
| rev_xx11166 | Mo | 963 | y | pbe | gpu | run | -3640.99355288 | 100 | 3:12 | **NC** |
| rev_xx11166 | Mo | 963 | y | tpss | gpu | run | -3643.02089586 | 100 | 3:28 | **NC** |
| rev_xx11166 | Mo | 963 | y | b3lyp | gpu | run | -3642.94674386 | 26 | 4:19 |  |
| rev_xx11166 | Mo | 963 | y | pbe0 | gpu | run | -3641.40990446 | 30 | 4:54 |  |
| rev_xx11166 | Mo | 963 | y | m06-2x | gpu | run | -3642.35323366 | 23 | 3:55 |  |
| rev_xx11147 | Cr | 981 | - | svwn | gpu | run | -2421.41634198 | 41 | 1:26 |  |
| rev_xx11147 | Cr | 981 | - | pbe | gpu | run | -2431.86600572 | 59 | 2:16 |  |
| rev_xx11147 | Cr | 981 | - | tpss | gpu | run | -2433.75313004 | 75 | 3:08 |  |
| rev_xx11147 | Cr | 981 | - | b3lyp | gpu | run | -2433.52112959 | 44 | 10:28 |  |
| rev_xx11147 | Cr | 981 | - | pbe0 | gpu | run | -2431.99406548 | 72 | 17:38 |  |
| rev_xx11147 | Cr | 981 | - | m06-2x | gpu | run | -2432.98009641 | 27 | 5:54 |  |
| rev_xx11186 | Cr | 1002 | - | svwn | gpu | run | -2486.80044704 | 29 | 0:57 |  |
| rev_xx11186 | Cr | 1002 | - | pbe | gpu | run | -2498.16606360 | 29 | 0:58 |  |
| rev_xx11186 | Cr | 1002 | - | tpss | gpu | run | -2500.18438072 | 72 | 2:42 |  |
| rev_xx11186 | Cr | 1002 | - | b3lyp | gpu | run | -2499.90815274 | 16 | 3:17 |  |
| rev_xx11186 | Cr | 1002 | - | pbe0 | gpu | run | -2498.22287829 | 16 | 3:15 |  |
| rev_xx11186 | Cr | 1002 | - | m06-2x | gpu | run | -2499.29683265 | 19 | 3:48 |  |
| rev_xx11189 | Cr | 1046 | - | svwn | gpu | run | -2956.03165953 | 29 | 1:01 |  |
| rev_xx11189 | Cr | 1046 | - | pbe | gpu | run | -2969.01394889 | 34 | 1:13 |  |
| rev_xx11189 | Cr | 1046 | - | tpss | gpu | run | -2971.29132970 | 36 | 1:23 |  |
| rev_xx11189 | Cr | 1046 | - | b3lyp | gpu | run | -2970.99050507 | 18 | 4:17 |  |
| rev_xx11189 | Cr | 1046 | - | pbe0 | gpu | run | -2969.06912927 | 17 | 4:05 |  |
| rev_xx11189 | Cr | 1046 | - | m06-2x | gpu | run | -2970.31197971 | 18 | 4:19 |  |
| rev_xx11190 | Mo | 1090 | y | svwn | gpu | run | -2042.55934584 | 20 | 0:47 |  |
| rev_xx11190 | Mo | 1090 | y | pbe | gpu | run | -2053.91256284 | 19 | 0:46 |  |
| rev_xx11190 | Mo | 1090 | y | tpss | gpu | run | -2055.94158725 | 18 | 0:48 |  |
| rev_xx11190 | Mo | 1090 | y | b3lyp | gpu | run | -2055.70422026 | 16 | 2:55 |  |
| rev_xx11190 | Mo | 1090 | y | pbe0 | gpu | run | -2053.99950401 | 16 | 2:54 |  |
| rev_xx11190 | Mo | 1090 | y | m06-2x | gpu | run | -2055.06400927 | 16 | 2:55 |  |
| rev_xx11168 | Cr | 1162 | - | svwn | gpu | run | -2450.63468861 | 24 | 1:16 |  |
| rev_xx11168 | Cr | 1162 | - | pbe | gpu | run | -2462.85823429 | 24 | 1:18 |  |
| rev_xx11168 | Cr | 1162 | - | tpss | gpu | run | -2465.06693836 | 25 | 1:29 |  |
| rev_xx11168 | Cr | 1162 | - | b3lyp | gpu | run | -2464.75189546 | 19 | 5:03 |  |
| rev_xx11168 | Cr | 1162 | - | pbe0 | gpu | run | -2462.90769827 | 19 | 4:57 |  |
| rev_xx11168 | Cr | 1162 | - | m06-2x | gpu | run | -2464.08437663 | 20 | 5:21 |  |
| rev_xx11169 | Mo | 1213 | y | svwn | gpu | run | -2938.52819200 | 24 | 1:01 |  |
| rev_xx11169 | Mo | 1213 | y | pbe | gpu | run | -2952.80856956 | 24 | 1:03 |  |
| rev_xx11169 | Mo | 1213 | y | tpss | gpu | run | -2955.32992082 | 22 | 1:02 |  |
| rev_xx11169 | Mo | 1213 | y | b3lyp | gpu | run | -2955.10050778 | 17 | 3:25 |  |
| rev_xx11169 | Mo | 1213 | y | pbe0 | gpu | run | -2952.96084569 | 18 | 3:32 |  |
| rev_xx11169 | Mo | 1213 | y | m06-2x | gpu | run | -2954.32910443 | 17 | 3:20 |  |
| rev_xx11174 | Mo | 1315 | y | svwn | gpu | run | -2566.21435674 | 19 | 1:00 |  |
| rev_xx11174 | Mo | 1315 | y | pbe | gpu | run | -2580.09091734 | 19 | 1:02 |  |
| rev_xx11174 | Mo | 1315 | y | tpss | gpu | run | -2582.64089800 | 19 | 1:06 |  |
| rev_xx11174 | Mo | 1315 | y | b3lyp | gpu | run | -2582.38469935 | 16 | 3:52 |  |
| rev_xx11174 | Mo | 1315 | y | pbe0 | gpu | run | -2580.23548552 | 16 | 3:49 |  |
| rev_xx11174 | Mo | 1315 | y | m06-2x | gpu | run | -2581.55986607 | 16 | 3:54 |  |
| rev_xx1119 | Y | 1361 | y | svwn | gpu | run | -1712.11370674 | 29 | 1:24 |  |
| rev_xx1119 | Y | 1361 | y | pbe | gpu | run | -1724.43882209 | 25 | 1:14 |  |
| rev_xx1119 | Y | 1361 | y | tpss | gpu | run | -1726.74832546 | 25 | 1:19 |  |
| rev_xx1119 | Y | 1361 | y | b3lyp | gpu | run | -1726.52034425 | 22 | 3:46 |  |
| rev_xx1119 | Y | 1361 | y | pbe0 | gpu | run | -1724.53050808 | 20 | 3:26 |  |
| rev_xx1119 | Y | 1361 | y | m06-2x | gpu | run | -1725.74321338 | 18 | 3:05 |  |
| FL172 | Ru | 1419 | y | svwn | gpu | run | -2367.01098499 | 28 | 1:35 |  |
| FL172 | Ru | 1419 | y | pbe | gpu | run | -2381.57436122 | 33 | 1:49 |  |
| FL172 | Ru | 1419 | y | tpss | gpu | run | -2384.16226830 | 27 | 1:39 |  |
| FL172 | Ru | 1419 | y | b3lyp | gpu | run | -2383.86824354 | 22 | 5:29 |  |
| FL172 | Ru | 1419 | y | pbe0 | gpu | run | -2381.59877226 | 22 | 5:32 |  |
| FL172 | Ru | 1419 | y | m06-2x | gpu | run | -2382.99147411 | 22 | 5:26 |  |
| rev_xx11104 | W | 1497 | y | svwn | gpu | run | -2248.20106983 | 20 | 1:10 |  |
| rev_xx11104 | W | 1497 | y | pbe | gpu | run | -2262.76960614 | 21 | 1:15 |  |
| rev_xx11104 | W | 1497 | y | tpss | gpu | run | -2265.44924072 | 21 | 1:21 |  |
| rev_xx11104 | W | 1497 | y | b3lyp | gpu | run | -2265.12404328 | 17 | 4:55 |  |
| rev_xx11104 | W | 1497 | y | pbe0 | gpu | run | -2262.81563550 | 17 | 4:53 |  |
| rev_xx11104 | W | 1497 | y | m06-2x | gpu | run | -2264.21042959 | 16 | 4:36 |  |
| rev_xx11100 | Mo | 1535 | y | svwn | gpu | run | -3287.74159870 | 24 | 1:24 |  |
| rev_xx11100 | Mo | 1535 | y | pbe | gpu | run | -3305.60124496 | 24 | 1:24 |  |
| rev_xx11100 | Mo | 1535 | y | tpss | gpu | run | -3308.81524226 | 22 | 1:21 |  |
| rev_xx11100 | Mo | 1535 | y | b3lyp | gpu | run | -3308.51072208 | 17 | 4:20 |  |
| rev_xx11100 | Mo | 1535 | y | pbe0 | gpu | run | -3305.68019764 | 18 | 4:27 |  |
| rev_xx11100 | Mo | 1535 | y | m06-2x | gpu | run | -3307.46317279 | 17 | 4:21 |  |
| rev_xx11165 | W | 1621 | y | svwn | gpu | run | -2288.55098994 | 18 | 1:24 |  |
| rev_xx11165 | W | 1621 | y | pbe | gpu | run | -2303.82490241 | 18 | 1:25 |  |
| rev_xx11165 | W | 1621 | y | tpss | gpu | run | -2306.63401590 | 16 | 1:24 |  |
| rev_xx11165 | W | 1621 | y | b3lyp | gpu | run | -2306.28794034 | 14 | 5:25 |  |
| rev_xx11165 | W | 1621 | y | pbe0 | gpu | run | -2303.91215674 | 14 | 5:21 |  |
| rev_xx11165 | W | 1621 | y | m06-2x | gpu | run | -2305.38612456 | 14 | 5:25 |  |
| rev_xx11125 | Mo | 1741 | y | svwn | gpu | run | -3208.71273242 | 25 | 2:21 |  |
| rev_xx11125 | Mo | 1741 | y | pbe | gpu | run | -3226.09000488 | 23 | 2:16 |  |
| rev_xx11125 | Mo | 1741 | y | tpss | gpu | run | -3229.25751284 | 25 | 2:34 |  |
| rev_xx11125 | Mo | 1741 | y | b3lyp | gpu | run | -3228.93859669 | 21 | 9:01 |  |
| rev_xx11125 | Mo | 1741 | y | pbe0 | gpu | run | -3226.35578722 | 21 | 8:58 |  |
| rev_xx11125 | Mo | 1741 | y | m06-2x | gpu | run | -3227.99203155 | 22 | 9:10 |  |
| rev_xx11120 | W | 1937 | y | svwn | gpu | run | -2082.83764368 | 20 | 2:25 |  |
| rev_xx11120 | W | 1937 | y | pbe | gpu | run | -2098.43852193 | 19 | 2:23 |  |
| rev_xx11120 | W | 1937 | y | tpss | gpu | run | -2101.42653666 | 19 | 2:32 |  |
| rev_xx11120 | W | 1937 | y | b3lyp | gpu | run | -2101.09055358 | 15 | 7:25 |  |
| rev_xx11120 | W | 1937 | y | pbe0 | gpu | run | -2098.63262943 | 15 | 7:16 |  |
| rev_xx11120 | W | 1937 | y | m06-2x | gpu | run | -2100.10227227 | 15 | 7:20 |  |
| rev_xx11124 | W | 1986 | y | svwn | gpu | run | -3446.19569397 | 19 | 2:11 |  |
| rev_xx11124 | W | 1986 | y | pbe | gpu | run | -3465.18366963 | 18 | 2:10 |  |
| rev_xx11124 | W | 1986 | y | tpss | gpu | run | -3468.69827456 | 18 | 2:19 |  |
| rev_xx11124 | W | 1986 | y | b3lyp | gpu | run | -3468.37444982 | 15 | 8:05 |  |
| rev_xx11124 | W | 1986 | y | pbe0 | gpu | run | -3465.51509686 | 15 | 7:56 |  |
| rev_xx11124 | W | 1986 | y | m06-2x | gpu | run | -3467.31514017 | 15 | 8:07 |  |
| rev_xx11135 | Cr | 2203 | - | svwn | gpu | run | -3772.96981017 | 100 | 20:38 | **NC** |
| rev_xx11135 | Cr | 2203 | - | pbe | gpu | run | 355.18394693 | 100 | 23:20 | **NC** |
| rev_xx11135 | Cr | 2203 | - | tpss | gpu | run | -3817.37161440 | 47 | 8:52 |  |
| rev_xx11135 | Cr | 2203 | - | b3lyp | gpu | run | -3816.91061089 | 48 | 42:47 |  |
| rev_xx11135 | Cr | 2203 | - | pbe0 | gpu | run | -3813.75244882 | 42 | 36:20 |  |
| rev_xx11135 | Cr | 2203 | - | m06-2x | gpu | run | -3815.84641000 | 38 | 29:27 |  |
| pp5 | Mn | 2427 | - | svwn | gpu | run | -4967.63754920 | 100 | 20:49 | **NC** |
| pp5 | Mn | 2427 | - | pbe | gpu | run | -5827.60683394 | 100 | 20:18 | **NC** |
| pp5 | Mn | 2427 | - | tpss | gpu | run | -1664.37702472 | 100 | 21:21 | **NC** |
| pp5 | Mn | 2427 | - | b3lyp | gpu | run | -5822.40150510 | 100 | 1:45:57 | **NC** |
| pp5 | Mn | 2427 | - | pbe0 | gpu | run | -5817.10182435 | 100 | 1:41:10 | **NC** |
| pp5 | Mn | 2427 | - | m06-2x | gpu | run | -5867.28718007 | 70 | 51:35 |  |

### shard s4of4

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11163 | W | 639 | y | svwn | gpu | already_recorded | -864.24224884 | 16 | 0:20 |  |
| rev_xx11163 | W | 639 | y | pbe | gpu | already_recorded | -870.09722336 | 16 | 0:21 |  |
| rev_xx11163 | W | 639 | y | tpss | gpu | already_recorded | -871.14942721 | 15 | 0:21 |  |
| rev_xx11163 | W | 639 | y | b3lyp | gpu | already_recorded | -870.99334987 | 14 | 0:48 |  |
| rev_xx11163 | W | 639 | y | pbe0 | gpu | already_recorded | -870.07250822 | 14 | 0:48 |  |
| rev_xx11163 | W | 639 | y | m06-2x | gpu | already_recorded | -870.55306468 | 14 | 0:49 |  |
| rev_xx11144 | Cr | 718 | - | svwn | gpu | run | -1953.24098346 | 47 | 1:05 |  |
| rev_xx11144 | Cr | 718 | - | pbe | gpu | run | -1961.71457960 | 34 | 0:48 |  |
| rev_xx11144 | Cr | 718 | - | tpss | gpu | run | -1963.20487887 | 20 | 0:30 |  |
| rev_xx11144 | Cr | 718 | - | b3lyp | gpu | run | -1962.98455724 | 16 | 1:45 |  |
| rev_xx11144 | Cr | 718 | - | pbe0 | gpu | run | -1961.70422183 | 17 | 1:50 |  |
| rev_xx11144 | Cr | 718 | - | m06-2x | gpu | run | -1962.49158797 | 19 | 2:05 |  |
| rev_xx11178 | W | 757 | y | svwn | gpu | run | -1537.97868202 | 16 | 0:22 |  |
| rev_xx11178 | W | 757 | y | pbe | gpu | run | -1546.67374128 | 15 | 0:21 |  |
| rev_xx11178 | W | 757 | y | tpss | gpu | run | -1548.21446055 | 15 | 0:22 |  |
| rev_xx11178 | W | 757 | y | b3lyp | gpu | run | -1548.03485244 | 13 | 1:16 |  |
| rev_xx11178 | W | 757 | y | pbe0 | gpu | run | -1546.64917084 | 13 | 1:16 |  |
| rev_xx11178 | W | 757 | y | m06-2x | gpu | run | -1547.43855443 | 14 | 1:22 |  |
| rev_xx11159 | W | 781 | y | svwn | gpu | run | -1070.62826981 | 19 | 0:27 |  |
| rev_xx11159 | W | 781 | y | pbe | gpu | run | -1077.94084362 | 19 | 0:28 |  |
| rev_xx11159 | W | 781 | y | tpss | gpu | run | -1079.26899213 | 18 | 0:29 |  |
| rev_xx11159 | W | 781 | y | b3lyp | gpu | run | -1079.08983751 | 14 | 1:01 |  |
| rev_xx11159 | W | 781 | y | pbe0 | gpu | run | -1077.90160447 | 14 | 1:01 |  |
| rev_xx11159 | W | 781 | y | m06-2x | gpu | run | -1078.53618599 | 14 | 1:02 |  |
| rev_xx11167 | Mo | 823 | y | svwn | gpu | run | -1188.36014586 | 18 | 0:34 |  |
| rev_xx11167 | Mo | 823 | y | pbe | gpu | run | -1195.46226119 | 17 | 0:33 |  |
| rev_xx11167 | Mo | 823 | y | tpss | gpu | run | -1196.79545793 | 18 | 0:37 |  |
| rev_xx11167 | Mo | 823 | y | b3lyp | gpu | run | -1196.58584471 | 15 | 2:03 |  |
| rev_xx11167 | Mo | 823 | y | pbe0 | gpu | run | -1195.54808959 | 15 | 2:02 |  |
| rev_xx11167 | Mo | 823 | y | m06-2x | gpu | run | -1196.15927217 | 15 | 2:04 |  |
| rev_xx11110 | Mo | 843 | y | svwn | gpu | run | -1114.55899219 | 20 | 0:33 |  |
| rev_xx11110 | Mo | 843 | y | pbe | gpu | run | -1122.27654771 | 22 | 0:37 |  |
| rev_xx11110 | Mo | 843 | y | tpss | gpu | run | -1123.68105118 | 20 | 0:36 |  |
| rev_xx11110 | Mo | 843 | y | b3lyp | gpu | run | -1123.50216889 | 17 | 1:27 |  |
| rev_xx11110 | Mo | 843 | y | pbe0 | gpu | run | -1122.26854531 | 17 | 1:27 |  |
| rev_xx11110 | Mo | 843 | y | m06-2x | gpu | run | -1122.94238765 | 17 | 1:29 |  |
| rev_xx11121 | W | 861 | y | svwn | gpu | run | -3676.92724694 | 20 | 0:29 |  |
| rev_xx11121 | W | 861 | y | pbe | gpu | run | -3687.79892193 | 20 | 0:29 |  |
| rev_xx11121 | W | 861 | y | tpss | gpu | run | -3689.47912620 | 21 | 0:33 |  |
| rev_xx11121 | W | 861 | y | b3lyp | gpu | run | -3689.40679469 | 16 | 2:12 |  |
| rev_xx11121 | W | 861 | y | pbe0 | gpu | run | -3687.83992909 | 16 | 2:11 |  |
| rev_xx11121 | W | 861 | y | m06-2x | gpu | run | -3688.84601060 | 19 | 2:34 |  |
| rev_xx11154 | Cr | 886 | - | svwn | gpu | run | -2659.86494710 | 34 | 0:58 |  |
| rev_xx11154 | Cr | 886 | - | pbe | gpu | run | -2671.40837110 | 25 | 0:44 |  |
| rev_xx11154 | Cr | 886 | - | tpss | gpu | run | -2673.42319367 | 33 | 1:03 |  |
| rev_xx11154 | Cr | 886 | - | b3lyp | gpu | run | -2673.14177119 | 22 | 4:17 |  |
| rev_xx11154 | Cr | 886 | - | pbe0 | gpu | run | -2671.41905966 | 20 | 3:48 |  |
| rev_xx11154 | Cr | 886 | - | m06-2x | gpu | run | -2672.55218944 | 23 | 4:24 |  |
| rev_xx11111 | Cr | 927 | - | svwn | gpu | run | -4301.37680770 | 25 | 0:45 |  |
| rev_xx11111 | Cr | 927 | - | pbe | gpu | run | -4313.95926025 | 58 | 1:54 |  |
| rev_xx11111 | Cr | 927 | - | tpss | gpu | run | -4315.96037425 | 23 | 0:46 |  |
| rev_xx11111 | Cr | 927 | - | b3lyp | gpu | run | -4315.78779292 | 18 | 3:30 |  |
| rev_xx11111 | Cr | 927 | - | pbe0 | gpu | run | -4314.03415138 | 18 | 3:28 |  |
| rev_xx11111 | Cr | 927 | - | m06-2x | gpu | run | -4315.22461028 | 19 | 3:42 |  |
| rev_xx11130 | Mo | 968 | y | svwn | gpu | run | -1419.90595015 | 23 | 0:40 |  |
| rev_xx11130 | Mo | 968 | y | pbe | gpu | run | -1429.57378452 | 25 | 0:44 |  |
| rev_xx11130 | Mo | 968 | y | tpss | gpu | run | -1431.30420231 | 25 | 0:47 |  |
| rev_xx11130 | Mo | 968 | y | b3lyp | gpu | run | -1431.06429859 | 18 | 1:42 |  |
| rev_xx11130 | Mo | 968 | y | pbe0 | gpu | run | -1429.51424310 | 18 | 1:41 |  |
| rev_xx11130 | Mo | 968 | y | m06-2x | gpu | run | -1430.39576160 | 18 | 1:43 |  |
| rev_xx11191 | Mo | 981 | y | svwn | gpu | run | -1670.07786492 | 19 | 0:35 |  |
| rev_xx11191 | Mo | 981 | y | pbe | gpu | run | -1679.34113179 | 19 | 0:37 |  |
| rev_xx11191 | Mo | 981 | y | tpss | gpu | run | -1681.03869613 | 19 | 0:40 |  |
| rev_xx11191 | Mo | 981 | y | b3lyp | gpu | run | -1680.87306751 | 17 | 2:19 |  |
| rev_xx11191 | Mo | 981 | y | pbe0 | gpu | run | -1679.45076850 | 17 | 2:17 |  |
| rev_xx11191 | Mo | 981 | y | m06-2x | gpu | run | -1680.22106896 | 16 | 2:14 |  |
| rev_xx11199 | Mo | 1002 | y | svwn | gpu | run | -1927.30859013 | 22 | 0:41 |  |
| rev_xx11199 | Mo | 1002 | y | pbe | gpu | run | -1937.81679425 | 22 | 0:42 |  |
| rev_xx11199 | Mo | 1002 | y | tpss | gpu | run | -1939.71267289 | 25 | 0:51 |  |
| rev_xx11199 | Mo | 1002 | y | b3lyp | gpu | run | -1939.50459569 | 19 | 2:36 |  |
| rev_xx11199 | Mo | 1002 | y | pbe0 | gpu | run | -1937.89109745 | 18 | 2:28 |  |
| rev_xx11199 | Mo | 1002 | y | m06-2x | gpu | run | -1938.84678138 | 18 | 2:29 |  |
| rev_xx11193 | Cr | 1059 | - | svwn | gpu | run | -5727.91332003 | 100 | 3:02 | **NC** |
| rev_xx11193 | Cr | 1059 | - | pbe | gpu | run | -5747.47606402 | 93 | 2:55 |  |
| rev_xx11193 | Cr | 1059 | - | tpss | gpu | run | -5750.73230150 | 48 | 1:34 |  |
| rev_xx11193 | Cr | 1059 | - | b3lyp | gpu | run | -5750.42678290 | 43 | 8:05 |  |
| rev_xx11193 | Cr | 1059 | - | pbe0 | gpu | run | -5747.72620197 | 35 | 6:26 |  |
| rev_xx11193 | Cr | 1059 | - | m06-2x | gpu | run | -5749.72574846 | 71 | 13:08 |  |
| rev_xx11143 | Cr | 1113 | - | svwn | gpu | run | -2390.55801606 | 28 | 0:58 |  |
| rev_xx11143 | Cr | 1113 | - | pbe | gpu | run | -2402.44227921 | 23 | 0:51 |  |
| rev_xx11143 | Cr | 1113 | - | tpss | gpu | run | -2404.58705552 | 23 | 0:54 |  |
| rev_xx11143 | Cr | 1113 | - | b3lyp | gpu | run | -2404.28227892 | 19 | 3:15 |  |
| rev_xx11143 | Cr | 1113 | - | pbe0 | gpu | run | -2402.46274616 | 20 | 3:29 |  |
| rev_xx11143 | Cr | 1113 | - | m06-2x | gpu | run | -2403.58704968 | 20 | 3:26 |  |
| rev_xx11150 | Mo | 1195 | y | svwn | gpu | run | -2787.84026961 | 17 | 0:43 |  |
| rev_xx11150 | Mo | 1195 | y | pbe | gpu | run | -2802.45487907 | 17 | 0:44 |  |
| rev_xx11150 | Mo | 1195 | y | tpss | gpu | run | -2805.08221502 | 18 | 0:50 |  |
| rev_xx11150 | Mo | 1195 | y | b3lyp | gpu | run | -2804.84757428 | 16 | 3:01 |  |
| rev_xx11150 | Mo | 1195 | y | pbe0 | gpu | run | -2802.53808453 | 15 | 2:52 |  |
| rev_xx11150 | Mo | 1195 | y | m06-2x | gpu | run | -2803.98366112 | 16 | 3:05 |  |
| rev_xx1113 | Sc | 1233 | - | svwn | gpu | run | -2258.04473575 | 22 | 1:11 |  |
| rev_xx1113 | Sc | 1233 | - | pbe | gpu | run | -2270.02745254 | 26 | 1:26 |  |
| rev_xx1113 | Sc | 1233 | - | tpss | gpu | run | -2272.27929109 | 21 | 1:15 |  |
| rev_xx1113 | Sc | 1233 | - | b3lyp | gpu | run | -2272.06316844 | 18 | 6:04 |  |
| rev_xx1113 | Sc | 1233 | - | pbe0 | gpu | run | -2270.24734109 | 29 | 10:04 |  |
| rev_xx1113 | Sc | 1233 | - | m06-2x | gpu | run | -2271.47274937 | 14 | 4:31 |  |
| rev_xx11195 | W | 1330 | y | svwn | gpu | run | -1719.43387866 | 20 | 0:55 |  |
| rev_xx11195 | W | 1330 | y | pbe | gpu | run | -1731.58225512 | 20 | 0:56 |  |
| rev_xx11195 | W | 1330 | y | tpss | gpu | run | -1733.83539796 | 19 | 0:57 |  |
| rev_xx11195 | W | 1330 | y | b3lyp | gpu | run | -1733.55202238 | 15 | 2:30 |  |
| rev_xx11195 | W | 1330 | y | pbe0 | gpu | run | -1731.60258234 | 15 | 2:28 |  |
| rev_xx11195 | W | 1330 | y | m06-2x | gpu | run | -1732.73126835 | 15 | 2:32 |  |
| rev_xx11185 | Mo | 1376 | y | svwn | gpu | run | -2075.81207049 | 20 | 1:06 |  |
| rev_xx11185 | Mo | 1376 | y | pbe | gpu | run | -2088.44859280 | 21 | 1:10 |  |
| rev_xx11185 | Mo | 1376 | y | tpss | gpu | run | -2090.81253535 | 19 | 1:11 |  |
| rev_xx11185 | Mo | 1376 | y | b3lyp | gpu | run | -2090.57425355 | 17 | 4:19 |  |
| rev_xx11185 | Mo | 1376 | y | pbe0 | gpu | run | -2088.59832376 | 17 | 4:15 |  |
| rev_xx11185 | Mo | 1376 | y | m06-2x | gpu | run | -2089.75790183 | 17 | 4:20 |  |
| rev_xx11151 | W | 1427 | y | svwn | gpu | run | -2992.63614661 | 20 | 1:16 |  |
| rev_xx11151 | W | 1427 | y | pbe | gpu | run | -3007.81238304 | 20 | 1:17 |  |
| rev_xx11151 | W | 1427 | y | tpss | gpu | run | -3010.52833802 | 16 | 1:08 |  |
| rev_xx11151 | W | 1427 | y | b3lyp | gpu | run | -3010.24578969 | 15 | 4:30 |  |
| rev_xx11151 | W | 1427 | y | pbe0 | gpu | run | -3008.01223736 | 15 | 4:28 |  |
| rev_xx11151 | W | 1427 | y | m06-2x | gpu | run | -3009.42934391 | 17 | 5:06 |  |
| rev_xx11148 | Mo | 1501 | y | svwn | gpu | run | -2275.77457149 | 22 | 1:17 |  |
| rev_xx11148 | Mo | 1501 | y | pbe | gpu | run | -2290.24587113 | 22 | 1:19 |  |
| rev_xx11148 | Mo | 1501 | y | tpss | gpu | run | -2292.94200826 | 19 | 1:17 |  |
| rev_xx11148 | Mo | 1501 | y | b3lyp | gpu | run | -2292.70272546 | 18 | 4:48 |  |
| rev_xx11148 | Mo | 1501 | y | pbe0 | gpu | run | -2290.36369108 | 17 | 4:31 |  |
| rev_xx11148 | Mo | 1501 | y | m06-2x | gpu | run | -2291.74926395 | 17 | 4:34 |  |
| rev_xx111 | Y | 1538 | y | svwn | gpu | run | -2056.61456455 | 21 | 1:40 |  |
| rev_xx111 | Y | 1538 | y | pbe | gpu | run | -2070.25430107 | 22 | 1:47 |  |
| rev_xx111 | Y | 1538 | y | tpss | gpu | run | -2072.82836536 | 24 | 2:09 |  |
| rev_xx111 | Y | 1538 | y | b3lyp | gpu | run | -2072.55597256 | 21 | 7:50 |  |
| rev_xx111 | Y | 1538 | y | pbe0 | gpu | run | -2070.44412798 | 21 | 7:51 |  |
| rev_xx111 | Y | 1538 | y | m06-2x | gpu | run | -2071.78972366 | 18 | 6:41 |  |
| rev_xx11152 | W | 1638 | y | svwn | gpu | run | -2679.66165260 | 21 | 1:35 |  |
| rev_xx11152 | W | 1638 | y | pbe | gpu | run | -2695.67737861 | 21 | 1:37 |  |
| rev_xx11152 | W | 1638 | y | tpss | gpu | run | -2698.60161375 | 20 | 1:40 |  |
| rev_xx11152 | W | 1638 | y | b3lyp | gpu | run | -2698.26973339 | 17 | 6:08 |  |
| rev_xx11152 | W | 1638 | y | pbe0 | gpu | run | -2695.84641520 | 17 | 6:03 |  |
| rev_xx11152 | W | 1638 | y | m06-2x | gpu | run | -2697.35626283 | 17 | 6:05 |  |
| rev_xx11136 | Cr | 1795 | - | svwn | gpu | run | -3375.96603874 | 100 | 10:18 | **NC** |
| rev_xx11136 | Cr | 1795 | - | pbe | gpu | run | -3393.59147911 | 100 | 10:46 | **NC** |
| rev_xx11136 | Cr | 1795 | - | tpss | gpu | run | -2318.39553031 | 100 | 12:50 | **NC** |
| rev_xx11136 | Cr | 1795 | - | b3lyp | gpu | run | -3396.78449827 | 65 | 34:02 |  |
| rev_xx11136 | Cr | 1795 | - | pbe0 | gpu | run | -3394.11539816 | 53 | 27:27 |  |
| rev_xx11136 | Cr | 1795 | - | m06-2x | gpu | run | -3395.81169929 | 51 | 25:07 |  |
| porphy | Fe | 1949 | - | svwn | gpu | run | -3452.84877422 | 100 | 12:40 | **NC** |
| porphy | Fe | 1949 | - | pbe | gpu | run | -3775.86752379 | 100 | 11:17 | **NC** |
| porphy | Fe | 1949 | - | tpss | gpu | run | -3632.43169069 | 100 | 13:31 | **NC** |
| porphy | Fe | 1949 | - | b3lyp | gpu | run | -3779.06113834 | 97 | 50:36 |  |
| porphy | Fe | 1949 | - | pbe0 | gpu | run | -3775.95399034 | 100 | 52:22 | **NC** |
| porphy | Fe | 1949 | - | m06-2x | gpu | run | -3778.03215779 | 100 | 52:20 | **NC** |
| suzukicat | Pd | 2005 | y | svwn | gpu | run | -2879.92128446 | 27 | 3:42 |  |
| suzukicat | Pd | 2005 | y | pbe | gpu | run | -2897.88286957 | 25 | 3:35 |  |
| suzukicat | Pd | 2005 | y | tpss | gpu | run | -2901.18231513 | 31 | 4:32 |  |
| suzukicat | Pd | 2005 | y | b3lyp | gpu | run | -2900.91058835 | 17 | 10:20 |  |
| suzukicat | Pd | 2005 | y | pbe0 | gpu | run | -2898.15077414 | 17 | 10:09 |  |
| suzukicat | Pd | 2005 | y | m06-2x | gpu | run | -2899.85065941 | 17 | 10:15 |  |
| wilkinsoncat | Rh | 2225 | y | svwn | gpu | run | -3879.46593127 | 26 | 4:22 |  |
| wilkinsoncat | Rh | 2225 | y | pbe | gpu | run | -3901.83327688 | 25 | 4:19 |  |
| wilkinsoncat | Rh | 2225 | y | tpss | gpu | run | -3905.92152510 | 30 | 5:23 |  |
| wilkinsoncat | Rh | 2225 | y | b3lyp | gpu | run | -3905.59498748 | 24 | 18:42 |  |
| wilkinsoncat | Rh | 2225 | y | pbe0 | gpu | run | -3902.18825367 | 19 | 14:16 |  |
| wilkinsoncat | Rh | 2225 | y | m06-2x | gpu | run | -3904.38567689 | 18 | 13:08 |  |
| rev_xx11145 | Mo | 2480 | y | svwn | gpu | run | -2785.89059581 | 22 | 3:46 |  |
| rev_xx11145 | Mo | 2480 | y | pbe | gpu | run | -2806.51150329 | 22 | 3:50 |  |
| rev_xx11145 | Mo | 2480 | y | tpss | gpu | run | -2810.45077416 | 22 | 4:00 |  |
| rev_xx11145 | Mo | 2480 | y | b3lyp | gpu | run | -2810.00654880 | 20 | 13:07 |  |
| rev_xx11145 | Mo | 2480 | y | pbe0 | gpu | run | -2806.75213330 | 19 | 12:12 |  |
| rev_xx11145 | Mo | 2480 | y | m06-2x | gpu | run | -2808.70074255 | 18 | 11:47 |  |

