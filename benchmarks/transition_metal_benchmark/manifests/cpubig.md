# Manifest — shard group `cpubig`

## What this group runs

Shards in this group differ in which system/functional they cover (one pair per shard); the union is shown here and the per-shard table below has the breakdown.

| setting | value |
|---|---|
| basis | `def2-tzvp` on every atom, def2-ECP where the set defines one |
| functionals | m06-2x, pbe, b3lyp, svwn, tpss, pbe0 |
| devices | cpu |
| method | RKS, direct SCF |
| grid | (75, 302) |
| conv_tol | 1e-09 |
| max_cycle | 100 |
| CPU threads | 16 |
| wall limit | 2-00:00:00 |
| exclusive node | yes |
| restricted to | pp5, Sc2SC76, porphy, rev_xx11145, wilkinsoncat, rev_xx1114, rev_xx11135, rev_xx11190, rev_xx11199, rev_xx11123, rev_xx11132, rev_xx11116, rev_xx1112, dipt2, suzukicat, rev_xx11124, rev_xx11171, rev_xx11179, rev_xx11152, rev_xx11127, rev_xx1115, rev_xx11120, rev_xx11108, rev_xx1111, rev_xx11125, rev_xx111, rev_xx1117, FL172, rev_xx11100, rev_xx1110, rev_xx11173, rev_xx11182, rev_xx11136, rev_xx11165, rev_xx11148, rev_xx11160, rev_xx11104, diPt, rev_xx11193, rev_xx11155, rev_xx11142, rev_xx1119, rev_xx1116, rev_xx11113, rev_xx11151, rev_xx11185, rev_xx11170, rev_xx1113, rev_xx11195, rev_xx11174, rev_xx11149, rev_xx11169, rev_xx11114, FeBF4, rev_xx11168, rev_xx11106, rev_xx11162, rev_xx11107, rev_xx11143, rev_xx11186, rev_xx11140, rev_xx11189, rev_xx11150, rev_xx11176 |

## SCF convergence aids

**None.** Every shard uses the library defaults: minao guess, DIIS from the start, no damping, no level shift, first-order SCF. Wall times are directly comparable to every other plain record in this benchmark.

## Provenance (from the first shard manifest)

- git_commit: `9f8e54755`
- gpu4pyscf: `unavailable: nonempty __slots__ not supported for subtype of 'tuple'`
- pyscf: `2.13.0`
- cupy: `14.2.0`
- contract_engine: `cutensor`
- gpu: `NVIDIA A100-SXM4-40GB`
- cuda_runtime: `13020`
- python: `3.13.15`
- numpy: `2.2.6`
- hostname: `nid002224`

## Shards

| shard | systems | AO range | run | recorded | over cap | est. wall | results file | slurm |
|---|---|---|---|---|---|---|---|---|
| t01_pp5 | 1 | 2427–2427 | 1 | 0 | 0 | 7.8 h | `results_microsoft_cpubig_t01_pp5.jsonl` | 61043581_1 |
| t02_Sc2SC76 | 1 | 2483–2483 | 1 | 0 | 0 | 7.0 h | `results_microsoft_cpubig_t02_Sc2SC76.jsonl` | 61043581_2 |
| t03_porphy | 1 | 1949–1949 | 1 | 0 | 0 | 4.0 h | `results_microsoft_cpubig_t03_porphy.jsonl` | - |
| t04_rev_xx11145 | 1 | 2480–2480 | 2 | 0 | 0 | 14.0 h | `results_microsoft_cpubig_t04_rev_xx11145.jsonl` | 61043582_4 |
| t05_wilkinsoncat | 1 | 2225–2225 | 2 | 0 | 0 | 11.1 h | `results_microsoft_cpubig_t05_wilkinsoncat.jsonl` | 61043582_5 |
| t06_Sc2SC76 | 1 | 2483–2483 | 1 | 0 | 0 | 8.4 h | `results_microsoft_cpubig_t06_Sc2SC76.jsonl` | - |
| t07_rev_xx1114 | 1 | 1959–1959 | 4 | 0 | 0 | 14.6 h | `results_microsoft_cpubig_t07_rev_xx1114.jsonl` | - |
| t08_rev_xx11135 | 1 | 2203–2203 | 1 | 0 | 0 | 5.9 h | `results_microsoft_cpubig_t08_rev_xx11135.jsonl` | - |
| t09_Sc2SC76 | 1 | 2483–2483 | 1 | 0 | 0 | 8.4 h | `results_microsoft_cpubig_t09_Sc2SC76.jsonl` | - |
| t100_rev_xx11190 | 1 | 1090–1090 | 6 | 0 | 0 | 3.9 h | `results_microsoft_cpubig_t100_rev_xx11190.jsonl` | - |
| t101_rev_xx11199 | 1 | 1002–1002 | 6 | 0 | 0 | 3.0 h | `results_microsoft_cpubig_t101_rev_xx11199.jsonl` | - |
| t102_rev_xx11123 | 1 | 1045–1045 | 6 | 0 | 0 | 3.5 h | `results_microsoft_cpubig_t102_rev_xx11123.jsonl` | - |
| t103_rev_xx11132 | 1 | 1070–1070 | 6 | 0 | 0 | 3.7 h | `results_microsoft_cpubig_t103_rev_xx11132.jsonl` | - |
| t104_rev_xx11116 | 1 | 1741–1741 | 1 | 0 | 0 | 2.9 h | `results_microsoft_cpubig_t104_rev_xx11116.jsonl` | - |
| t10_rev_xx11116 | 1 | 1741–1741 | 5 | 0 | 0 | 13.1 h | `results_microsoft_cpubig_t10_rev_xx11116.jsonl` | - |
| t11_rev_xx1112 | 1 | 2022–2022 | 3 | 0 | 0 | 13.6 h | `results_microsoft_cpubig_t11_rev_xx1112.jsonl` | - |
| t12_dipt2 | 1 | 1798–1798 | 4 | 0 | 0 | 11.3 h | `results_microsoft_cpubig_t12_dipt2.jsonl` | - |
| t13_suzukicat | 1 | 2005–2005 | 3 | 0 | 0 | 12.6 h | `results_microsoft_cpubig_t13_suzukicat.jsonl` | - |
| t14_rev_xx11124 | 1 | 1986–1986 | 4 | 0 | 0 | 15.2 h | `results_microsoft_cpubig_t14_rev_xx11124.jsonl` | - |
| t15_rev_xx11171 | 1 | 1531–1531 | 6 | 0 | 0 | 10.9 h | `results_microsoft_cpubig_t15_rev_xx11171.jsonl` | - |
| t16_rev_xx11179 | 1 | 1952–1952 | 4 | 0 | 0 | 14.4 h | `results_microsoft_cpubig_t16_rev_xx11179.jsonl` | - |
| t17_rev_xx11152 | 1 | 1638–1638 | 6 | 0 | 0 | 13.3 h | `results_microsoft_cpubig_t17_rev_xx11152.jsonl` | - |
| t18_rev_xx11127 | 1 | 1569–1569 | 6 | 0 | 0 | 11.7 h | `results_microsoft_cpubig_t18_rev_xx11127.jsonl` | - |
| t19_rev_xx1115 | 1 | 2272–2272 | 2 | 0 | 0 | 12.8 h | `results_microsoft_cpubig_t19_rev_xx1115.jsonl` | - |
| t20_rev_xx11120 | 1 | 1937–1937 | 4 | 0 | 0 | 14.1 h | `results_microsoft_cpubig_t20_rev_xx11120.jsonl` | - |
| t21_rev_xx1112 | 1 | 2022–2022 | 3 | 0 | 0 | 11.5 h | `results_microsoft_cpubig_t21_rev_xx1112.jsonl` | - |
| t22_rev_xx11108 | 1 | 1694–1694 | 6 | 0 | 0 | 14.7 h | `results_microsoft_cpubig_t22_rev_xx11108.jsonl` | - |
| t23_wilkinsoncat | 1 | 2225–2225 | 2 | 0 | 0 | 10.2 h | `results_microsoft_cpubig_t23_wilkinsoncat.jsonl` | - |
| t24_rev_xx1111 | 1 | 2055–2055 | 2 | 0 | 0 | 9.5 h | `results_microsoft_cpubig_t24_rev_xx1111.jsonl` | - |
| t25_rev_xx11135 | 1 | 2203–2203 | 1 | 0 | 0 | 5.9 h | `results_microsoft_cpubig_t25_rev_xx11135.jsonl` | - |
| t26_rev_xx11125 | 1 | 1741–1741 | 4 | 0 | 0 | 10.2 h | `results_microsoft_cpubig_t26_rev_xx11125.jsonl` | - |
| t27_rev_xx111 | 1 | 1538–1538 | 6 | 0 | 0 | 11.0 h | `results_microsoft_cpubig_t27_rev_xx111.jsonl` | - |
| t28_rev_xx1117 | 1 | 2356–2356 | 2 | 0 | 0 | 12.1 h | `results_microsoft_cpubig_t28_rev_xx1117.jsonl` | - |
| t29_rev_xx1115 | 1 | 2272–2272 | 2 | 0 | 0 | 10.8 h | `results_microsoft_cpubig_t29_rev_xx1115.jsonl` | - |
| t30_FL172 | 1 | 1419–1419 | 6 | 0 | 0 | 8.7 h | `results_microsoft_cpubig_t30_FL172.jsonl` | - |
| t31_rev_xx11100 | 1 | 1535–1535 | 6 | 0 | 0 | 11.0 h | `results_microsoft_cpubig_t31_rev_xx11100.jsonl` | - |
| t32_rev_xx1117 | 1 | 2356–2356 | 2 | 0 | 0 | 13.2 h | `results_microsoft_cpubig_t32_rev_xx1117.jsonl` | - |
| t33_rev_xx1110 | 1 | 1867–1867 | 3 | 0 | 0 | 10.7 h | `results_microsoft_cpubig_t33_rev_xx1110.jsonl` | - |
| t34_rev_xx11135 | 1 | 2203–2203 | 1 | 0 | 0 | 4.9 h | `results_microsoft_cpubig_t34_rev_xx11135.jsonl` | - |
| t35_rev_xx1110 | 1 | 1867–1867 | 3 | 0 | 0 | 9.0 h | `results_microsoft_cpubig_t35_rev_xx1110.jsonl` | - |
| t36_wilkinsoncat | 1 | 2225–2225 | 2 | 0 | 0 | 12.1 h | `results_microsoft_cpubig_t36_wilkinsoncat.jsonl` | - |
| t37_rev_xx11135 | 1 | 2203–2203 | 1 | 0 | 0 | 5.9 h | `results_microsoft_cpubig_t37_rev_xx11135.jsonl` | - |
| t38_Sc2SC76 | 1 | 2483–2483 | 1 | 0 | 0 | 7.0 h | `results_microsoft_cpubig_t38_Sc2SC76.jsonl` | - |
| t39_rev_xx11173 | 1 | 1613–1613 | 6 | 0 | 0 | 12.7 h | `results_microsoft_cpubig_t39_rev_xx11173.jsonl` | - |
| t40_rev_xx11182 | 1 | 1385–1385 | 6 | 0 | 0 | 8.1 h | `results_microsoft_cpubig_t40_rev_xx11182.jsonl` | - |
| t41_rev_xx11136 | 1 | 1795–1795 | 1 | 0 | 0 | 3.2 h | `results_microsoft_cpubig_t41_rev_xx11136.jsonl` | - |
| t42_rev_xx11165 | 1 | 1621–1621 | 6 | 0 | 0 | 12.9 h | `results_microsoft_cpubig_t42_rev_xx11165.jsonl` | - |
| t43_rev_xx1117 | 1 | 2356–2356 | 2 | 0 | 0 | 14.3 h | `results_microsoft_cpubig_t43_rev_xx1117.jsonl` | - |
| t44_rev_xx11148 | 1 | 1501–1501 | 6 | 0 | 0 | 10.2 h | `results_microsoft_cpubig_t44_rev_xx11148.jsonl` | - |
| t45_rev_xx11160 | 1 | 2767–2767 | 1 | 0 | 0 | 11.6 h | `results_microsoft_cpubig_t45_rev_xx11160.jsonl` | - |
| t46_rev_xx11160 | 1 | 2767–2767 | 1 | 0 | 0 | 11.6 h | `results_microsoft_cpubig_t46_rev_xx11160.jsonl` | - |
| t47_rev_xx1111 | 1 | 2055–2055 | 1 | 0 | 0 | 4.8 h | `results_microsoft_cpubig_t47_rev_xx1111.jsonl` | - |
| t48_rev_xx11104 | 1 | 1497–1497 | 6 | 0 | 0 | 10.2 h | `results_microsoft_cpubig_t48_rev_xx11104.jsonl` | - |
| t49_diPt | 1 | 1414–1414 | 6 | 0 | 0 | 8.6 h | `results_microsoft_cpubig_t49_diPt.jsonl` | - |
| t50_rev_xx11193 | 1 | 1059–1059 | 5 | 0 | 0 | 3.0 h | `results_microsoft_cpubig_t50_rev_xx11193.jsonl` | - |
| t51_rev_xx11155 | 1 | 1482–1482 | 6 | 0 | 0 | 9.9 h | `results_microsoft_cpubig_t51_rev_xx11155.jsonl` | - |
| t52_suzukicat | 1 | 2005–2005 | 2 | 0 | 0 | 7.5 h | `results_microsoft_cpubig_t52_suzukicat.jsonl` | - |
| t53_rev_xx11160 | 1 | 2767–2767 | 1 | 0 | 0 | 9.7 h | `results_microsoft_cpubig_t53_rev_xx11160.jsonl` | - |
| t54_rev_xx11160 | 1 | 2767–2767 | 1 | 0 | 0 | 11.6 h | `results_microsoft_cpubig_t54_rev_xx11160.jsonl` | - |
| t55_rev_xx11142 | 1 | 1484–1484 | 6 | 0 | 0 | 9.9 h | `results_microsoft_cpubig_t55_rev_xx11142.jsonl` | - |
| t56_rev_xx1119 | 1 | 1361–1361 | 6 | 0 | 0 | 7.7 h | `results_microsoft_cpubig_t56_rev_xx1119.jsonl` | - |
| t57_rev_xx1116 | 1 | 1341–1341 | 6 | 0 | 0 | 7.3 h | `results_microsoft_cpubig_t57_rev_xx1116.jsonl` | - |
| t58_rev_xx1111 | 1 | 2055–2055 | 1 | 0 | 0 | 4.0 h | `results_microsoft_cpubig_t58_rev_xx1111.jsonl` | - |
| t59_rev_xx1115 | 1 | 2272–2272 | 1 | 0 | 0 | 6.4 h | `results_microsoft_cpubig_t59_rev_xx1115.jsonl` | - |
| t60_rev_xx11160 | 1 | 2767–2767 | 1 | 0 | 0 | 9.7 h | `results_microsoft_cpubig_t60_rev_xx11160.jsonl` | - |
| t61_rev_xx11160 | 1 | 2767–2767 | 1 | 0 | 0 | 9.7 h | `results_microsoft_cpubig_t61_rev_xx11160.jsonl` | - |
| t62_Sc2SC76 | 1 | 2483–2483 | 1 | 0 | 0 | 8.4 h | `results_microsoft_cpubig_t62_Sc2SC76.jsonl` | - |
| t63_rev_xx1111 | 1 | 2055–2055 | 1 | 0 | 0 | 4.0 h | `results_microsoft_cpubig_t63_rev_xx1111.jsonl` | - |
| t64_rev_xx11136 | 1 | 1795–1795 | 1 | 0 | 0 | 3.2 h | `results_microsoft_cpubig_t64_rev_xx11136.jsonl` | - |
| t65_rev_xx11113 | 1 | 1530–1530 | 6 | 0 | 0 | 10.9 h | `results_microsoft_cpubig_t65_rev_xx11113.jsonl` | - |
| t66_rev_xx11136 | 1 | 1795–1795 | 1 | 0 | 0 | 3.2 h | `results_microsoft_cpubig_t66_rev_xx11136.jsonl` | - |
| t67_rev_xx11145 | 1 | 2480–2480 | 1 | 0 | 0 | 8.4 h | `results_microsoft_cpubig_t67_rev_xx11145.jsonl` | - |
| t68_rev_xx11151 | 1 | 1427–1427 | 6 | 0 | 0 | 8.8 h | `results_microsoft_cpubig_t68_rev_xx11151.jsonl` | - |
| t69_rev_xx11145 | 1 | 2480–2480 | 1 | 0 | 0 | 8.4 h | `results_microsoft_cpubig_t69_rev_xx11145.jsonl` | - |
| t70_rev_xx11185 | 1 | 1376–1376 | 6 | 0 | 0 | 7.9 h | `results_microsoft_cpubig_t70_rev_xx11185.jsonl` | - |
| t71_rev_xx11170 | 1 | 1349–1349 | 6 | 0 | 0 | 7.5 h | `results_microsoft_cpubig_t71_rev_xx11170.jsonl` | - |
| t72_rev_xx11145 | 1 | 2480–2480 | 1 | 0 | 0 | 8.4 h | `results_microsoft_cpubig_t72_rev_xx11145.jsonl` | - |
| t73_rev_xx11145 | 1 | 2480–2480 | 1 | 0 | 0 | 7.0 h | `results_microsoft_cpubig_t73_rev_xx11145.jsonl` | - |
| t74_rev_xx11179 | 1 | 1952–1952 | 2 | 0 | 0 | 8.1 h | `results_microsoft_cpubig_t74_rev_xx11179.jsonl` | - |
| t75_rev_xx1114 | 1 | 1959–1959 | 2 | 0 | 0 | 8.2 h | `results_microsoft_cpubig_t75_rev_xx1114.jsonl` | - |
| t76_rev_xx1111 | 1 | 2055–2055 | 1 | 0 | 0 | 4.0 h | `results_microsoft_cpubig_t76_rev_xx1111.jsonl` | - |
| t77_dipt2 | 1 | 1798–1798 | 2 | 0 | 0 | 6.3 h | `results_microsoft_cpubig_t77_dipt2.jsonl` | - |
| t78_rev_xx1113 | 1 | 1233–1233 | 6 | 0 | 0 | 5.7 h | `results_microsoft_cpubig_t78_rev_xx1113.jsonl` | - |
| t79_rev_xx11195 | 1 | 1330–1330 | 6 | 0 | 0 | 7.1 h | `results_microsoft_cpubig_t79_rev_xx11195.jsonl` | - |
| t80_rev_xx11124 | 1 | 1986–1986 | 2 | 0 | 0 | 8.6 h | `results_microsoft_cpubig_t80_rev_xx11124.jsonl` | - |
| t81_rev_xx11174 | 1 | 1315–1315 | 6 | 0 | 0 | 6.9 h | `results_microsoft_cpubig_t81_rev_xx11174.jsonl` | - |
| t82_rev_xx11125 | 1 | 1741–1741 | 2 | 0 | 0 | 5.8 h | `results_microsoft_cpubig_t82_rev_xx11125.jsonl` | - |
| t83_rev_xx11120 | 1 | 1937–1937 | 2 | 0 | 0 | 8.0 h | `results_microsoft_cpubig_t83_rev_xx11120.jsonl` | - |
| t84_rev_xx11149 | 1 | 1036–1036 | 6 | 0 | 0 | 3.4 h | `results_microsoft_cpubig_t84_rev_xx11149.jsonl` | - |
| t85_rev_xx11169 | 1 | 1213–1213 | 6 | 0 | 0 | 5.4 h | `results_microsoft_cpubig_t85_rev_xx11169.jsonl` | - |
| t86_rev_xx11114 | 1 | 1255–1255 | 6 | 0 | 0 | 6.0 h | `results_microsoft_cpubig_t86_rev_xx11114.jsonl` | - |
| t87_rev_xx1115 | 1 | 2272–2272 | 1 | 0 | 0 | 5.4 h | `results_microsoft_cpubig_t87_rev_xx1115.jsonl` | - |
| t88_FeBF4 | 1 | 1145–1145 | 2 | 0 | 0 | 1.6 h | `results_microsoft_cpubig_t88_FeBF4.jsonl` | - |
| t89_rev_xx11168 | 1 | 1162–1162 | 6 | 0 | 0 | 4.8 h | `results_microsoft_cpubig_t89_rev_xx11168.jsonl` | - |
| t90_rev_xx11106 | 1 | 1197–1197 | 6 | 0 | 0 | 5.2 h | `results_microsoft_cpubig_t90_rev_xx11106.jsonl` | - |
| t91_rev_xx11162 | 1 | 1114–1114 | 6 | 0 | 0 | 4.2 h | `results_microsoft_cpubig_t91_rev_xx11162.jsonl` | - |
| t92_rev_xx11107 | 1 | 1209–1209 | 6 | 0 | 0 | 5.4 h | `results_microsoft_cpubig_t92_rev_xx11107.jsonl` | - |
| t93_rev_xx11143 | 1 | 1113–1113 | 6 | 0 | 0 | 4.2 h | `results_microsoft_cpubig_t93_rev_xx11143.jsonl` | - |
| t94_rev_xx11186 | 1 | 1002–1002 | 6 | 0 | 0 | 3.0 h | `results_microsoft_cpubig_t94_rev_xx11186.jsonl` | - |
| t95_rev_xx11140 | 1 | 1245–1245 | 6 | 0 | 0 | 5.9 h | `results_microsoft_cpubig_t95_rev_xx11140.jsonl` | - |
| t96_rev_xx11189 | 1 | 1046–1046 | 6 | 0 | 0 | 3.5 h | `results_microsoft_cpubig_t96_rev_xx11189.jsonl` | - |
| t97_rev_xx11150 | 1 | 1195–1195 | 6 | 0 | 0 | 5.2 h | `results_microsoft_cpubig_t97_rev_xx11150.jsonl` | - |
| t98_rev_xx11176 | 1 | 1065–1065 | 6 | 0 | 0 | 3.7 h | `results_microsoft_cpubig_t98_rev_xx11176.jsonl` | - |
| t99_suzukicat | 1 | 2005–2005 | 1 | 0 | 0 | 4.4 h | `results_microsoft_cpubig_t99_suzukicat.jsonl` | - |

Estimates use the per-cycle model `{'gpu/pure': [0.03517, 0.56], 'gpu/hybrid': [2.064e-06, 2.25], 'cpu/pure': [9.689e-08, 2.98], 'cpu/hybrid': [9.128e-08, 3.01]}` at 20 cycles (job 59601963, 367-692 AO, converged runs; LOWER BOUND above 692 AO).

## Every point, by shard

Status is what the manifest planned. Where a result exists in the shard's output file, the measured energy, cycles and wall are shown; `NC` marks a run that hit max_cycle. A row with a plan but no result has not run yet (or the shard was killed before reaching it).

### shard t01_pp5

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| pp5 | Mn | 2427 | - | m06-2x | cpu | run | -5867.28718008 | 90 | 15:48:54 |  |

### shard t02_Sc2SC76

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| Sc2SC76 | Sc | 2483 | - | pbe | cpu | run | -4812.81439673 | 32 | 15:40:56 |  |

### shard t03_porphy

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| porphy | Fe | 1949 | - | b3lyp | cpu | run |  |  |  |  |

### shard t04_rev_xx11145

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11145 | Mo | 2480 | y | svwn | cpu | run | -2785.89059581 | 22 | 4:02:23 |  |
| rev_xx11145 | Mo | 2480 | y | pbe | cpu | run | -2806.51150329 | 22 | 4:15:29 |  |

### shard t05_wilkinsoncat

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| wilkinsoncat | Rh | 2225 | y | tpss | cpu | run | -3905.92152510 | 30 | 5:30:45 |  |
| wilkinsoncat | Rh | 2225 | y | b3lyp | cpu | run | -3905.59498748 | 24 | 4:57:36 |  |

### shard t06_Sc2SC76

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| Sc2SC76 | Sc | 2483 | - | b3lyp | cpu | run |  |  |  |  |

### shard t07_rev_xx1114

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1114 | La | 1959 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1114 | La | 1959 | y | pbe | cpu | run |  |  |  |  |
| rev_xx1114 | La | 1959 | y | tpss | cpu | run |  |  |  |  |
| rev_xx1114 | La | 1959 | y | b3lyp | cpu | run |  |  |  |  |

### shard t08_rev_xx11135

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11135 | Cr | 2203 | - | b3lyp | cpu | run |  |  |  |  |

### shard t09_Sc2SC76

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| Sc2SC76 | Sc | 2483 | - | pbe0 | cpu | run |  |  |  |  |

### shard t100_rev_xx11190

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11190 | Mo | 1090 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11190 | Mo | 1090 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11190 | Mo | 1090 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11190 | Mo | 1090 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11190 | Mo | 1090 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11190 | Mo | 1090 | y | m06-2x | cpu | run |  |  |  |  |

### shard t101_rev_xx11199

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11199 | Mo | 1002 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11199 | Mo | 1002 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11199 | Mo | 1002 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11199 | Mo | 1002 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11199 | Mo | 1002 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11199 | Mo | 1002 | y | m06-2x | cpu | run |  |  |  |  |

### shard t102_rev_xx11123

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11123 | Mo | 1045 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11123 | Mo | 1045 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11123 | Mo | 1045 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11123 | Mo | 1045 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11123 | Mo | 1045 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11123 | Mo | 1045 | y | m06-2x | cpu | run |  |  |  |  |

### shard t103_rev_xx11132

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11132 | W | 1070 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11132 | W | 1070 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11132 | W | 1070 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11132 | W | 1070 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11132 | W | 1070 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11132 | W | 1070 | y | m06-2x | cpu | run |  |  |  |  |

### shard t104_rev_xx11116

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11116 | Mo | 1741 | y | m06-2x | cpu | run |  |  |  |  |

### shard t10_rev_xx11116

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11116 | Mo | 1741 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11116 | Mo | 1741 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11116 | Mo | 1741 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11116 | Mo | 1741 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11116 | Mo | 1741 | y | pbe0 | cpu | run |  |  |  |  |

### shard t11_rev_xx1112

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1112 | Y | 2022 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx1112 | Y | 2022 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1112 | Y | 2022 | y | m06-2x | cpu | run |  |  |  |  |

### shard t12_dipt2

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| dipt2 | Pt | 1798 | y | svwn | cpu | run |  |  |  |  |
| dipt2 | Pt | 1798 | y | pbe | cpu | run |  |  |  |  |
| dipt2 | Pt | 1798 | y | tpss | cpu | run |  |  |  |  |
| dipt2 | Pt | 1798 | y | b3lyp | cpu | run |  |  |  |  |

### shard t13_suzukicat

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| suzukicat | Pd | 2005 | y | tpss | cpu | run |  |  |  |  |
| suzukicat | Pd | 2005 | y | b3lyp | cpu | run |  |  |  |  |
| suzukicat | Pd | 2005 | y | pbe0 | cpu | run |  |  |  |  |

### shard t14_rev_xx11124

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11124 | W | 1986 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11124 | W | 1986 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11124 | W | 1986 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11124 | W | 1986 | y | b3lyp | cpu | run |  |  |  |  |

### shard t15_rev_xx11171

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11171 | Cr | 1531 | - | svwn | cpu | run |  |  |  |  |
| rev_xx11171 | Cr | 1531 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11171 | Cr | 1531 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11171 | Cr | 1531 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11171 | Cr | 1531 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11171 | Cr | 1531 | - | m06-2x | cpu | run |  |  |  |  |

### shard t16_rev_xx11179

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11179 | W | 1952 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11179 | W | 1952 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11179 | W | 1952 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11179 | W | 1952 | y | b3lyp | cpu | run |  |  |  |  |

### shard t17_rev_xx11152

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11152 | W | 1638 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11152 | W | 1638 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11152 | W | 1638 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11152 | W | 1638 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11152 | W | 1638 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11152 | W | 1638 | y | m06-2x | cpu | run |  |  |  |  |

### shard t18_rev_xx11127

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11127 | Mo | 1569 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11127 | Mo | 1569 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11127 | Mo | 1569 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11127 | Mo | 1569 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11127 | Mo | 1569 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11127 | Mo | 1569 | y | m06-2x | cpu | run |  |  |  |  |

### shard t19_rev_xx1115

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1115 | Y | 2272 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1115 | Y | 2272 | y | m06-2x | cpu | run |  |  |  |  |

### shard t20_rev_xx11120

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11120 | W | 1937 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11120 | W | 1937 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11120 | W | 1937 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11120 | W | 1937 | y | b3lyp | cpu | run |  |  |  |  |

### shard t21_rev_xx1112

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1112 | Y | 2022 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1112 | Y | 2022 | y | pbe | cpu | run |  |  |  |  |
| rev_xx1112 | Y | 2022 | y | tpss | cpu | run |  |  |  |  |

### shard t22_rev_xx11108

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11108 | W | 1694 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11108 | W | 1694 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11108 | W | 1694 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11108 | W | 1694 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11108 | W | 1694 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11108 | W | 1694 | y | m06-2x | cpu | run |  |  |  |  |

### shard t23_wilkinsoncat

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| wilkinsoncat | Rh | 2225 | y | svwn | cpu | run |  |  |  |  |
| wilkinsoncat | Rh | 2225 | y | pbe | cpu | run |  |  |  |  |

### shard t24_rev_xx1111

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1111 | Y | 2055 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1111 | Y | 2055 | y | m06-2x | cpu | run |  |  |  |  |

### shard t25_rev_xx11135

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11135 | Cr | 2203 | - | pbe0 | cpu | run |  |  |  |  |

### shard t26_rev_xx11125

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11125 | Mo | 1741 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11125 | Mo | 1741 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11125 | Mo | 1741 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11125 | Mo | 1741 | y | b3lyp | cpu | run |  |  |  |  |

### shard t27_rev_xx111

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx111 | Y | 1538 | y | svwn | cpu | run |  |  |  |  |
| rev_xx111 | Y | 1538 | y | pbe | cpu | run |  |  |  |  |
| rev_xx111 | Y | 1538 | y | tpss | cpu | run |  |  |  |  |
| rev_xx111 | Y | 1538 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx111 | Y | 1538 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx111 | Y | 1538 | y | m06-2x | cpu | run |  |  |  |  |

### shard t28_rev_xx1117

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1117 | La | 2356 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1117 | La | 2356 | y | pbe | cpu | run |  |  |  |  |

### shard t29_rev_xx1115

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1115 | Y | 2272 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1115 | Y | 2272 | y | pbe | cpu | run |  |  |  |  |

### shard t30_FL172

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| FL172 | Ru | 1419 | y | svwn | cpu | run |  |  |  |  |
| FL172 | Ru | 1419 | y | pbe | cpu | run |  |  |  |  |
| FL172 | Ru | 1419 | y | tpss | cpu | run |  |  |  |  |
| FL172 | Ru | 1419 | y | b3lyp | cpu | run |  |  |  |  |
| FL172 | Ru | 1419 | y | pbe0 | cpu | run |  |  |  |  |
| FL172 | Ru | 1419 | y | m06-2x | cpu | run |  |  |  |  |

### shard t31_rev_xx11100

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11100 | Mo | 1535 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11100 | Mo | 1535 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11100 | Mo | 1535 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11100 | Mo | 1535 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11100 | Mo | 1535 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11100 | Mo | 1535 | y | m06-2x | cpu | run |  |  |  |  |

### shard t32_rev_xx1117

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1117 | La | 2356 | y | tpss | cpu | run |  |  |  |  |
| rev_xx1117 | La | 2356 | y | b3lyp | cpu | run |  |  |  |  |

### shard t33_rev_xx1110

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1110 | Y | 1867 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx1110 | Y | 1867 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1110 | Y | 1867 | y | m06-2x | cpu | run |  |  |  |  |

### shard t34_rev_xx11135

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11135 | Cr | 2203 | - | tpss | cpu | run |  |  |  |  |

### shard t35_rev_xx1110

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1110 | Y | 1867 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1110 | Y | 1867 | y | pbe | cpu | run |  |  |  |  |
| rev_xx1110 | Y | 1867 | y | tpss | cpu | run |  |  |  |  |

### shard t36_wilkinsoncat

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| wilkinsoncat | Rh | 2225 | y | pbe0 | cpu | run |  |  |  |  |
| wilkinsoncat | Rh | 2225 | y | m06-2x | cpu | run |  |  |  |  |

### shard t37_rev_xx11135

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11135 | Cr | 2203 | - | m06-2x | cpu | run |  |  |  |  |

### shard t38_Sc2SC76

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| Sc2SC76 | Sc | 2483 | - | svwn | cpu | run |  |  |  |  |

### shard t39_rev_xx11173

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11173 | Mo | 1613 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11173 | Mo | 1613 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11173 | Mo | 1613 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11173 | Mo | 1613 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11173 | Mo | 1613 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11173 | Mo | 1613 | y | m06-2x | cpu | run |  |  |  |  |

### shard t40_rev_xx11182

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11182 | W | 1385 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11182 | W | 1385 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11182 | W | 1385 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11182 | W | 1385 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11182 | W | 1385 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11182 | W | 1385 | y | m06-2x | cpu | run |  |  |  |  |

### shard t41_rev_xx11136

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11136 | Cr | 1795 | - | b3lyp | cpu | run |  |  |  |  |

### shard t42_rev_xx11165

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11165 | W | 1621 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11165 | W | 1621 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11165 | W | 1621 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11165 | W | 1621 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11165 | W | 1621 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11165 | W | 1621 | y | m06-2x | cpu | run |  |  |  |  |

### shard t43_rev_xx1117

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1117 | La | 2356 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1117 | La | 2356 | y | m06-2x | cpu | run |  |  |  |  |

### shard t44_rev_xx11148

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11148 | Mo | 1501 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11148 | Mo | 1501 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11148 | Mo | 1501 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11148 | Mo | 1501 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11148 | Mo | 1501 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11148 | Mo | 1501 | y | m06-2x | cpu | run |  |  |  |  |

### shard t45_rev_xx11160

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11160 | W | 2767 | y | b3lyp | cpu | run |  |  |  |  |

### shard t46_rev_xx11160

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11160 | W | 2767 | y | m06-2x | cpu | run |  |  |  |  |

### shard t47_rev_xx1111

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1111 | Y | 2055 | y | b3lyp | cpu | run |  |  |  |  |

### shard t48_rev_xx11104

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11104 | W | 1497 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11104 | W | 1497 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11104 | W | 1497 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11104 | W | 1497 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11104 | W | 1497 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11104 | W | 1497 | y | m06-2x | cpu | run |  |  |  |  |

### shard t49_diPt

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| diPt | Pt | 1414 | y | svwn | cpu | run |  |  |  |  |
| diPt | Pt | 1414 | y | pbe | cpu | run |  |  |  |  |
| diPt | Pt | 1414 | y | tpss | cpu | run |  |  |  |  |
| diPt | Pt | 1414 | y | b3lyp | cpu | run |  |  |  |  |
| diPt | Pt | 1414 | y | pbe0 | cpu | run |  |  |  |  |
| diPt | Pt | 1414 | y | m06-2x | cpu | run |  |  |  |  |

### shard t50_rev_xx11193

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11193 | Cr | 1059 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11193 | Cr | 1059 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11193 | Cr | 1059 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11193 | Cr | 1059 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11193 | Cr | 1059 | - | m06-2x | cpu | run |  |  |  |  |

### shard t51_rev_xx11155

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11155 | Mo | 1482 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11155 | Mo | 1482 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11155 | Mo | 1482 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11155 | Mo | 1482 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11155 | Mo | 1482 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11155 | Mo | 1482 | y | m06-2x | cpu | run |  |  |  |  |

### shard t52_suzukicat

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| suzukicat | Pd | 2005 | y | svwn | cpu | run |  |  |  |  |
| suzukicat | Pd | 2005 | y | pbe | cpu | run |  |  |  |  |

### shard t53_rev_xx11160

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11160 | W | 2767 | y | svwn | cpu | run |  |  |  |  |

### shard t54_rev_xx11160

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11160 | W | 2767 | y | pbe0 | cpu | run |  |  |  |  |

### shard t55_rev_xx11142

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11142 | Mo | 1484 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11142 | Mo | 1484 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11142 | Mo | 1484 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11142 | Mo | 1484 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11142 | Mo | 1484 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11142 | Mo | 1484 | y | m06-2x | cpu | run |  |  |  |  |

### shard t56_rev_xx1119

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1119 | Y | 1361 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1119 | Y | 1361 | y | pbe | cpu | run |  |  |  |  |
| rev_xx1119 | Y | 1361 | y | tpss | cpu | run |  |  |  |  |
| rev_xx1119 | Y | 1361 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx1119 | Y | 1361 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1119 | Y | 1361 | y | m06-2x | cpu | run |  |  |  |  |

### shard t57_rev_xx1116

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1116 | Y | 1341 | y | svwn | cpu | run |  |  |  |  |
| rev_xx1116 | Y | 1341 | y | pbe | cpu | run |  |  |  |  |
| rev_xx1116 | Y | 1341 | y | tpss | cpu | run |  |  |  |  |
| rev_xx1116 | Y | 1341 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx1116 | Y | 1341 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1116 | Y | 1341 | y | m06-2x | cpu | run |  |  |  |  |

### shard t58_rev_xx1111

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1111 | Y | 2055 | y | pbe | cpu | run |  |  |  |  |

### shard t59_rev_xx1115

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1115 | Y | 2272 | y | b3lyp | cpu | run |  |  |  |  |

### shard t60_rev_xx11160

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11160 | W | 2767 | y | pbe | cpu | run |  |  |  |  |

### shard t61_rev_xx11160

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11160 | W | 2767 | y | tpss | cpu | run |  |  |  |  |

### shard t62_Sc2SC76

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| Sc2SC76 | Sc | 2483 | - | m06-2x | cpu | run |  |  |  |  |

### shard t63_rev_xx1111

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1111 | Y | 2055 | y | svwn | cpu | run |  |  |  |  |

### shard t64_rev_xx11136

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11136 | Cr | 1795 | - | pbe0 | cpu | run |  |  |  |  |

### shard t65_rev_xx11113

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11113 | W | 1530 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11113 | W | 1530 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11113 | W | 1530 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11113 | W | 1530 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11113 | W | 1530 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11113 | W | 1530 | y | m06-2x | cpu | run |  |  |  |  |

### shard t66_rev_xx11136

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11136 | Cr | 1795 | - | m06-2x | cpu | run |  |  |  |  |

### shard t67_rev_xx11145

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11145 | Mo | 2480 | y | b3lyp | cpu | run |  |  |  |  |

### shard t68_rev_xx11151

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11151 | W | 1427 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11151 | W | 1427 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11151 | W | 1427 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11151 | W | 1427 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11151 | W | 1427 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11151 | W | 1427 | y | m06-2x | cpu | run |  |  |  |  |

### shard t69_rev_xx11145

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11145 | Mo | 2480 | y | pbe0 | cpu | run |  |  |  |  |

### shard t70_rev_xx11185

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11185 | Mo | 1376 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11185 | Mo | 1376 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11185 | Mo | 1376 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11185 | Mo | 1376 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11185 | Mo | 1376 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11185 | Mo | 1376 | y | m06-2x | cpu | run |  |  |  |  |

### shard t71_rev_xx11170

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11170 | Mo | 1349 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11170 | Mo | 1349 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11170 | Mo | 1349 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11170 | Mo | 1349 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11170 | Mo | 1349 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11170 | Mo | 1349 | y | m06-2x | cpu | run |  |  |  |  |

### shard t72_rev_xx11145

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11145 | Mo | 2480 | y | m06-2x | cpu | run |  |  |  |  |

### shard t73_rev_xx11145

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11145 | Mo | 2480 | y | tpss | cpu | run |  |  |  |  |

### shard t74_rev_xx11179

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11179 | W | 1952 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11179 | W | 1952 | y | m06-2x | cpu | run |  |  |  |  |

### shard t75_rev_xx1114

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1114 | La | 1959 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx1114 | La | 1959 | y | m06-2x | cpu | run |  |  |  |  |

### shard t76_rev_xx1111

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1111 | Y | 2055 | y | tpss | cpu | run |  |  |  |  |

### shard t77_dipt2

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| dipt2 | Pt | 1798 | y | pbe0 | cpu | run |  |  |  |  |
| dipt2 | Pt | 1798 | y | m06-2x | cpu | run |  |  |  |  |

### shard t78_rev_xx1113

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1113 | Sc | 1233 | - | svwn | cpu | run |  |  |  |  |
| rev_xx1113 | Sc | 1233 | - | pbe | cpu | run |  |  |  |  |
| rev_xx1113 | Sc | 1233 | - | tpss | cpu | run |  |  |  |  |
| rev_xx1113 | Sc | 1233 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx1113 | Sc | 1233 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx1113 | Sc | 1233 | - | m06-2x | cpu | run |  |  |  |  |

### shard t79_rev_xx11195

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11195 | W | 1330 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11195 | W | 1330 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11195 | W | 1330 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11195 | W | 1330 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11195 | W | 1330 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11195 | W | 1330 | y | m06-2x | cpu | run |  |  |  |  |

### shard t80_rev_xx11124

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11124 | W | 1986 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11124 | W | 1986 | y | m06-2x | cpu | run |  |  |  |  |

### shard t81_rev_xx11174

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11174 | Mo | 1315 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11174 | Mo | 1315 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11174 | Mo | 1315 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11174 | Mo | 1315 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11174 | Mo | 1315 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11174 | Mo | 1315 | y | m06-2x | cpu | run |  |  |  |  |

### shard t82_rev_xx11125

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11125 | Mo | 1741 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11125 | Mo | 1741 | y | m06-2x | cpu | run |  |  |  |  |

### shard t83_rev_xx11120

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11120 | W | 1937 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11120 | W | 1937 | y | m06-2x | cpu | run |  |  |  |  |

### shard t84_rev_xx11149

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11149 | Cr | 1036 | - | svwn | cpu | run |  |  |  |  |
| rev_xx11149 | Cr | 1036 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11149 | Cr | 1036 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11149 | Cr | 1036 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11149 | Cr | 1036 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11149 | Cr | 1036 | - | m06-2x | cpu | run |  |  |  |  |

### shard t85_rev_xx11169

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11169 | Mo | 1213 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11169 | Mo | 1213 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11169 | Mo | 1213 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11169 | Mo | 1213 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11169 | Mo | 1213 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11169 | Mo | 1213 | y | m06-2x | cpu | run |  |  |  |  |

### shard t86_rev_xx11114

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11114 | W | 1255 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11114 | W | 1255 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11114 | W | 1255 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11114 | W | 1255 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11114 | W | 1255 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11114 | W | 1255 | y | m06-2x | cpu | run |  |  |  |  |

### shard t87_rev_xx1115

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx1115 | Y | 2272 | y | tpss | cpu | run |  |  |  |  |

### shard t88_FeBF4

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| FeBF4 | Fe | 1145 | - | b3lyp | cpu | run |  |  |  |  |
| FeBF4 | Fe | 1145 | - | pbe0 | cpu | run |  |  |  |  |

### shard t89_rev_xx11168

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11168 | Cr | 1162 | - | svwn | cpu | run |  |  |  |  |
| rev_xx11168 | Cr | 1162 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11168 | Cr | 1162 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11168 | Cr | 1162 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11168 | Cr | 1162 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11168 | Cr | 1162 | - | m06-2x | cpu | run |  |  |  |  |

### shard t90_rev_xx11106

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11106 | W | 1197 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11106 | W | 1197 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11106 | W | 1197 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11106 | W | 1197 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11106 | W | 1197 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11106 | W | 1197 | y | m06-2x | cpu | run |  |  |  |  |

### shard t91_rev_xx11162

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11162 | Mo | 1114 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11162 | Mo | 1114 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11162 | Mo | 1114 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11162 | Mo | 1114 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11162 | Mo | 1114 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11162 | Mo | 1114 | y | m06-2x | cpu | run |  |  |  |  |

### shard t92_rev_xx11107

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11107 | W | 1209 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11107 | W | 1209 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11107 | W | 1209 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11107 | W | 1209 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11107 | W | 1209 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11107 | W | 1209 | y | m06-2x | cpu | run |  |  |  |  |

### shard t93_rev_xx11143

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11143 | Cr | 1113 | - | svwn | cpu | run |  |  |  |  |
| rev_xx11143 | Cr | 1113 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11143 | Cr | 1113 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11143 | Cr | 1113 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11143 | Cr | 1113 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11143 | Cr | 1113 | - | m06-2x | cpu | run |  |  |  |  |

### shard t94_rev_xx11186

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11186 | Cr | 1002 | - | svwn | cpu | run |  |  |  |  |
| rev_xx11186 | Cr | 1002 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11186 | Cr | 1002 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11186 | Cr | 1002 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11186 | Cr | 1002 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11186 | Cr | 1002 | - | m06-2x | cpu | run |  |  |  |  |

### shard t95_rev_xx11140

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11140 | W | 1245 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11140 | W | 1245 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11140 | W | 1245 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11140 | W | 1245 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11140 | W | 1245 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11140 | W | 1245 | y | m06-2x | cpu | run |  |  |  |  |

### shard t96_rev_xx11189

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11189 | Cr | 1046 | - | svwn | cpu | run |  |  |  |  |
| rev_xx11189 | Cr | 1046 | - | pbe | cpu | run |  |  |  |  |
| rev_xx11189 | Cr | 1046 | - | tpss | cpu | run |  |  |  |  |
| rev_xx11189 | Cr | 1046 | - | b3lyp | cpu | run |  |  |  |  |
| rev_xx11189 | Cr | 1046 | - | pbe0 | cpu | run |  |  |  |  |
| rev_xx11189 | Cr | 1046 | - | m06-2x | cpu | run |  |  |  |  |

### shard t97_rev_xx11150

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11150 | Mo | 1195 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11150 | Mo | 1195 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11150 | Mo | 1195 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11150 | Mo | 1195 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11150 | Mo | 1195 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11150 | Mo | 1195 | y | m06-2x | cpu | run |  |  |  |  |

### shard t98_rev_xx11176

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| rev_xx11176 | Mo | 1065 | y | svwn | cpu | run |  |  |  |  |
| rev_xx11176 | Mo | 1065 | y | pbe | cpu | run |  |  |  |  |
| rev_xx11176 | Mo | 1065 | y | tpss | cpu | run |  |  |  |  |
| rev_xx11176 | Mo | 1065 | y | b3lyp | cpu | run |  |  |  |  |
| rev_xx11176 | Mo | 1065 | y | pbe0 | cpu | run |  |  |  |  |
| rev_xx11176 | Mo | 1065 | y | m06-2x | cpu | run |  |  |  |  |

### shard t99_suzukicat

| system | metal | nao | ECP | xc | dev | planned | E_tot | cyc | wall | note |
|---|---|---|---|---|---|---|---|---|---|---|
| suzukicat | Pd | 2005 | y | m06-2x | cpu | run |  |  |  |  |

