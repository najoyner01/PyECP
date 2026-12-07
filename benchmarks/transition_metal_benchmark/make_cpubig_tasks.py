#!/usr/bin/env python
"""Build the task table for shard group `cpubig`: the CPU leg of every
Microsoft TM system above the 1000 AO cap.

    python make_cpubig_tasks.py            # writes tasks_cpubig.tsv, prints plan

WHY THIS EXISTS. The headline figure (make_speedup_figure.py) plots GPU/CPU
speedup against AO count and claims the speedup grows with size -- but the
CPU reference stops at 992 AO, so the 64 largest systems (1002-2767 AO) have
no pair and are absent from the plot that makes the claim. PLAN.md section 2
deferred them as "~930 node-hours for pairs nobody needs"; that call has been
reversed and they are now owed.

WHAT IS OWED. A pair needs a *converged plain* record on both devices. The
GPU plain sweep (shard group `gpu`) is complete, so for every system above
1000 AO we know which functionals converged on the GPU. Only those are run
here. The points whose GPU plain run hit max_cycle cannot become a pair no
matter what the CPU does, and at 2000+ AO a 100-cycle CPU run is a day of
node time for a row the figure must exclude anyway. They are listed in the
header of tasks_cpubig.tsv as DEFERRED and can be added back with a second
table if someone wants the "CPU also failed" record.

HOW TASKS ARE CUT. One task per system, same methodology as shard group
`cpu`: plain first-order RKS, 16 threads, exclusive node, GPU-node CPU
(the EPYC 7763 every existing pair was measured on). A system whose estimate
exceeds MAX_EST_H is split by functional into several tasks so that no task
can outrun the 48 h QOS ceiling even if the estimate is off by ~2x. Each
task writes its own results file; nothing is shared.

COST MODEL. Per-cycle CPU wall fitted here, log-log, on the converged CPU
records of shard group `cpu` (367-992 AO; n~240 pure, n~260 hybrid), then
multiplied by the GPU plain cycle count of the same point as the cycles
proxy. Max residual of that fit is ~1.7x; it extrapolates 2.8x in AO above
its range, so the wall buckets below carry ~2x margin on top of it.

The TSV is read at run time by run_bench_cpubig.sbatch. Do NOT regenerate it
while cpubig tasks are queued or running; the row numbering is the array
index. (Every task also stamps `only`/`functionals` into its manifest and
results meta, so provenance survives even if the table is later rebuilt.)
"""

import collections
import glob
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FUNCS = ['svwn', 'pbe', 'tpss', 'b3lyp', 'pbe0', 'm06-2x']
HYBRIDS = {'b3lyp', 'pbe0', 'm06-2x'}
NAO_CAP = 1000          # the `cpu` group's --max-nao-cpu; cpubig starts above it
# Split a system across tasks above this estimate. 12 h keeps every
# splittable task inside a 24 h request even at ~2x the estimate; 48 h
# requests sit behind any maintenance reservation (the 2026-11-11 one is
# seven days) and backfill poorly, so only single functionals that are
# themselves >12 h end up in the 48 h bucket.
MAX_EST_H = 12.0
WALL_BUCKETS = [        # (estimate ceiling in h, -t to submit with)
    (5.0, '12:00:00'),
    (12.0, '24:00:00'),
    (math.inf, '48:00:00'),
]
OUT_TSV = os.path.join(HERE, 'tasks_cpubig.tsv')


def load_plain(pattern):
    """{(uid, xc): record} from plain-SCF run records, last record wins."""
    recs = {}
    for path in sorted(glob.glob(os.path.join(HERE, pattern))):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get('kind') != 'run' or r.get('skipped') or r.get('error'):
                    continue
                if r.get('scf_opts'):
                    continue
                recs[(r['formula'], r['xc'])] = r
    return recs


def fit_per_cycle(cpu_recs):
    """(prefactor, exponent) for t_per_cycle = a * nao**b, pure and hybrid."""
    out = {}
    for hyb in (False, True):
        xs, ys = [], []
        for r in cpu_recs.values():
            if (r['xc'] in HYBRIDS) != hyb or not r.get('converged') \
                    or not r.get('cycles'):
                continue
            xs.append(math.log(r['nao']))
            ys.append(math.log(r['wall'] / r['cycles']))
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        b = (sum((x - mx) * (y - my) for x, y in zip(xs, ys))
             / sum((x - mx) ** 2 for x in xs))
        a = math.exp(my - b * mx)
        resid = max(abs(y - (math.log(a) + b * x)) for x, y in zip(xs, ys))
        out[hyb] = (a, b, n, math.exp(resid))
    return out


def wall_for(est_h):
    for ceiling, wall in WALL_BUCKETS:
        if est_h <= ceiling:
            return wall
    raise AssertionError


def main():
    gpu = load_plain('results_microsoft_gpu_s*.jsonl')
    cpu = load_plain('results_microsoft_cpu_s*.jsonl')
    if not gpu or not cpu:
        sys.exit('need the gpu and cpu shard results on disk first')
    fit = fit_per_cycle(cpu)

    def est_s(xc, nao, cycles):
        a, b, _, _ = fit[xc in HYBRIDS]
        return a * nao ** b * cycles

    # systems above the cap, from the GPU sweep (which covered all 112)
    by_sys = collections.defaultdict(dict)
    for (uid, xc), r in gpu.items():
        if r['nao'] > NAO_CAP:
            by_sys[uid][xc] = r

    tasks, deferred = [], []
    for uid in sorted(by_sys, key=lambda u: next(iter(by_sys[u].values()))['nao']):
        rs = by_sys[uid]
        nao = next(iter(rs.values()))['nao']
        natm = next(iter(rs.values()))['natm']
        runnable = []
        for xc in FUNCS:
            r = rs.get(xc)
            if r is None:
                deferred.append((uid, nao, xc, 'no GPU plain record'))
                continue
            if not r['converged']:
                deferred.append((uid, nao, xc,
                                 f'GPU plain NOT converged at {r["cycles"]} cyc'))
                continue
            runnable.append((xc, r['cycles'], est_s(xc, nao, r['cycles']) / 3600))
        # greedy split in FUNCS order; a single functional over the cap
        # still gets its own task (nothing finer than a functional exists)
        chunk, chunk_h = [], 0.0
        for xc, cyc, h in runnable:
            if chunk and chunk_h + h > MAX_EST_H:
                tasks.append((uid, nao, natm, chunk, chunk_h))
                chunk, chunk_h = [], 0.0
            chunk.append((xc, cyc, h))
            chunk_h += h
        if chunk:
            tasks.append((uid, nao, natm, chunk, chunk_h))

    # biggest first: lower array indices are dispatched first within a
    # submission, and the long tasks are the ones that set the finish time
    tasks.sort(key=lambda t: -t[4])

    total_h = sum(t[4] for t in tasks)
    n_pts = sum(len(t[3]) for t in tasks)
    stamp = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    with open(OUT_TSV, 'w') as fh:
        fh.write(f'# cpubig task table, written {stamp} by make_cpubig_tasks.py\n')
        fh.write(f'# {len(tasks)} tasks, {n_pts} CPU points over {len(by_sys)} '
                 f'systems > {NAO_CAP} AO, est. {total_h:.0f} node-h total\n')
        for hyb, (a, b, n, mr) in fit.items():
            fh.write(f'# cost fit {"hybrid" if hyb else "pure  "}: '
                     f't/cycle = {a:.3e} * nao^{b:.3f}  (n={n}, max resid x{mr:.2f})\n')
        fh.write(f'# cycles proxy: GPU plain cycle count of the same point; '
                 f'split above {MAX_EST_H:g} h est.\n')
        fh.write(f'# DEFERRED ({len(deferred)} points, GPU plain did not converge '
                 f'-> cannot pair; not run here):\n')
        for uid, nao, xc, why in deferred:
            fh.write(f'#   {uid:14s} {nao:5d} {xc:7s} {why}\n')
        fh.write('# columns: task uid nao natm functionals(csv) '
                 'gpu_cycles(csv) est_h wall\n')
        for i, (uid, nao, natm, chunk, h) in enumerate(tasks, 1):
            fh.write('\t'.join([
                str(i), uid, str(nao), str(natm),
                ','.join(xc for xc, _, _ in chunk),
                ','.join(str(c) for _, c, _ in chunk),
                f'{h:.1f}', wall_for(h)]) + '\n')

    print(f'wrote {OUT_TSV}')
    print(f'{len(tasks)} tasks, {n_pts} points, {len(by_sys)} systems, '
          f'est. {total_h:.0f} node-h; {len(deferred)} points deferred '
          f'({sum(est_s(xc, nao, 100) for _, nao, xc, _ in deferred)/3600:.0f} '
          f'node-h they would have cost at 100 cycles)')
    for hyb, (a, b, n, mr) in fit.items():
        print(f'  fit {"hybrid" if hyb else "pure"}: {a:.3e} * nao^{b:.3f} '
              f'(n={n}, max resid x{mr:.2f})')
    print('\n task  uid            nao  functionals                       est_h  wall')
    for i, (uid, nao, natm, chunk, h) in enumerate(tasks, 1):
        print(f'  {i:3d}  {uid:14s} {nao:5d}  '
              f'{",".join(xc for xc, _, _ in chunk):32s} {h:5.1f}  {wall_for(h)}')

    print('\nsubmit from the repo root, one array per wall bucket:')
    walls = [wall_for(t[4]) for t in tasks]
    start = 0
    while start < len(walls):
        end = start
        while end + 1 < len(walls) and walls[end + 1] == walls[start]:
            end += 1
        n_b = end - start + 1
        h_b = sum(t[4] for t in tasks[start:end + 1])
        print(f'  sbatch -t {walls[start]} --array={start+1}-{end+1} '
              f'benchmarks/transition_metal_benchmark/run_bench_cpubig.sbatch'
              f'   # {n_b} tasks, est. {h_b:.0f} node-h')
        start = end + 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
