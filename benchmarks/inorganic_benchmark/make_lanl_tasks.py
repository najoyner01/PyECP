#!/usr/bin/env python
"""Task table for the LANL f-block benchmark as a Slurm array: every system
paired on BOTH devices, PBE + PBE0 only.

    python make_lanl_tasks.py        # writes tasks_lanl.tsv, prints sbatch lines

WHY AN ARRAY. run_bench_lanl.sbatch is one serial 18 h job with the CPU leg
capped at 1800 AO (21 of 39 systems paired). The 2026-11-09 decision is:
every system gets a GPU/CPU pair, b3lyp is dropped to pay for it. 39 systems
x 2 functionals x 2 devices with DF-UKS up to 3747 AO does not fit one job,
so this cuts it into independent tasks, each with its own results file and
--resume.

HOW TASKS ARE CUT. There is no LANL timing data yet, so sizing is the
Microsoft-set CPU per-cycle fit (direct RKS, 367-992 AO) scaled to these AO
counts, with DF roughly cancelling the UKS doubling, at the 200-cycle LANL
cap. Rough, hence the buckets carry ~2x:

    nao <= 1800   one task per system, pbe AND pbe0, both devices   12 h
    1800 < nao <= 3000   one task per (system, functional)           24 h
    nao > 3000    one task per (system, functional)                  48 h

Inside a task run_bench.py loops functional -> device (gpu, then cpu), so a
task killed at the wall leaves complete pairs behind it and --resume picks
up the one in flight. Do not regenerate this table while lanl tasks are
queued: the array index is the row number.
"""

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import systems_lanl as L  # noqa: E402

FUNCS = ['pbe', 'pbe0']
BASIS = 'def2-tzvp'
OUT_TSV = os.path.join(HERE, 'tasks_lanl.tsv')
# (nao ceiling, split per functional?, wall)
BUCKETS = [(1800, False, '12:00:00'),
           (3000, True, '24:00:00'),
           (10 ** 9, True, '48:00:00')]


def bucket(nao):
    for ceil, split, wall in BUCKETS:
        if nao <= ceil:
            return split, wall
    raise AssertionError


def main():
    rows = []
    for e in L.SYSTEMS:
        mol = L.build_mol(e, BASIS)
        rows.append((e['uid'], mol.nao, mol.natm, e['spin'],
                     'yes' if L.scf_aids(e) else '-'))
    rows.sort(key=lambda r: -r[1])          # biggest first

    tasks = []
    for uid, nao, natm, spin, aids in rows:
        split, wall = bucket(nao)
        groups = [[xc] for xc in FUNCS] if split else [FUNCS]
        for xcs in groups:
            tasks.append((uid, nao, natm, spin, aids, xcs, wall))
    # keep wall buckets contiguous: 48 h, then 24 h, then 12 h
    order = {'48:00:00': 0, '24:00:00': 1, '12:00:00': 2}
    tasks.sort(key=lambda t: (order[t[6]], -t[1], t[0], t[5][0]))

    stamp = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    with open(OUT_TSV, 'w') as fh:
        fh.write(f'# lanl task table, written {stamp} by make_lanl_tasks.py\n')
        fh.write(f'# {len(tasks)} tasks over {len(rows)} systems; functionals '
                 f'{",".join(FUNCS)}; devices gpu+cpu in every task\n')
        fh.write('# columns: task uid nao natm 2S aids functionals(csv) wall\n')
        for i, (uid, nao, natm, spin, aids, xcs, wall) in enumerate(tasks, 1):
            fh.write('\t'.join([str(i), uid, str(nao), str(natm), str(spin),
                                aids, ','.join(xcs), wall]) + '\n')
    print(f'wrote {OUT_TSV}: {len(tasks)} tasks, {len(rows)} systems, '
          f'{sum(len(t[5]) for t in tasks) * 2} (system, xc, device) points')
    print('\n task  uid                         nao  2S aids  functionals  wall')
    for i, (uid, nao, natm, spin, aids, xcs, wall) in enumerate(tasks, 1):
        print(f'  {i:3d}  {uid:26s} {nao:5d}  {spin:2d} {aids:4s}  '
              f'{",".join(xcs):11s}  {wall}')

    print('\nsubmit (any cwd), one array per wall bucket:')
    walls = [t[6] for t in tasks]
    start = 0
    while start < len(walls):
        end = start
        while end + 1 < len(walls) and walls[end + 1] == walls[start]:
            end += 1
        print(f'  sbatch -t {walls[start]} --array={start+1}-{end+1} '
              f'benchmarks/inorganic_benchmark/run_bench_lanl_array.sbatch'
              f'   # {end-start+1} tasks')
        start = end + 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
