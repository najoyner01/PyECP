#!/usr/bin/env python
# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convergence summary for the single-system Cr runners.

`make_report.py` answers "how much faster is the GPU"; this answers the
different question those two jobs exist to settle: for each functional, did
any pass converge, and do the two devices then agree?

    python summarize_hard.py --results results_cr11118.jsonl

For every (functional, device) it prints each pass -- identified by its
`scf_opts` -- and then, per functional, the best converged energy on each
device and the GPU-CPU difference. A functional only counts as settled when
BOTH devices converged under some pass; the agreement is then real evidence
about the integrals, which a pair of non-converged trajectories never is.
"""

import argparse
import json
import os
import sys


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required=True,
                   help='a results_cr*.jsonl written by run_bench.py')
    p.add_argument('--tol', type=float, default=1e-6,
                   help='GPU-CPU agreement threshold in Hartree for the '
                        'verdict line (default 1e-6)')
    return p.parse_args(argv)


def opts_label(opts):
    """Short, stable name for a pass."""
    if not opts:
        return 'plain'
    if opts.get('second_order'):
        return 'newton'
    bits = []
    for k, short in (('damp', 'damp'), ('level_shift', 'shift'),
                     ('diis_start_cycle', 'diis'), ('init_guess', 'guess')):
        if k in opts:
            bits.append(f'{short}={opts[k]}')
    # max_cycle alone does not change the method, only how long it runs
    if not bits and 'max_cycle' in opts:
        return f'plain/mc{opts["max_cycle"]}'
    return ','.join(bits) if bits else 'plain'


def main(argv=None):
    args = parse_args(argv)
    if not os.path.exists(args.results):
        sys.exit(f'no such results file: {args.results}')

    runs = []
    for line in open(args.results):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get('kind') == 'run' and not rec.get('skipped'):
            runs.append(rec)

    if not runs:
        sys.exit(f'{args.results}: no run records')

    uids = sorted({r['formula'] for r in runs})
    print(f'{args.results}: {len(runs)} run records, system(s) '
          f'{", ".join(uids)}')

    # every pass, in the order the file records them
    order = []
    for r in runs:
        xc = r['xc']
        if xc not in order:
            order.append(xc)

    print()
    print(f'{"xc":8s} {"pass":22s} {"dev":3s} {"E_tot":>18s} '
          f'{"cyc":>5s} {"conv":>5s} {"wall(s)":>9s}')
    print('-' * 76)
    for xc in order:
        for r in [x for x in runs if x['xc'] == xc]:
            if r.get('error'):
                print(f'{xc:8s} {opts_label(r.get("scf_opts")):22s} '
                      f'{r["device"]:3s} {"FAILED":>18s} '
                      f'{"":>5s} {"":>5s} {"":>9s}  {r["error"][:40]}')
                continue
            print(f'{xc:8s} {opts_label(r.get("scf_opts")):22s} '
                  f'{r["device"]:3s} {r["e_tot"]:18.8f} '
                  f'{r["cycles"]:5d} {str(bool(r["converged"])):>5s} '
                  f'{r["wall"]:9.1f}')

    # verdict: per functional, best converged energy per device
    print()
    print('converged pairs (lowest converged energy per device):')
    print(f'{"xc":8s} {"E_gpu":>18s} {"E_cpu":>18s} {"dE":>12s}  verdict')
    print('-' * 76)
    n_settled = n_agree = 0
    for xc in order:
        best = {}
        for r in runs:
            if r['xc'] != xc or r.get('error') or not r.get('converged'):
                continue
            d = r['device']
            if d not in best or r['e_tot'] < best[d]['e_tot']:
                best[d] = r
        if 'gpu' in best and 'cpu' in best:
            n_settled += 1
            eg, ec = best['gpu']['e_tot'], best['cpu']['e_tot']
            de = eg - ec
            ok = abs(de) <= args.tol
            n_agree += ok
            note = 'agree' if ok else f'DISAGREE (> {args.tol:g})'
            # flag when the two devices got there under different passes
            lg = opts_label(best['gpu'].get('scf_opts'))
            lc = opts_label(best['cpu'].get('scf_opts'))
            if lg != lc:
                note += f' [gpu via {lg}, cpu via {lc}]'
            print(f'{xc:8s} {eg:18.8f} {ec:18.8f} {de:12.2e}  {note}')
        else:
            missing = [d for d in ('gpu', 'cpu') if d not in best]
            print(f'{xc:8s} {"":>18s} {"":>18s} {"":>12s}  '
                  f'UNSETTLED: no converged run on {", ".join(missing)}')

    print()
    print(f'{n_settled}/{len(order)} functionals converged on both devices; '
          f'{n_agree} of those agree to {args.tol:g} Ha')
    if n_settled < len(order):
        print('unsettled functionals need another pass -- raise --max-cycle, '
              'strengthen --damp/--level-shift, or rely on --second-order')
    return 0 if n_settled == len(order) == n_agree else 1


if __name__ == '__main__':
    sys.exit(main())
