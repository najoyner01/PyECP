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

"""Turn run_bench.py's JSONL into markdown tables, a CSV and figures.

    python make_report.py                              # ./results_microsoft.jsonl
    python make_report.py --results other.jsonl --prefix run2

Outputs next to the results file: <prefix>.md, <prefix>.csv, <prefix>.png/.pdf.

Loading and GPU/CPU pairing are imported from
`../inorganic_benchmark/make_report.py` so the record format stays shared.
The tables here group by metal and sort by AO count (there is one basis and
one compound per row), and add a section the ladder report does not have: the
gpu4pyscf GPU wall time next to Microsoft's Accelerated-DFT wall time for the
same geometry. That comparison is indicative only -- different hardware,
def2-TZVPP vs def2-TZVP, gridLevel 4 vs (75,302), conv 1e-8 vs 1e-9 -- and is
labelled as such in the report.
"""

import argparse
import os
import sys
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
INORG = os.path.join(os.path.dirname(HERE), 'inorganic_benchmark')
sys.path.insert(0, INORG)
from make_report import load, pair_runs, fmt, pair, conv_cell, failures, \
    DE_TOL, PUB_RC, _bold_ticks  # noqa: E402

BLOCK_ORDER = {'3d': 0, '4d': 1, '5d': 2}
Z = {'Sc': 21, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Y': 39, 'Mo': 42, 'Ru': 44,
     'Rh': 45, 'Pd': 46, 'La': 57, 'W': 74, 'Pt': 78}
LABEL = {'svwn': 'SVWN', 'pbe': 'PBE', 'tpss': 'TPSS', 'b3lyp': 'B3LYP',
         'pbe0': 'PBE0', 'm06-2x': 'M06-2X'}
PALETTE = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00', '#56B4E9']
MARKERS = ['o', 's', '^', 'D', 'v', 'P']


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', default=os.path.join(HERE, 'results_microsoft.jsonl'))
    p.add_argument('--prefix', default='report_microsoft')
    p.add_argument('--no-plot', action='store_true')
    return p.parse_args(argv)


def enrich(rows, runs):
    """Copy the per-system extras (compound, block, Microsoft numbers) that
    pair_runs() does not carry onto the paired rows."""
    extra = {}
    for rec in runs:
        extra.setdefault(rec['formula'], {
            k: rec.get(k) for k in ('compound', 'block', 'coordination_number',
                                    'first_shell', 'ms_nbasis_tzvpp',
                                    'ms_wb97x_time', 'ms_wb97x_cycles',
                                    'ms_m062x_time', 'ms_m062x_cycles',
                                    'ms_m062x_e')})
    for r in rows:
        r.update(extra.get(r['formula'], {}))
    rows.sort(key=lambda r: (Z.get(r['element'], 99), r['nao'], r['formula']))
    return rows


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else None


def write_csv(path, rows):
    import csv
    cols = ['element', 'block', 'formula', 'compound', 'natm', 'nao',
            'coordination_number', 'first_shell', 'basis', 'xc',
            'gpu_e', 'cpu_e', 'dE', 'gpu_t', 'cpu_t', 'speedup',
            'gpu_cycles', 'cpu_cycles', 'gpu_conv', 'cpu_conv',
            'gpu_ngrids', 'cpu_ngrids', 'gpu_error', 'cpu_error', 'cpu_skipped',
            'ms_nbasis_tzvpp', 'ms_wb97x_time', 'ms_wb97x_cycles',
            'ms_m062x_time', 'ms_m062x_cycles', 'ms_m062x_e']
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def markdown(meta, rows, functionals, png_name):
    out = []
    A = out.append
    systems = list(OrderedDict.fromkeys(r['formula'] for r in rows))
    metals = list(OrderedDict.fromkeys(r['element'] for r in rows))
    paired = [r for r in rows if 'speedup' in r]
    capped = {r['formula'] for r in rows if r.get('cpu_skipped')}

    A('# Microsoft TM set: GPU4PySCF vs PySCF single points\n')
    A(f'{len(systems)} transition-metal complexes ({len(metals)} metals) from '
      f'the Microsoft Accelerated-DFT test set at their upstream geometries, '
      f'{min(r["nao"] for r in rows)}-{max(r["nao"] for r in rows)} AO at '
      f'`{meta.get("basis")}`, {len(functionals)} functionals. The CPU leg ran '
      f'on {len(systems) - len(capped)} of them (AO cap '
      f'`{meta.get("max_nao_cpu")}`); the GPU ran all of them.\n')
    A('> [!NOTE]')
    A('> All neutral closed-shell RKS, as in the upstream set. Both devices see '
      'identical coordinates, basis, ECP, grid and threshold, so GPU/CPU '
      'comparisons are exact. The Microsoft timings quoted in the last section '
      'are from different hardware, def2-TZVPP, gridLevel 4 and conv 1e-8, and '
      'are indicative only.\n')

    A('## Settings\n')
    A('| key | value |')
    A('|---|---|')
    for key in ('systems', 'basis', 'grid', 'conv_tol', 'max_cycle',
                'density_fit', 'auxbasis', 'max_nao_cpu', 'cpu_threads',
                'repeat', 'gpu', 'contract_engine', 'cupy', 'pyscf',
                'gpu4pyscf', 'git_commit', 'hostname', 'slurm_job_id',
                'timestamp'):
        if meta.get(key) is not None:
            A(f'| {key} | `{meta[key]}` |')
    A(f'| functionals | `{" ".join(functionals)}` |')
    A('')
    A('CPU references are built fresh from the Mole (`pyscf.dft.RKS`), never '
      'via `to_cpu()` of a converged GPU object.\n')

    fails = failures(rows)
    A('## Failures\n')
    if not fails:
        A('None: every attempted run converged.\n')
    else:
        A(f'{len(fails)} device-runs errored or hit the cycle cap.\n')
        A('| device | metal | id | compound | functional | nao | cyc | note |')
        A('|---|---|---|---|---|---:|---:|---|')
        for row, dev in sorted(fails, key=lambda rd: (rd[1], rd[0]['nao'])):
            err = row.get(f'{dev}_error')
            A(f'| **{dev.upper()}** | {row["element"]} | {row["formula"]} '
              f'| {row.get("compound")} | {row["xc"]} | {row["nao"]} '
              f'| {fmt(row.get(f"{dev}_cycles"), "d")} '
              f'| {"`" + err[:60] + "`" if err else "hit cycle cap"} |')
        A('')

    A('## GPU vs CPU energy agreement\n')
    A(f'Worst |E_GPU - E_CPU| across functionals per paired system. '
      f'Threshold {DE_TOL:g} Ha.\n')
    A('| metal | id | compound | natm | nao | max abs dE (Ha) | worst functional | status |')
    A('|---|---|---|---:|---:|---:|---|---|')
    for uid in systems:
        sub = [r for r in rows if r['formula'] == uid and 'dE' in r]
        if not sub:
            continue
        w = max(sub, key=lambda r: r['dE'])
        A(f'| {w["element"]} | {uid} | {w.get("compound")} | {w["natm"]} '
          f'| {w["nao"]} | {w["dE"]:.2e} | {w["xc"]} '
          f'| {"ok" if w["dE"] < DE_TOL else "**CHECK**"} |')
    A('')

    A('## Speedup (CPU wall time / GPU wall time)\n')
    A(f'CPU at {meta.get("cpu_threads")} threads, single GPU. Systems above '
      f'the AO cap show `--` on the CPU side.\n')
    A('| metal | id | compound | nao | ' + ' | '.join(functionals) + ' | mean |')
    A('|---|---|---|---:|' + '---:|' * (len(functionals) + 1))
    for uid in systems:
        sub = {r['xc']: r for r in rows if r['formula'] == uid}
        any_r = next(iter(sub.values()))
        sp = [sub[xc]['speedup'] for xc in functionals
              if xc in sub and 'speedup' in sub[xc]]
        cells = [fmt(sub.get(xc, {}).get('speedup'), '.2f') for xc in functionals]
        A(f'| {any_r["element"]} | {uid} | {any_r.get("compound")} | {any_r["nao"]} | '
          + ' | '.join(cells) + f' | {fmt(sum(sp)/len(sp) if sp else None, ".2f")} |')
    A('')
    if paired:
        A('Median speedup by functional over the paired systems:\n')
        A('| functional | n | median | min | max |')
        A('|---|---:|---:|---:|---:|')
        for xc in functionals:
            v = [r['speedup'] for r in paired if r['xc'] == xc]
            if v:
                A(f'| {xc} | {len(v)} | {median(v):.2f} | {min(v):.2f} | {max(v):.2f} |')
        A('')

    A('## Wall time, cycles and grid\n')
    A('`gpu/cpu` per cell. Wall time in seconds; `cyc` is SCF iterations; '
      '`ngrids` the realized grid-point count.\n')
    A('| metal | id | nao | functional | wall (s) | cyc | converged | ngrids |')
    A('|---|---|---:|---|---|---|---|---|')
    for r in rows:
        A(f'| {r["element"]} | {r["formula"]} | {r["nao"]} | {r["xc"]} '
          f'| {pair(r, "t", ".2f")} | {pair(r, "cycles", "d")} '
          f'| {conv_cell(r)} | {pair(r, "ngrids", "d")} |')
    A('')

    A('## GPU wall time vs Microsoft Accelerated-DFT\n')
    A('Microsoft ran the same geometries with wB97X and M06-2X at def2-TZVPP '
      '(gridLevel 4, conv 1e-8) on their cloud GPUs. Shown here: the '
      'gpu4pyscf M06-2X wall time at `' + str(meta.get('basis')) + '` against '
      'the Microsoft M06-2X and wB97X times, and the gpu4pyscf M06-2X energy '
      'against theirs (different basis, so only a sanity check on the '
      'geometry/charge/spin, not an accuracy comparison).\n')
    A('| metal | id | compound | nao (TZVP) | nbf (MS, TZVPP) | gpu4pyscf M06-2X (s) '
      '| MS M06-2X (s) | MS wB97X (s) | ratio MS/gpu4pyscf (M06-2X) | cyc gpu4pyscf/MS | dE M06-2X (Ha) |')
    A('|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|')
    ratios = []
    for r in rows:
        if r['xc'] != 'm06-2x' or 'gpu_t' not in r:
            continue
        ms_t = r.get('ms_m062x_time')
        ratio = ms_t / r['gpu_t'] if ms_t else None
        if ratio:
            ratios.append(ratio)
        dE = (abs(r['gpu_e'] - r['ms_m062x_e'])
              if r.get('ms_m062x_e') is not None and 'gpu_e' in r else None)
        A(f'| {r["element"]} | {r["formula"]} | {r.get("compound")} | {r["nao"]} '
          f'| {fmt(r.get("ms_nbasis_tzvpp"), "d")} | {r["gpu_t"]:.1f} '
          f'| {fmt(ms_t, ".1f")} | {fmt(r.get("ms_wb97x_time"), ".1f")} '
          f'| {fmt(ratio, ".2f")} | {fmt(r.get("gpu_cycles"), "d")}/'
          f'{fmt(r.get("ms_m062x_cycles"), "d")} | {fmt(dE, ".3f")} |')
    A('')
    if ratios:
        A(f'Median Microsoft/gpu4pyscf M06-2X wall-time ratio over '
          f'{len(ratios)} systems: {median(ratios):.2f} '
          f'(min {min(ratios):.2f}, max {max(ratios):.2f}). Above 1 means '
          f'gpu4pyscf was faster in wall-clock terms, with the caveats above.\n')

    if png_name:
        A('## Figures\n')
        A(f'![benchmark]({png_name})\n')
    return '\n'.join(out) + '\n'


def plot(rows, functionals, path):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print('matplotlib not installed -- skipping figures', file=sys.stderr)
        return None
    colors = {xc: PALETTE[i % len(PALETTE)] for i, xc in enumerate(functionals)}
    with plt.rc_context(PUB_RC):
        fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
        # (a) wall time vs nao, GPU all systems, CPU paired, B3LYP
        ax = axes[0]
        xc = 'b3lyp' if 'b3lyp' in functionals else functionals[0]
        sub = [r for r in rows if r['xc'] == xc]
        for dev, mk, lab in (('gpu', 'o', 'GPU'), ('cpu', 's', 'CPU (16 thr)')):
            pts = sorted((r['nao'], r[f'{dev}_t']) for r in sub if f'{dev}_t' in r)
            if pts:
                ax.plot(*zip(*pts), marker=mk, ls='none', ms=6, color=colors[xc],
                        alpha=1.0 if dev == 'gpu' else 0.6, label=lab)
        ms = sorted((r['nao'], r['ms_m062x_time']) for r in rows
                    if r['xc'] == 'm06-2x' and r.get('ms_m062x_time'))
        if ms:
            ax.plot(*zip(*ms), marker='x', ls='none', ms=6, color='#555555',
                    label='Microsoft M06-2X/TZVPP')
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Number of atomic orbitals'); ax.set_ylabel('SCF wall time (s)')
        ax.set_title(f'(a)  {LABEL.get(xc, xc)} wall time vs size', loc='left')
        ax.legend(); _bold_ticks(ax)
        # (b) speedup vs nao per functional
        ax = axes[1]
        for i, xc in enumerate(functionals):
            pts = sorted((r['nao'], r['speedup']) for r in rows
                         if r['xc'] == xc and 'speedup' in r)
            if pts:
                ax.plot(*zip(*pts), marker=MARKERS[i % 6], ls='-', ms=5, lw=1.5,
                        color=colors[xc], label=LABEL.get(xc, xc))
        ax.axhline(1.0, color='k', lw=1.5, zorder=0)
        ax.set_xscale('log'); ax.set_yscale('log')
        ax.set_xlabel('Number of atomic orbitals'); ax.set_ylabel('Speedup  t(CPU)/t(GPU)')
        ax.set_title('(b)  GPU speedup vs size (paired systems)', loc='left')
        ax.legend(ncol=2); _bold_ticks(ax)
        # (c) GPU wall time per metal (box), B3LYP
        ax = axes[2]
        xc = 'b3lyp' if 'b3lyp' in functionals else functionals[0]
        metals = list(OrderedDict.fromkeys(r['element'] for r in rows))
        data = [[r['gpu_t'] for r in rows if r['xc'] == xc and r['element'] == m
                 and 'gpu_t' in r] for m in metals]
        keep = [(m, d) for m, d in zip(metals, data) if d]
        if keep:
            ax.boxplot([d for _, d in keep], tick_labels=[f'{m}\n(n={len(d)})' for m, d in keep])
        ax.set_yscale('log'); ax.set_ylabel('GPU wall time (s)')
        ax.set_title(f'(c)  {LABEL.get(xc, xc)} GPU wall time by metal', loc='left')
        _bold_ticks(ax)
        fig.tight_layout()
        fig.savefig(path, dpi=300)
        fig.savefig(os.path.splitext(path)[0] + '.pdf')
        plt.close(fig)
    print(f'wrote {path}')
    return path


def main(argv=None):
    args = parse_args(argv)
    if not os.path.exists(args.results):
        sys.exit(f'no results file at {args.results} -- run run_bench.py first')
    meta, runs = load(args.results)
    if not runs:
        sys.exit(f'{args.results} contains no run records')
    rows = enrich(pair_runs(runs), runs)
    functionals = meta.get('functionals') or list(
        OrderedDict.fromkeys(r['xc'] for r in rows))

    outdir = os.path.dirname(os.path.abspath(args.results))
    csv_path = os.path.join(outdir, f'{args.prefix}.csv')
    md_path = os.path.join(outdir, f'{args.prefix}.md')
    png_path = os.path.join(outdir, f'{args.prefix}.png')
    write_csv(csv_path, rows)
    print(f'wrote {csv_path}')
    png = None if args.no_plot else plot(rows, functionals, png_path)
    with open(md_path, 'w') as fh:
        fh.write(markdown(meta, rows, functionals,
                          os.path.basename(png) if png else None))
    print(f'wrote {md_path}')
    paired = [r for r in rows if 'speedup' in r]
    if paired:
        sp = sorted(r['speedup'] for r in paired)
        print(f'{len(paired)} paired runs | speedup median {median(sp):.2f}x, '
              f'min {sp[0]:.2f}x, max {sp[-1]:.2f}x')
    fails = failures(rows)
    print(f'{len(fails)} failures' if fails else 'no failures')
    return 0


if __name__ == '__main__':
    sys.exit(main())
