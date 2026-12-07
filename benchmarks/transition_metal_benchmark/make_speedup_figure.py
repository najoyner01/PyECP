#!/usr/bin/env python
"""AO count vs GPU/CPU speedup for the Microsoft TM benchmark.

    python make_speedup_figure.py                     # merged shard results
    python make_speedup_figure.py --results FILE ...  # explicit inputs

Writes figures/speedup_vs_nao.{png,pdf} and figures/speedup_vs_nao.csv.

WHAT IS PLOTTED. One point per (system, functional) where the plain GPU run
and the plain CPU run BOTH converged. Speedup is cpu_wall / gpu_wall on the
same molecule, same functional, same grid and conv_tol.

WHAT IS EXCLUDED, and why each exclusion is forced:

  - scf_opts non-empty. The `cr`, `cycle_extend` and `newton` groups raise
    max_cycle or switch on Newton/damping. run_bench.py stamps those records
    timing_comparable_to_plain_sweep=False; a Newton wall time against a
    plain wall time is not a speedup. Dropped on `if d.get('scf_opts')`.
  - either side non-converged. A run that stopped at the cycle cap did an
    arbitrary amount of work, so its wall time measures the cap, not the
    molecule.
  - no CPU partner. The CPU leg only ran on systems <=1000 AO (--max-nao-cpu),
    so the 64 larger systems have a GPU time and nothing to divide it by.
    This is why the x axis stops near 1000 AO and not at the set's 2767.

The axes are log-log because the relationship is a power law: a straight
line here is a fixed exponent in nao, and the two panels have visibly
different slopes. The fit drawn on each panel is one ordinary least squares
line through all of that panel's points in log-log space; its slope is
printed in the panel.

Panels split pure vs hybrid because that split, not system size, is the
dominant effect -- exact Hartree-Fock exchange is what narrows the GPU's
lead (see docs/microsoft-benchmark-df-exchange.md). Both panels share one y
scale so the gap between them is readable by eye.

Colors are the data-viz reference categorical palette. Scatter is graded on
the ALL-PAIRS CVD gate, not the adjacent-pair one, and only the first three
slots clear it -- so each panel is its own chart and assigns from the top of
the fixed order: slot 1 blue, slot 2 orange, slot 3 aqua. Running straight
through slots 1-6 across both panels was tried first and rejected on sight:
slot 4 yellow measures 2.11:1 on this surface and its marks disappeared into
the overplotted hybrid cloud. Per-panel legends plus the panel titles carry
the identity, which is the documented facet remedy past three series.

Validated all-pairs, light mode, #2a78d6/#eb6834/#1baf7a: lightness band,
chroma floor, CVD separation (worst dE 9.2 deutan) and normal-vision floor
(worst dE 24.0) all PASS; aqua contrast 2.74:1 raises the sub-3:1 WARN. The
documented relief for that WARN is visible labels or a table view, so this
script emits per-series direct labels AND the companion CSV; do not drop
either.
"""

import argparse
import csv
import glob
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))

PURE = ['svwn', 'pbe', 'tpss']
HYBRID = ['b3lyp', 'pbe0', 'm06-2x']

# Reference categorical palette, light mode, first three slots (palette.md).
# Each panel is its own chart and assigns these in order -- see the module
# docstring for why the figure does not run on through slots 4-6.
PANEL_SLOTS = ['#2a78d6', '#eb6834', '#1baf7a']   # blue, orange, aqua
LABEL = {'svwn': 'SVWN', 'pbe': 'PBE', 'tpss': 'TPSS',
         'b3lyp': 'B3LYP', 'pbe0': 'PBE0', 'm06-2x': 'M06-2X'}

SURFACE = '#fcfcfb'
INK = '#0b0b0b'
INK_2 = '#52514e'
MUTED = '#898781'
GRID = '#e1e0d9'
AXIS = '#c3c2b7'


def load_pairs(paths):
    """Converged plain GPU/CPU pairs, keyed (system, functional, device).

    Later files win on a repeated key. That is intentional: the shard files
    are seeded with the prior job's records, so the same (system, xc, device)
    appears in several of them with identical content."""
    rec = {}
    for path in paths:
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if d.get('kind') != 'run' or d.get('scf_opts'):
                    continue
                rec[(d['formula'], d['xc'], d['device'])] = d

    pairs = []
    for (system, xc, device), gpu in rec.items():
        if device != 'gpu':
            continue
        cpu = rec.get((system, xc, 'cpu'))
        if cpu is None:
            continue
        if not (gpu.get('converged') and cpu.get('converged')):
            continue
        if not (gpu.get('wall') and cpu.get('wall')):
            continue
        pairs.append({
            'system': system, 'xc': xc, 'element': gpu.get('element'),
            'nao': gpu['nao'], 'gpu_wall': gpu['wall'], 'cpu_wall': cpu['wall'],
            'speedup': cpu['wall'] / gpu['wall'],
            'gpu_cycles': gpu.get('cycles'), 'cpu_cycles': cpu.get('cycles'),
        })
    return pairs


def loglog_fit(xs, ys):
    """OLS slope/intercept of log(y) on log(x). Returns None if degenerate."""
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    n = len(lx)
    if n < 3:
        return None
    mx, my = sum(lx) / n, sum(ly) / n
    sxx = sum((a - mx) ** 2 for a in lx)
    if sxx == 0:
        return None
    slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sxx
    sdx = math.sqrt(sxx)
    sdy = math.sqrt(sum((b - my) ** 2 for b in ly))
    r = (sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / (sdx * sdy)) if sdy else 0.0
    return slope, my - slope * mx, r


def median(vals):
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def draw(pairs, out_base, title_note):
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6), sharey=True)
    fig.patch.set_facecolor(SURFACE)

    all_nao = [p['nao'] for p in pairs]
    all_sp = [p['speedup'] for p in pairs]
    xlim = (min(all_nao) * 0.92, max(all_nao) * 1.08)
    ylim = (min(all_sp) * 0.80, max(all_sp) * 1.30)

    for ax, group, group_name in ((axes[0], PURE, 'Pure'),
                                  (axes[1], HYBRID, 'Hybrid')):
        ax.set_facecolor(SURFACE)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

        ax.grid(True, which='major', color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color(AXIS)
            ax.spines[side].set_linewidth(1.0)
        ax.tick_params(colors=MUTED, labelsize=10, which='both', length=4)

        xticks = [400, 500, 600, 700, 800, 900, 1000]
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(t) for t in xticks]))
        ax.xaxis.set_minor_locator(NullLocator())
        yticks = [2, 3, 5, 10, 20, 30, 50]
        ax.yaxis.set_major_locator(FixedLocator(yticks))
        ax.yaxis.set_major_formatter(FixedFormatter([f'{t}x' for t in yticks]))
        ax.yaxis.set_minor_locator(NullLocator())

        grp = [p for p in pairs if p['xc'] in group]

        # One fit per panel, drawn under the marks and clipped to the span of
        # the data it was fitted on -- never extrapolated to the axis edge.
        fit = loglog_fit([p['nao'] for p in grp], [p['speedup'] for p in grp])
        if fit:
            slope, intercept, r = fit
            gx = [min(p['nao'] for p in grp), max(p['nao'] for p in grp)]
            gy = [math.exp(intercept + slope * math.log(x)) for x in gx]
            ax.plot(gx, gy, color=MUTED, linewidth=2, linestyle=(0, (6, 4)),
                    zorder=2, solid_capstyle='round')
            ax.text(0.035, 0.955,
                    f'fit  speedup $\\propto$ AO$^{{{slope:.2f}}}$   (r = {r:+.2f})',
                    transform=ax.transAxes, fontsize=10.5, color=INK_2,
                    va='top', ha='left')

        for xc, color in zip(group, PANEL_SLOTS):
            pts = [p for p in grp if p['xc'] == xc]
            if not pts:
                continue
            ax.scatter([p['nao'] for p in pts], [p['speedup'] for p in pts],
                       s=52, color=color, alpha=0.9,
                       edgecolors=SURFACE, linewidths=1.3, zorder=3,
                       label=f'{LABEL[xc]}  (median {median([p["speedup"] for p in pts]):.0f}x)')

        ax.set_title(f'{group_name} functionals',
                     fontsize=13, color=INK, loc='left', pad=12, fontweight='bold')
        ax.set_xlabel('Basis functions (AO, def2-TZVP)', fontsize=11, color=INK_2)

        ax.text(0.035, 0.885,
                f'n = {len(grp)} pairs   median {median([p["speedup"] for p in grp]):.1f}x',
                transform=ax.transAxes, fontsize=10.5, color=MUTED,
                va='top', ha='left')

        # Direct labels: mandatory relief for the sub-3:1 contrast WARN.
        # Anchored top-left under the annotations, where both panels are empty
        # -- the data runs bottom-left to top-right, so lower-right collides.
        leg = ax.legend(loc='upper left', bbox_to_anchor=(0.028, 0.845),
                        frameon=True, fontsize=10.5, labelcolor=INK_2,
                        borderpad=0.7, handletextpad=0.7, labelspacing=0.55)
        leg.get_frame().set_facecolor(SURFACE)
        leg.get_frame().set_edgecolor(GRID)
        leg.get_frame().set_linewidth(1.0)

    axes[0].set_ylabel('Speedup  (CPU wall / GPU wall)', fontsize=11, color=INK_2)

    fig.suptitle('GPU speedup grows with system size — and pure functionals gain far more',
                 fontsize=15.5, color=INK, x=0.055, ha='left', y=0.985, fontweight='bold')
    fig.text(0.055, 0.918,
             title_note, fontsize=10.5, color=MUTED, ha='left', va='top')

    fig.tight_layout(rect=(0, 0.015, 1, 0.885))
    for ext in ('png', 'pdf'):
        fig.savefig(f'{out_base}.{ext}', dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', nargs='+', default=None,
                    help='results JSONL files (default: the gpu + cpu + cpubig '
                         'shard files)')
    ap.add_argument('--out', default=os.path.join(HERE, 'figures', 'speedup_vs_nao'),
                    help='output path without extension')
    args = ap.parse_args()

    paths = args.results
    if not paths:
        paths = (sorted(glob.glob(os.path.join(HERE, 'results_microsoft_gpu_s*.jsonl')))
                 + sorted(glob.glob(os.path.join(HERE, 'results_microsoft_cpu_s*.jsonl')))
                 + sorted(glob.glob(os.path.join(HERE, 'results_microsoft_cpubig_*.jsonl'))))
    if not paths:
        raise SystemExit('no results files found')

    pairs = load_pairs(paths)
    if not pairs:
        raise SystemExit('no converged plain GPU/CPU pairs in those files')
    pairs.sort(key=lambda p: (p['nao'], p['xc']))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    with open(args.out + '.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['system', 'element', 'xc', 'nao',
                                           'cpu_wall', 'gpu_wall', 'speedup',
                                           'cpu_cycles', 'gpu_cycles'])
        w.writeheader()
        for p in pairs:
            row = dict(p)
            row['speedup'] = round(row['speedup'], 4)
            row['cpu_wall'] = round(row['cpu_wall'], 2)
            row['gpu_wall'] = round(row['gpu_wall'], 2)
            w.writerow(row)

    systems = len({p['system'] for p in pairs})
    note = (f'{len(pairs)} converged GPU/CPU pairs over {systems} complexes, '
            f'{min(p["nao"] for p in pairs)}-{max(p["nao"] for p in pairs)} AO. '
            f'A100-SXM4-40GB vs 16 CPU threads, def2-TZVP, grid (75,302), conv_tol 1e-9.\n'
            f'Plain SCF only: runs with convergence aids, non-converged runs, and the '
            f'systems above the 1000 AO CPU cap are excluded.')
    draw(pairs, args.out, note)

    for name, group in (('pure', PURE), ('hybrid', HYBRID)):
        sel = [p for p in pairs if p['xc'] in group]
        fit = loglog_fit([p['nao'] for p in sel], [p['speedup'] for p in sel])
        print(f'{name:7s} n={len(sel):3d}  median={median([p["speedup"] for p in sel]):5.1f}x'
              f'  slope={fit[0]:+.2f}  r={fit[2]:+.2f}')
    print(f'wrote {args.out}.png / .pdf / .csv  ({len(pairs)} pairs, {systems} systems)')


if __name__ == '__main__':
    main()
