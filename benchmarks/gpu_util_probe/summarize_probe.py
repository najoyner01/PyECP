"""Tables from probe JSONL files.

    python summarize_probe.py results/solo_<job>.jsonl
    python summarize_probe.py results/conc_<job>.jsonl --solo results/solo_<job>.jsonl

With --solo, concurrent records get a per-process slowdown column
(wall / solo wall for the same system & functional) and the trial-level
throughput gain = sum(solo walls) / max(concurrent walls).
"""
import argparse
import json
from collections import defaultdict


def load(path, kind='run'):
    runs = []
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get('kind') == kind:
            runs.append(r)
    return runs


def fmt(x, w=6, p=1):
    return f'{x:{w}.{p}f}' if isinstance(x, (int, float)) else ' ' * (w - 3) + 'n/a'


def table(runs, solo=None):
    # util% is a duty cycle (was any kernel resident); SMACT/SMOCC say how
    # much of the GPU was busy and FP64% how close to peak. They differ a lot.
    dcgm = any(r['gpu'].get('smact_mean') is not None for r in runs)
    head = (f'{"tag":12s} {"size":6s} {"system":12s} {"nao":>4s} {"xc":7s} '
            f'{"wall":>7s} {"cyc":>3s} {"util%":>6s} {"steady%":>7s} ')
    if dcgm:
        head += f'{"SMACT%":>6s} {"SMOCC%":>6s} {"DRAM%":>6s} {"FP64%":>6s} '
    head += f'{"ge90":>5s} {"le10":>5s} {"peakGB":>6s}'
    print(head + ('  slowdown' if solo else ''))
    for r in runs:
        g, s = r['gpu'], r.get('gpu_steady') or {}
        line = (f"{r['tag']:12s} {r['size']:6s} {r['formula']:12s} {r['nao']:4d} "
                f"{r['xc']:7s} {r['wall']:7.1f} {r['cycles']:3d} "
                f"{fmt(g.get('util_mean'))} {fmt(s.get('util_mean'), 7)} ")
        if dcgm:
            line += (f"{fmt(g.get('smact_mean'))} {fmt(g.get('smocc_mean'))} "
                     f"{fmt(g.get('drama_mean'))} {fmt(g.get('fp64a_mean'))} ")
        line += (f"{fmt(g.get('frac_util_ge90'), 5, 2)} "
                 f"{fmt(g.get('frac_util_le10'), 5, 2)} "
                 f"{fmt((g.get('mem_used_peak_mib') or 0) / 1024)}")
        if solo:
            ref = solo.get((r['formula'], r['xc']))
            line += f"  {r['wall'] / ref:6.2f}x" if ref else '     n/a'
        if not r['converged']:
            line += '  NOT CONVERGED'
        # the multi-GPU tripwire: more than one device in a window means the
        # run was not the single-GPU measurement it claims to be
        idx = g.get('gpu_indices')
        if idx and len(idx) > 1:
            line += f'  !! {len(idx)} GPUs in trace {idx}'
        print(line)


def ecp_table(recs):
    """ECP kernel cost and utilisation next to the SCF it sits inside."""
    if not recs:
        return
    print('\nECP kernels (mean of 3 calls; % of the last SCF wall for that system):')
    print(f'  {"size":6s} {"system":12s} {"nao":>4s} {"kernel":22s} '
          f'{"ms":>9s} {"%SCF":>6s} {"util%":>6s} {"SMACT%":>6s} {"SMOCC%":>6s}')
    for r in recs:
        for name, k in r['kernels'].items():
            if 'error' in k:
                print(f"  {r['size']:6s} {r['formula']:12s} {r['nao']:4d} "
                      f"{name:22s}  {k['error']}")
                continue
            print(f"  {r['size']:6s} {r['formula']:12s} {r['nao']:4d} "
                  f"{name:22s} {k['wall']*1000:9.2f} "
                  f"{fmt(k.get('pct_of_scf'), 6, 2)} {fmt(k.get('util_mean'))} "
                  f"{fmt(k.get('smact_mean'))} {fmt(k.get('smocc_mean'))}")
        if r.get('cpu_ecpscalar_wall'):
            print(f"  {r['size']:6s} {r['formula']:12s} {r['nao']:4d} "
                  f"{'CPU mol.intor(ECPscalar)':22s} "
                  f"{r['cpu_ecpscalar_wall']*1000:9.2f}")


def per_cycle(runs):
    print('\nper-cycle utilisation (cycle: seconds / util%), first 6 cycles:')
    for r in runs:
        cells = [f"{c['cycle']}: {c['t_end'] - c['t_start']:.2f}s/{fmt(c.get('util_mean'), 4, 0).strip()}%"
                 for c in r['per_cycle'][:6]]
        print(f"  {r['tag']:12s} {r['size']:6s} {r['xc']:7s} " + '  '.join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results')
    ap.add_argument('--solo', default=None)
    ap.add_argument('--cycles', action='store_true', help='print per-cycle rows')
    ap.add_argument('--ecp', action='store_true',
                    help='print the ECP kernel breakout (--ecp-breakout runs)')
    a = ap.parse_args()
    runs = load(a.results)
    solo = None
    if a.solo:
        solo = {}
        for r in load(a.solo):
            k = (r['formula'], r['xc'])
            solo[k] = min(solo.get(k, 1e9), r['wall'])
    table(runs, solo)
    if a.cycles:
        per_cycle(runs)
    if a.ecp:
        ecp_table(load(a.results, kind='ecp_component'))
    if solo:
        trials = defaultdict(list)
        for r in runs:
            trials[r['tag'].split('-')[0]].append(r)
        print('\nthroughput per trial (sum of solo walls / wall of the concurrent batch):')
        for t, rs in sorted(trials.items()):
            byxc = defaultdict(list)
            for r in rs:
                byxc[r['xc']].append(r)
            for xc, rr in byxc.items():
                refs = [solo.get((r['formula'], r['xc'])) for r in rr]
                if None in refs:
                    continue
                t0 = min(r['t_start_epoch'] for r in rr)
                t1 = max(r['t_end_epoch'] for r in rr)
                print(f"  trial {t} {xc:7s}: {len(rr)} procs, serial-solo {sum(refs):7.1f}s, "
                      f"concurrent batch {t1 - t0:7.1f}s -> gain {sum(refs) / (t1 - t0):5.2f}x")


if __name__ == '__main__':
    main()
