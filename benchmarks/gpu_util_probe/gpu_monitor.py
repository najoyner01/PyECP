"""Background GPU sampler + window statistics.

Two backends, both writing a CSV whose first column is a host epoch timestamp
and whose second is the physical GPU index, so `stats()` can cut the trace to
an SCF (or a single SCF cycle) and `load()` can drop every other device:

`DcgmMonitor`  `dcgmi dmon` -> the profiling fields that say how much of the
               hardware was actually used (SMACT/SMOCC/DRAMA/FP64A). `dcgmi`
               prints no timestamp of its own, so each line is stamped with
               `time.time()` as it arrives; the reader is a thread, not the
               SCF's own loop, so the GIL does not skew the cadence.
`Monitor`      the original `nvidia-smi --query-gpu -lms` sampler. Keeps
               `utilization.gpu`, which is a *duty cycle* (fraction of the
               sample period in which at least one kernel was resident) and
               says nothing about how many SMs were busy. Kept for continuity
               with earlier results and as the fallback where DCGM is absent.

Filtering on the GPU index matters: a process that can see several devices
(no `srun --gpus-per-task=1`) makes gpu4pyscf go multi-GPU, and pooling the
samples of 4 devices into one mean silently misreports a single-GPU study.
"""
import csv
import datetime as _dt
import os
import shutil
import subprocess
import threading
import time

FIELDS = ['timestamp', 'index', 'utilization.gpu', 'utilization.memory',
          'memory.used', 'memory.total', 'power.draw', 'clocks.sm',
          'temperature.gpu']

# dcgmi field ids -> our column names. GRACT is the DCGM analogue of
# nvidia-smi's duty cycle; SMACT/SMOCC are the ones that answer "how much of
# the GPU", and FP64A the one that answers "how close to peak".
DCGM_FIELDS = [
    (1001, 'gract'),    # graphics engine active
    (1002, 'smact'),    # fraction of SMs with at least one warp resident
    (1003, 'smocc'),    # resident warps / max warps
    (1004, 'tenso'),    # tensor core active
    (1005, 'drama'),    # DRAM active
    (1006, 'fp64a'),    # FP64 pipe active
    (1007, 'fp32a'),
    (1008, 'fp16a'),
]
DCGM_IDS = ','.join(str(f) for f, _ in DCGM_FIELDS)
DCGM_NAMES = [n for _, n in DCGM_FIELDS]
# header of the CSV DcgmMonitor writes
DCGM_HEADER = ['t', 'index'] + DCGM_NAMES


def dcgm_available():
    """dcgmi present *and* actually able to read the profiling fields."""
    if shutil.which('dcgmi') is None:
        return False
    try:
        out = subprocess.run(['dcgmi', 'dmon', '-e', '1002', '-c', '1'],
                             capture_output=True, text=True, timeout=20)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return out.returncode == 0 and 'GPU' in out.stdout


class DcgmMonitor:
    """`dcgmi dmon` in a pipe, each row stamped on arrival and written as CSV."""

    def __init__(self, path, interval_ms=100, gpu_index=None):
        self.path = path
        self.interval_ms = interval_ms
        self.gpu_index = 0 if gpu_index is None else gpu_index
        self.proc = None
        self.fh = None
        self.thread = None
        self._stop = threading.Event()

    def _pump(self):
        w = csv.writer(self.fh)
        for line in self.proc.stdout:
            if self._stop.is_set():
                break
            if not line.startswith('GPU'):
                continue                       # the two header lines
            f = line.split()
            # "GPU <idx> <v1> <v2> ..."
            if len(f) < 3:
                continue
            w.writerow([f'{time.time():.3f}', f[1]] + f[2:])
            self.fh.flush()

    def __enter__(self):
        cmd = ['dcgmi', 'dmon', '-e', DCGM_IDS,
               '-i', str(self.gpu_index), '-d', str(self.interval_ms)]
        self.fh = open(self.path, 'w')
        csv.writer(self.fh).writerow(DCGM_HEADER)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()
        time.sleep(0.5)                        # samples before the first SCF
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.thread is not None:
            self.thread.join(5)
        if self.fh is not None:
            self.fh.flush()
            self.fh.close()


class Monitor:
    """`nvidia-smi --query-gpu ... -lms` straight to a file."""

    def __init__(self, path, interval_ms=100, gpu_index=None):
        self.path = path
        self.interval_ms = interval_ms
        self.gpu_index = gpu_index
        self.proc = None
        self.fh = None

    def __enter__(self):
        cmd = ['nvidia-smi', f'--query-gpu={",".join(FIELDS)}',
               '--format=csv,noheader,nounits', '-lms', str(self.interval_ms)]
        if self.gpu_index is not None:
            cmd += ['-i', str(self.gpu_index)]
        self.fh = open(self.path, 'w')
        self.proc = subprocess.Popen(cmd, stdout=self.fh,
                                     stderr=subprocess.DEVNULL)
        time.sleep(0.5)                     # first samples before SCF starts
        return self

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.fh is not None:
            self.fh.flush()
            self.fh.close()


class MultiMonitor:
    """Runs several monitors (e.g. dcgm + nvsmi) at once, one file each."""

    def __init__(self, monitors):
        self.monitors = monitors    # dict: backend name -> monitor instance

    def __enter__(self):
        for m in self.monitors.values():
            m.__enter__()
        return self

    def __exit__(self, *exc):
        for m in self.monitors.values():
            m.__exit__(*exc)


def make_monitor(kind, path, interval_ms=100, gpu_index=None):
    """kind in {'dcgm','nvsmi','both'}.

    'dcgm' falls back to nvidia-smi if unusable. 'both' runs one of each to
    `<stem>.dcgm.csv` / `<stem>.nvsmi.csv` next to `path`; the paths dict is
    what load_paths()/combined_stats() expect. Returns (monitor, backend,
    paths) where `paths` maps backend name -> file, for every mode.
    """
    stem, _ = os.path.splitext(path)
    if kind == 'both':
        paths = {'dcgm': stem + '.dcgm.csv', 'nvsmi': stem + '.nvsmi.csv'}
        if not dcgm_available():
            del paths['dcgm']
            return Monitor(paths['nvsmi'], interval_ms, gpu_index), 'nvsmi', paths
        mons = {'dcgm': DcgmMonitor(paths['dcgm'], interval_ms, gpu_index),
                'nvsmi': Monitor(paths['nvsmi'], interval_ms, gpu_index)}
        return MultiMonitor(mons), 'both', paths
    if kind == 'dcgm' and dcgm_available():
        return DcgmMonitor(path, interval_ms, gpu_index), 'dcgm', {'dcgm': path}
    return Monitor(path, interval_ms, gpu_index), 'nvsmi', {'nvsmi': path}


def _parse_ts(s):
    # nvidia-smi: "2026/10/19 11:19:46.963", local time
    return _dt.datetime.strptime(s.strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp()


def _load_dcgm(path, gpu_index):
    rows = []
    with open(path) as fh:
        rd = csv.reader(fh)
        for rec in rd:
            if not rec or rec[0] == 't':
                continue
            if len(rec) < 2 + len(DCGM_NAMES):
                continue
            try:
                idx = int(rec[1])
                if gpu_index is not None and idx != gpu_index:
                    continue
                r = {'t': float(rec[0]), 'index': idx}
                for name, v in zip(DCGM_NAMES, rec[2:]):
                    r[name] = float(v)
            except ValueError:
                continue
            # DCGM reports 0..1; express as a percentage like utilization.gpu
            r['util'] = r['gract'] * 100.0
            rows.append(r)
    return rows


def _load_nvsmi(path, gpu_index):
    rows = []
    with open(path) as fh:
        for rec in csv.reader(fh):
            if len(rec) != len(FIELDS):
                continue
            try:
                idx = int(rec[1])
                if gpu_index is not None and idx != gpu_index:
                    continue
                rows.append({
                    't': _parse_ts(rec[0]), 'index': idx,
                    'util': float(rec[2]), 'mem_util': float(rec[3]),
                    'mem_used': float(rec[4]), 'mem_total': float(rec[5]),
                    'power': float(rec[6]), 'sm_clock': float(rec[7]),
                })
            except ValueError:
                continue
    return rows


def load(path, gpu_index=None):
    """Rows from either backend, optionally restricted to one physical GPU.

    Pass `gpu_index` whenever the trace may contain more than one device --
    an unfiltered mean over several GPUs is not the number anyone wants.
    """
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        head = fh.readline()
    if head.startswith('t,index') or head.startswith('"t"'):
        return _load_dcgm(path, gpu_index)
    return _load_nvsmi(path, gpu_index)


def gpu_indices(path):
    """Which physical GPUs appear in a trace (the multi-GPU tripwire)."""
    return sorted({r['index'] for r in load(path) if 'index' in r})


def _pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[k]


def _mean(w, key, scale=1.0):
    vals = [r[key] for r in w if key in r]
    return sum(vals) / len(vals) * scale if vals else None


def load_multi(paths, gpu_index=None):
    """`paths`: backend name -> CSV path (as returned by make_monitor's 3rd
    element). Returns a dict backend -> rows, for combined_stats()."""
    return {backend: load(p, gpu_index=gpu_index) for backend, p in paths.items()}


def window_stats(paths, gpu_index, t0, t1):
    """stats() for a window, from a `paths` dict of 1+ backends (as returned
    by make_monitor's 3rd element). The one call every caller needs instead
    of juggling load()/load_multi()/stats()/combined_stats() itself."""
    rows_by_backend = load_multi(paths, gpu_index=gpu_index)
    return combined_stats(rows_by_backend, t0, t1)


def detect_paths(mon_path):
    """Given one path (as --external-monitor passes), find its siblings so a
    shared `both`-mode monitor is read back in full. `mon_path` itself always
    wins for whichever backend it names."""
    stem, ext = os.path.splitext(mon_path)
    if stem.endswith('.dcgm'):
        base, paths = stem[:-5], {'dcgm': mon_path}
    elif stem.endswith('.nvsmi'):
        base, paths = stem[:-6], {'nvsmi': mon_path}
    else:
        return {'dcgm': mon_path}          # unknown naming; treat as dcgm, load() sniffs the real format
    for backend, suffix in (('dcgm', '.dcgm.csv'), ('nvsmi', '.nvsmi.csv')):
        if backend not in paths and os.path.exists(base + suffix):
            paths[backend] = base + suffix
    return paths


def combined_stats(rows_by_backend, t0, t1):
    """stats() merged across backends -- nvsmi contributes mem/power, dcgm
    contributes SMACT/SMOCC/DRAM/FP64; util_* prefers dcgm's GRACT when both
    are present since it is read from the same engine as the other dcgm
    fields."""
    out = {}
    if 'nvsmi' in rows_by_backend:
        out.update(stats(rows_by_backend['nvsmi'], t0, t1))
    if 'dcgm' in rows_by_backend:
        s = stats(rows_by_backend['dcgm'], t0, t1)
        for k, v in s.items():
            if k.endswith('_mean') or k.endswith('_p90') or k == 'gpu_indices':
                out[k] = v
            elif k not in out or out.get(k) in (None, 0):
                out.setdefault(k, v)
        out['n_samples'] = max(out.get('n_samples', 0), s.get('n_samples', 0))
    return out or {'n_samples': 0}


def stats(rows, t0, t1):
    """Utilisation summary of the samples in the window [t0, t1].

    `util_*` is the duty cycle (nvidia-smi `utilization.gpu`, or DCGM GRACT) --
    time with >=1 kernel resident. `smact_mean`/`smocc_mean` are the ones that
    say how much of the GPU was busy, `fp64a_mean` how close to FP64 peak.
    Keys absent from a backend are simply omitted.
    """
    w = [r for r in rows if t0 <= r['t'] <= t1]
    if not w:
        return {'n_samples': 0}
    u = [r['util'] for r in w]
    out = {
        'n_samples': len(w),
        'window_s': t1 - t0,
        'util_mean': sum(u) / len(u),
        'util_median': _pct(u, 0.5),
        'util_p10': _pct(u, 0.10),
        'util_p90': _pct(u, 0.90),
        'frac_util_ge90': sum(1 for x in u if x >= 90) / len(u),
        'frac_util_le10': sum(1 for x in u if x <= 10) / len(u),
        'gpu_indices': sorted({r['index'] for r in w if 'index' in r}),
    }
    if 'mem_used' in w[0]:                       # nvidia-smi backend
        out.update({
            'mem_util_mean': _mean(w, 'mem_util'),
            'mem_used_peak_mib': max(r['mem_used'] for r in w),
            'mem_used_mean_mib': _mean(w, 'mem_used'),
            'mem_total_mib': w[0]['mem_total'],
            'power_mean_w': _mean(w, 'power'),
            'power_peak_w': max(r['power'] for r in w),
        })
    if 'smact' in w[0]:                          # dcgm backend, as percentages
        for name in DCGM_NAMES:
            out[f'{name}_mean'] = _mean(w, name, 100.0)
        out['smact_p90'] = (_pct([r['smact'] for r in w], 0.90) or 0) * 100.0
        out['smocc_p90'] = (_pct([r['smocc'] for r in w], 0.90) or 0) * 100.0
    return out


if __name__ == '__main__':
    # Smoke test: sample for a few seconds and report cadence + device count,
    #   python gpu_monitor.py [seconds] [dcgm|nvsmi]
    import sys
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
    kind = sys.argv[2] if len(sys.argv) > 2 else 'dcgm'
    path = f'/tmp/gpu_monitor_smoke_{os.getpid()}.csv'
    mon, used = make_monitor(kind, path, 100, 0)
    print(f'backend={used} (requested {kind}) -> {path}')
    with mon:
        time.sleep(secs)
    rows = load(path, gpu_index=0)
    if len(rows) < 2:
        raise SystemExit(f'FAIL: only {len(rows)} rows')
    gaps = [rows[i + 1]['t'] - rows[i]['t'] for i in range(len(rows) - 1)]
    mono = all(g >= 0 for g in gaps)
    print(f'rows={len(rows)}  devices={sorted({r["index"] for r in rows})}  '
          f'median gap={sorted(gaps)[len(gaps) // 2] * 1000:.0f} ms  '
          f'monotonic={mono}')
    print('sample stats:', stats(rows, rows[0]['t'], rows[-1]['t']))
