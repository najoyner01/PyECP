"""GPU-utilisation probe: three TM complexes (~200/~500/~700 AO) at the
Microsoft-benchmark level of theory, with nvidia-smi sampled in the
background and per-SCF-cycle windows recorded.

Level of theory (identical to microsoft_benchmark/run_bench.py defaults):
RKS, def2-TZVP + def2-ECP, direct SCF, grid (75,302), conv_tol 1e-9,
max_cycle 100, library-default SCF, no density fitting.

Output: one JSONL line per (system, xc) with wall, energy, cycles and the
GPU statistics over the whole SCF and over each cycle; the raw nvidia-smi
CSV is kept next to it.

    python run_probe.py --functionals pbe b3lyp --out results/probe.jsonl
    python run_probe.py --sizes small --functionals b3lyp --repeat 2
"""
import argparse
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import systems_probe as sysmod      # noqa: E402
import gpu_monitor                  # noqa: E402

FUNCTIONALS = ['svwn', 'pbe', 'tpss', 'b3lyp', 'pbe0', 'm06-2x']
HYBRIDS = {'b3lyp', 'pbe0', 'm06-2x'}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sizes', nargs='+', default=['small', 'medium', 'large'])
    p.add_argument('--functionals', nargs='+', default=FUNCTIONALS)
    p.add_argument('--basis', default='def2-tzvp')
    p.add_argument('--grid', nargs=2, type=int, default=[75, 302])
    p.add_argument('--conv-tol', type=float, default=1e-9)
    p.add_argument('--max-cycle', type=int, default=100)
    p.add_argument('--repeat', type=int, default=1,
                   help='repeat each SCF; every repeat is recorded')
    p.add_argument('--sample-ms', type=int, default=100,
                   help='nvidia-smi sampling interval')
    p.add_argument('--tag', default='',
                   help='free-text label stamped on every record, e.g. '
                        '"solo" or "pair-A" for concurrent runs')
    p.add_argument('--out', default=os.path.join(HERE, 'results', 'probe.jsonl'))
    p.add_argument('--external-monitor', default=None, metavar='CSV',
                   help='do not spawn a sampler; read samples from this CSV '
                        'written by one shared sampler (for concurrent runs)')
    p.add_argument('--monitor', choices=['dcgm', 'nvsmi', 'both'], default='both',
                   help='dcgm adds SMACT/SMOCC/DRAMA/FP64A (how much of the '
                        'GPU was really used); nvsmi gives the duty cycle '
                        'plus memory/power. both runs both samplers. dcgm '
                        'alone/both falls back to nvsmi if dcgm is unavailable.')
    p.add_argument('--no-warmup', action='store_true')
    p.add_argument('--quick-warmup', action='store_true',
                   help='warm up on one molecule instead of two (~25 s less '
                        'per process; JIT/libxc state is the same)')
    p.add_argument('--ecp-breakout', action='store_true',
                   help='after each system, time get_ecp and the ip/ipip ECP '
                        'derivative kernels against the SCF wall')
    return p.parse_args(argv)


def sync():
    import cupy
    cupy.cuda.Stream.null.synchronize()


def free_gpu():
    import cupy
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()


def gpu_index():
    """The physical GPU index the sampler should watch.

    CUDA_VISIBLE_DEVICES remaps what cupy calls device 0, so the index the
    SCF runs on is CVD's first entry. When CVD is a UUID (srun does this on
    some Slurm versions) resolve it through nvidia-smi; when it is unset,
    fall back to matching our device's PCI bus id, which is unambiguous.
    """
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    if cvd.isdigit():
        return int(cvd)
    try:
        import subprocess
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id',
             '--format=csv,noheader'], text=True)
        table = [[c.strip() for c in ln.split(',')]
                 for ln in out.strip().splitlines() if ln.strip()]
        if cvd.startswith('GPU-'):                   # CVD given as a UUID
            for idx, uuid, _bus in table:
                if uuid == cvd:
                    return int(idx)
        # cupy returns '0000:C3:00.0', nvidia-smi '00000000:C3:00.0' -- the
        # domain is padded differently, so compare on the device part.
        def _norm(b):
            parts = b.strip().lower().split(':')
            return ':'.join(parts[-2:]) if len(parts) >= 2 else b.strip().lower()

        import cupy
        bus = _norm(cupy.cuda.runtime.deviceGetPCIBusId(0))
        for idx, _uuid, pci in table:
            if _norm(pci) == bus:
                return int(idx)
    except Exception:
        pass
    return None


def meta(args):
    import cupy
    import gpu4pyscf
    import pyscf
    try:
        import subprocess
        commit = subprocess.check_output(
            ['git', '-C', HERE, 'rev-parse', '--short', 'HEAD'],
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = None
    return {
        'kind': 'meta', 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'hostname': socket.gethostname(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'git_commit': commit, 'tag': args.tag,
        'basis': args.basis, 'grid': list(args.grid),
        'conv_tol': args.conv_tol, 'max_cycle': args.max_cycle,
        'density_fit': False, 'method': 'rks',
        'pyscf': pyscf.__version__, 'gpu4pyscf': gpu4pyscf.__version__,
        'cupy': cupy.__version__,
        'gpu': cupy.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        'sample_ms': args.sample_ms, 'argv': sys.argv,
        # provenance for the multi-GPU trap: num_devices > 1 means gpu4pyscf
        # will shard across devices and this is no longer a 1-GPU measurement
        'gpu_index': gpu_index(),
        'num_devices_visible': cupy.cuda.runtime.getDeviceCount(),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
    }


def build_mf(mol, xc, args):
    from gpu4pyscf.dft import rks
    mf = rks.RKS(mol, xc=xc)
    mf.grids.atom_grid = tuple(args.grid)
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    mf.verbose = 0
    return mf


def warmup(functionals, args):
    """JIT / libxc compilation on tiny molecules so it does not land in the
    first timed window."""
    from pyscf import gto
    from gpu4pyscf.dft import rks
    mols = [gto.M(atom='Ag 0 0 0; Cl 0 0 2.28', basis=args.basis,
                  ecp=args.basis, verbose=0),
            gto.M(atom='Cr 0 0 0; O 0 0 1.6; O 0 0 -1.6', basis=args.basis,
                  verbose=0)]
    if args.quick_warmup:
        # the ECP-bearing molecule alone exercises the same kernel set
        mols = mols[:1]
    print('warmup:', end=' ', flush=True)
    for mol in mols:
        for xc in functionals:
            mf = rks.RKS(mol, xc=xc)
            mf.grids.atom_grid = (29, 50)
            mf.conv_tol = 1e-6
            mf.verbose = 0
            mf.kernel()
            print(xc, end=' ', flush=True)
    sync(); free_gpu()
    print()


def run_one(entry, xc, args, paths, gpu_idx=None):
    """One timed SCF. The callback stamps a host timestamp at the end of
    every cycle so the sampler trace can be cut per cycle. `paths`: backend
    name -> CSV path, as returned by gpu_monitor.make_monitor()."""
    mol = sysmod.build_mol(entry, args.basis)
    mf = build_mf(mol, xc, args)
    marks = []

    def cb(envs):
        sync()
        marks.append((envs['cycle'], time.time(), float(envs['e_tot'])))
    mf.callback = cb

    sync()
    t0 = time.time(); p0 = time.perf_counter()
    e_tot = mf.kernel()
    sync()
    wall = time.perf_counter() - p0; t1 = time.time()
    ngrids = int(mf.grids.coords.shape[0])
    conv, cycles = bool(mf.converged), int(getattr(mf, 'cycles', -1))
    del mf, mol
    free_gpu()
    time.sleep(0.3)         # let the sampler see the tail of the window

    rows_by_backend = gpu_monitor.load_multi(paths, gpu_index=gpu_idx)
    per_cycle = []
    prev = t0
    for cyc, t, e in marks:
        s = gpu_monitor.combined_stats(rows_by_backend, prev, t)
        per_cycle.append({'cycle': cyc, 't_start': prev - t0,
                          't_end': t - t0, 'e_tot': e, **s})
        prev = t
    # everything before the first callback = init guess + first Fock build
    return {
        'e_tot': float(e_tot), 'wall': wall, 'converged': conv,
        'cycles': cycles, 'ngrids': ngrids,
        't_start_epoch': t0, 't_end_epoch': t1,
        'gpu': gpu_monitor.combined_stats(rows_by_backend, t0, t1),
        'gpu_first_cycle': per_cycle[0] if per_cycle else None,
        'gpu_steady': gpu_monitor.combined_stats(rows_by_backend, marks[1][1], t1)
                      if len(marks) > 2 else None,
        'per_cycle': per_cycle,
    }


def _time_kernel(fn, paths, gpu_idx, n=3):
    """Mean wall of `fn` over n calls, with the GPU stats of the whole window.

    Same shape as the T() helper in inorganic_benchmark/profiling/
    prof_components.py: one untimed call first so JIT/allocation does not land
    in the measurement.
    """
    sync(); fn(); sync()
    t0 = time.time(); p0 = time.perf_counter()
    for _ in range(n):
        fn()
    sync()
    wall = (time.perf_counter() - p0) / n
    time.sleep(0.3)                     # let the sampler see the tail
    return wall, gpu_monitor.window_stats(paths, gpu_idx, t0, time.time())


def ecp_breakout(entry, args, paths, gpu_idx, scf_wall):
    """ECP's own cost and utilisation, next to the SCF it sits inside.

    The scalar ECP integrals are built once per SCF (in get_hcore), so their
    share of wall time is small by construction -- the point is to see how
    well the ECP kernels themselves use the GPU, which the whole-SCF number
    cannot show. The ip/ipip derivative kernels are what gradients and
    hessians pay, so they are timed too even though a plain SCF skips them.
    """
    import gpu4pyscf.gto.ecp as gecp
    mol = sysmod.build_mol(entry, args.basis)
    if not mol.has_ecp():
        del mol
        return None
    out = {'kind': 'ecp_component', 'tag': args.tag, 'size': entry['size'],
           'formula': entry['uid'], 'nao': int(mol.nao), 'natm': int(mol.natm),
           'basis': args.basis, 'scf_wall_ref': scf_wall, 'kernels': {}}
    kernels = [
        ('get_ecp', lambda: gecp.get_ecp(mol)),
        ('get_ecp_ip', lambda: gecp.get_ecp_ip(mol)),
        ('get_ecp_ipip_ipipv', lambda: gecp.get_ecp_ipip(mol, 'ipipv')),
        ('get_ecp_ipip_ipvip', lambda: gecp.get_ecp_ipip(mol, 'ipvip')),
    ]
    for name, fn in kernels:
        try:
            wall, g = _time_kernel(fn, paths, gpu_idx)
        except Exception as exc:                 # a kernel may be unsupported
            out['kernels'][name] = {'error': f'{type(exc).__name__}: {exc}'}
            continue
        out['kernels'][name] = {
            'wall': wall, 'pct_of_scf': 100.0 * wall / scf_wall if scf_wall else None,
            **g}
        print(f"    ecp {name:20s} {wall*1000:8.2f} ms "
              f"({100.0*wall/scf_wall if scf_wall else 0:5.2f}% of SCF) "
              f"util {g.get('util_mean', 0):5.1f}% "
              f"SMACT {g.get('smact_mean', float('nan')):5.1f}% "
              f"SMOCC {g.get('smocc_mean', float('nan')):5.1f}%", flush=True)
    # CPU reference, so the GPU kernel has something to be judged against
    try:
        t0 = time.perf_counter(); mol.intor('ECPscalar')
        out['cpu_ecpscalar_wall'] = time.perf_counter() - t0
    except Exception:
        pass
    del mol
    free_gpu()
    return out


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    stem = os.path.splitext(os.path.abspath(args.out))[0]
    # name the trace after the backend(s) that will actually write it, so a
    # dcgm trace is never mistaken for an nvidia-smi one
    if args.monitor == 'both':
        suffix = '.csv'              # make_monitor derives <stem>.dcgm/.nvsmi.csv
    elif args.monitor == 'dcgm' and gpu_monitor.dcgm_available():
        suffix = '.dcgm.csv'
    else:
        suffix = '.nvsmi.csv'
    mon_path = args.external_monitor or (stem + suffix)

    entries = [e for e in sysmod.SYSTEMS if e['size'] in args.sizes]
    if not entries:
        sys.exit(f'no systems for --sizes {args.sizes}')

    gpu_idx = gpu_index()
    m = meta(args)
    with open(args.out, 'a') as fo:
        fo.write(json.dumps(m) + '\n')
    print(f"{m['gpu']} | gpu4pyscf {m['gpu4pyscf']} cupy {m['cupy']} | "
          f"tag={args.tag!r} | gpu {gpu_idx} | sampler every {args.sample_ms} "
          f"ms -> {mon_path}")
    if m['num_devices_visible'] > 1:
        # gpu4pyscf shards over every visible device (__config__.num_devices),
        # so this is no longer the single-GPU measurement it reports itself as.
        print(f"WARNING: {m['num_devices_visible']} GPUs visible -- gpu4pyscf "
              f"will use all of them and these numbers will not describe one "
              f"GPU. Launch under `srun -n 1 --gpus-per-task=1` or set "
              f"CUDA_VISIBLE_DEVICES to a single device.", file=sys.stderr,
              flush=True)

    if not args.no_warmup:
        warmup(args.functionals, args)

    import contextlib
    if args.external_monitor:
        # shared sampler, already running (concurrent-phase pattern): figure
        # out which backend(s) actually wrote it from the filename/siblings
        mon, backend = contextlib.nullcontext(), 'external'
        paths = gpu_monitor.detect_paths(mon_path)
    else:
        mon, backend, paths = gpu_monitor.make_monitor(
            args.monitor, mon_path, args.sample_ms, gpu_idx)
        if backend != args.monitor:
            print(f'note: --monitor {args.monitor} unavailable, using {backend}',
                  file=sys.stderr)
    with mon:
        for e in entries:
            mol = sysmod.build_mol(e, args.basis)
            nao, natm = mol.nao, mol.natm
            del mol
            last_wall = None
            for xc in args.functionals:
                for rep in range(args.repeat):
                    r = run_one(e, xc, args, paths, gpu_idx)
                    last_wall = r['wall']
                    rec = {'kind': 'run', 'tag': args.tag, 'size': e['size'],
                           'formula': e['uid'], 'compound': e['formula'],
                           'metal': e['metal'], 'nao': nao, 'natm': natm,
                           'xc': xc, 'hybrid': xc in HYBRIDS, 'repeat': rep,
                           'basis': args.basis, 'device': 'gpu', **r}
                    with open(args.out, 'a') as fo:
                        fo.write(json.dumps(rec) + '\n')
                    g = r['gpu']; s = r['gpu_steady'] or {}
                    extra = ''
                    if g.get('smact_mean') is not None:
                        extra = (f" | SMACT {g['smact_mean']:5.1f}% "
                                 f"SMOCC {g.get('smocc_mean', 0):5.1f}% "
                                 f"DRAM {g.get('drama_mean', 0):5.1f}% "
                                 f"FP64 {g.get('fp64a_mean', 0):5.1f}%")
                    mem = (f"| mem peak {g['mem_used_peak_mib']/1024:5.1f} GB "
                           if g.get('mem_used_peak_mib') else '| ')
                    print(f"{e['size']:6s} {e['uid']:12s} nao={nao:4d} "
                          f"{xc:7s} E={r['e_tot']:.8f} {r['wall']:7.1f}s "
                          f"cyc={r['cycles']:3d}{'' if r['converged'] else ' NOT CONV'}"
                          f" | util mean {g.get('util_mean', 0):5.1f}% "
                          f"med {g.get('util_median', 0):3.0f}% "
                          f"steady {s.get('util_mean', float('nan')):5.1f}%"
                          f"{extra} "
                          f"{mem}| {g.get('n_samples', 0)} samples", flush=True)

            if args.ecp_breakout and last_wall:
                rec = ecp_breakout(e, args, paths, gpu_idx, last_wall)
                if rec is not None:
                    with open(args.out, 'a') as fo:
                        fo.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
