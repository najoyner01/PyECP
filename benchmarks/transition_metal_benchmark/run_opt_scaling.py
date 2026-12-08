#!/usr/bin/env python
"""Multi-GPU strong-scaling probe on ONE node: single-point SCF + gradient
probes followed by a full geomeTRIC geometry optimisation, all timed per
step, on whatever GPUs CUDA_VISIBLE_DEVICES exposes.

Companion to run_bench.py (same systems, same Mole builder, same settings).
Meant to be launched three times -- 1, 2 and 4 A100s -- by
run_opt_scaling.sbatch so the three records differ only in `num_devices`.

    python run_opt_scaling.py --only rev_xx11160 --xc pbe0 \
        --probe-functionals pbe pbe0 --out results_opt_scaling_g4.jsonl

Records (JSON lines, one file per GPU count):

    kind=meta     provenance incl. num_devices, gpu names, p2p flag
    kind=probe    one per --probe-functionals entry: scf_wall, cycles,
                  grad_wall for a single point at the upstream geometry
    kind=step     one per optimiser energy+gradient evaluation during the
                  optimisation: scf_wall, cycles, grad_wall, e_tot, |g|
    kind=summary  converged?, n_steps, total wall, final energy

The per-step SCF/gradient split comes from wrapping the SCF scanner's
kernel() inside the gradient scanner, so geomeTRIC itself is untouched.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import systems_microsoft as sysmod  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--only', default='rev_xx11160',
                   help='system uid from systems_microsoft (default rev_xx11160)')
    p.add_argument('--basis', default='def2-tzvp')
    p.add_argument('--xc', default='pbe0', help='functional for the optimisation')
    p.add_argument('--probe-functionals', nargs='*', default=['pbe', 'pbe0'],
                   help='single-point SCF+gradient probes run before the optimisation')
    p.add_argument('--grid', nargs=2, type=int, default=[75, 302])
    p.add_argument('--conv-tol', type=float, default=1e-9)
    p.add_argument('--max-cycle', type=int, default=100)
    p.add_argument('--max-steps', type=int, default=60,
                   help='geomeTRIC maxsteps (each step = one SCF + one gradient)')
    p.add_argument('--probe-verbose', type=int, default=5,
                   help='mf.verbose during probes; 5 prints gpu4pyscf per-term timers')
    p.add_argument('--out', default=None)
    p.add_argument('--smoke', action='store_true',
                   help='tiny AgCl/def2-svp system, 2 steps: API check on a login GPU')
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# helpers

def git_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'],
                                       cwd=HERE, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def sync_all():
    import cupy
    from gpu4pyscf.lib import multi_gpu
    multi_gpu.synchronize()
    cupy.cuda.Stream.null.synchronize()


def free_gpu():
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def append(path, rec):
    with open(path, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def metadata(args):
    import numpy
    import pyscf
    import cupy
    from gpu4pyscf import __config__ as cfg
    n = cupy.cuda.runtime.getDeviceCount()
    names = []
    for i in range(n):
        names.append(cupy.cuda.runtime.getDeviceProperties(i)['name'].decode())
    import gpu4pyscf
    return {
        'kind': 'meta',
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'hostname': socket.gethostname(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'slurm_array_job_id': os.environ.get('SLURM_ARRAY_JOB_ID'),
        'slurm_array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID'),
        'slurm_nodelist': os.environ.get('SLURM_JOB_NODELIST'),
        'wall_limit': os.environ.get('BENCH_WALL_LIMIT'),
        'exclusive': os.environ.get('BENCH_EXCLUSIVE'),
        'shard_group': os.environ.get('BENCH_GROUP', 'opt_scaling'),
        'argv': sys.argv[1:],
        'git_commit': git_commit(),
        'num_devices': int(cfg.num_devices),
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpus': names,
        'p2p_access': bool(getattr(cfg, '_p2p_access', False)),
        'only': args.only, 'basis': args.basis, 'xc': args.xc,
        'probe_functionals': args.probe_functionals,
        'grid': list(args.grid), 'conv_tol': args.conv_tol,
        'max_cycle': args.max_cycle, 'max_steps': args.max_steps,
        'density_fit': False,
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        'python': sys.version.split()[0], 'numpy': numpy.__version__,
        'pyscf': pyscf.__version__, 'gpu4pyscf': gpu4pyscf.__version__,
        'gpu4pyscf_path': gpu4pyscf.__file__, 'cupy': cupy.__version__,
        'cuda_runtime': cupy.cuda.runtime.runtimeGetVersion(),
    }


def build_mol(args):
    if args.smoke:
        from pyscf import gto
        return gto.M(atom='Ag 0 0 0; Cl 0 0 2.4', basis='def2-svp',
                     verbose=0), {'uid': 'smoke_AgCl', 'formula': 'AgCl'}
    entries = list(sysmod.iter_systems([args.only]))
    if len(entries) != 1:
        sys.exit(f'--only {args.only} matched {len(entries)} systems')
    entry = entries[0]
    return sysmod.build_mol(entry, args.basis), entry


def build_mf(mol, xc, args, verbose=3):
    from gpu4pyscf.dft import rks
    mf = rks.RKS(mol, xc=xc)
    mf.grids.atom_grid = tuple(args.grid)
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    mf.verbose = verbose
    return mf


def grad_stats(g):
    import numpy as np
    g = np.asarray(g)
    return {'grad_max': float(np.abs(g).max()),
            'grad_rms': float(np.sqrt((g**2).mean()))}


# --------------------------------------------------------------------------- #
# phase 1: single-point probes

def probe(mol, xc, args):
    mf = build_mf(mol, xc, args, verbose=args.probe_verbose)
    sync_all()
    t0 = time.perf_counter()
    e_tot = mf.kernel()
    sync_all()
    t1 = time.perf_counter()
    g = mf.nuc_grad_method()
    g.verbose = args.probe_verbose
    grad = g.kernel()
    sync_all()
    t2 = time.perf_counter()
    rec = {'kind': 'probe', 'xc': xc, 'e_tot': float(e_tot),
           'converged': bool(mf.converged), 'cycles': int(mf.cycles),
           'ngrids': int(mf.grids.coords.shape[0]),
           'scf_wall': t1 - t0, 'grad_wall': t2 - t1,
           'scf_per_cycle': (t1 - t0) / max(1, int(mf.cycles))}
    rec.update(grad_stats(grad))
    del g, mf
    free_gpu()
    return rec


# --------------------------------------------------------------------------- #
# phase 2: optimisation with per-step timing

def optimize(mol, args, out, traj_path, meta):
    from pyscf.geomopt import geometric_solver
    from pyscf import lib

    mf = build_mf(mol, args.xc, args, verbose=3)
    g_scan = mf.nuc_grad_method().as_scanner()
    base = g_scan.base                      # the SCF scanner

    state = {'scf_wall': 0.0, 'cycles': -1, 'scf_converged': None}
    orig_kernel = base.kernel

    def timed_kernel(*a, **kw):
        sync_all()
        t0 = time.perf_counter()
        e = orig_kernel(*a, **kw)
        sync_all()
        state['scf_wall'] = time.perf_counter() - t0
        state['cycles'] = int(getattr(base, 'cycles', -1))
        state['scf_converged'] = bool(base.converged)
        return e

    base.kernel = timed_kernel

    step = {'i': 0}
    t_opt0 = time.perf_counter()

    def scan(mol_i):
        step['i'] += 1
        sync_all()
        t0 = time.perf_counter()
        e, grad = g_scan(mol_i)
        sync_all()
        total = time.perf_counter() - t0
        rec = {'kind': 'step', 'step': step['i'], 'xc': args.xc,
               'num_devices': meta['num_devices'],
               'e_tot': float(e), 'scf_wall': state['scf_wall'],
               'cycles': state['cycles'],
               'scf_converged': state['scf_converged'],
               'grad_wall': total - state['scf_wall'], 'step_wall': total,
               'elapsed': time.perf_counter() - t_opt0}
        rec.update(grad_stats(grad))
        append(out, rec)
        with open(traj_path, 'a') as f:
            f.write(f'{mol_i.natm}\nstep {step["i"]} E={float(e):.10f}\n')
            for sym, xyz in zip(mol_i.elements, mol_i.atom_coords(unit='Angstrom')):
                f.write(f'{sym:3s} {xyz[0]:16.10f} {xyz[1]:16.10f} {xyz[2]:16.10f}\n')
        print(f'step {step["i"]:3d}  E={float(e):.8f}  scf={state["scf_wall"]:7.1f}s '
              f'cyc={state["cycles"]:3d}  grad={total - state["scf_wall"]:7.1f}s  '
              f'|g|max={rec["grad_max"]:.2e}', flush=True)
        return e, grad

    fake = geometric_solver.as_pyscf_method(mol, scan)
    maxsteps = 2 if args.smoke else args.max_steps
    t0 = time.perf_counter()
    conv = None
    try:
        opt = geometric_solver.GeometryOptimizer(fake)
        opt.max_cycle = maxsteps
        opt.kernel()
        conv = bool(opt.converged)
        mol_f = opt.mol
    except Exception as exc:
        append(out, {'kind': 'summary', 'converged': False,
                     'error': f'{type(exc).__name__}: {exc}',
                     'n_steps': step['i'], 'opt_wall': time.perf_counter() - t0,
                     'num_devices': meta['num_devices']})
        raise
    append(out, {'kind': 'summary', 'converged': conv, 'n_steps': step['i'],
                 'opt_wall': time.perf_counter() - t0,
                 'num_devices': meta['num_devices'],
                 'e_final': float(base.e_tot), 'trajectory': traj_path,
                 'final_atoms': [[s, *map(float, c)] for s, c in
                                 zip(mol_f.elements, mol_f.atom_coords(unit='Angstrom'))]})
    return conv


# --------------------------------------------------------------------------- #

def main(argv=None):
    args = parse_args(argv)
    from pyscf import lib
    lib.num_threads(int(os.environ.get('OMP_NUM_THREADS', 16)))

    meta = metadata(args)
    nd = meta['num_devices']
    tag = 'smoke' if args.smoke else args.only
    out = args.out or os.path.join(HERE, f'results_opt_scaling_{tag}_g{nd}.jsonl')
    traj = os.path.splitext(out)[0] + '.traj.xyz'
    if os.path.exists(traj):
        os.remove(traj)
    append(out, meta)
    print(f'num_devices={nd} gpus={meta["gpus"]} p2p={meta["p2p_access"]} -> {out}',
          flush=True)

    mol, entry = build_mol(args)
    print(f'{entry["uid"]} {entry["formula"]} natm={mol.natm} nao={mol.nao} '
          f'basis={args.basis}', flush=True)
    base = {'formula': entry['uid'], 'compound': entry['formula'],
            'natm': int(mol.natm), 'nao': int(mol.nao), 'basis': args.basis,
            'num_devices': nd}

    for xc in args.probe_functionals:
        try:
            rec = probe(mol, xc, args)
            print(f'probe {xc:7s} E={rec["e_tot"]:.8f} scf={rec["scf_wall"]:8.1f}s '
                  f'cyc={rec["cycles"]:3d} ({rec["scf_per_cycle"]:.1f} s/cyc) '
                  f'grad={rec["grad_wall"]:8.1f}s', flush=True)
        except Exception as exc:
            rec = {'kind': 'probe', 'xc': xc, 'error': f'{type(exc).__name__}: {exc}'}
            print(f'probe {xc} FAILED {rec["error"]}', flush=True)
            free_gpu()
        append(out, dict(base, **rec))

    print(f'=== optimisation {args.xc} ===', flush=True)
    conv = optimize(mol, args, out, traj, meta)
    print(f'optimisation converged={conv} -> {out}', flush=True)
    return 0 if conv else 2


if __name__ == '__main__':
    sys.exit(main())
