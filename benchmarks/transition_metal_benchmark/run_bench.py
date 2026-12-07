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

"""Single-point DFT benchmark on the Microsoft transition-metal set, GPU vs CPU.

The 112 transition-metal complexes of `systems_microsoft.py` at def2-TZVP with
the same six functionals as `inorganic_benchmark` (SVWN, PBE, TPSS, B3LYP,
PBE0, M06-2X), direct SCF, grid (75, 302), conv_tol 1e-9. For every
(molecule, functional, device) it records total energy, wall time, SCF cycles
and grid size to `results_microsoft.jsonl`; `make_report.py` turns that into
tables and figures and sets the gpu4pyscf timings next to Microsoft's own
def2-TZVPP numbers.

    python run_bench.py                         # full sweep, both devices
    python run_bench.py --only Mo W             # subset by metal, block or id
    python run_bench.py --devices gpu           # GPU only
    python run_bench.py --resume                # skip records already present
    python run_bench.py --dry-run               # list the work, no SCF

The record format and the fairness rules are the ones of
`inorganic_benchmark/run_bench.py`: the CPU reference is built FRESH from the
Mole (never `to_cpu()` of a converged GPU object), both devices get identical
geometry, basis, ECP, grid, threshold and guess, and the Mole is rebuilt per
device so neither inherits the other's integral caches.

WHAT IS DIFFERENT FROM THE 19-COMPLEX LADDER. These molecules are 367-2767 AO,
5-10x the old QZ rung, and there is one basis, not three. Direct SCF on the
CPU does not scale to the top of that range inside a wall clock: the 492-AO
hexachlorides already took ~2 min per hybrid SCF at 16 threads, and the cost
grows roughly as nao^2.5-3 with screening. So, as on the LANL set, the CPU leg
is skipped above `--max-nao-cpu` (default 1000 AO, which pairs 48 of the 112
systems) and recorded as a skip, not a failure; the GPU still sweeps all 112.
Raise the cap and resubmit with --resume to pair more.

Systems run smallest-AO first, so a job that hits the wall clock leaves the
paired, cheap end complete rather than a random scatter.

Density fitting is OFF by default to stay comparable with the ladder and with
Microsoft's direct-SCF numbers; `--density-fit` turns it on for both devices.
"""

import argparse
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import systems_microsoft as sysmod  # noqa: E402

DEFAULT_FUNCTIONALS = ['svwn', 'pbe', 'tpss', 'b3lyp', 'pbe0', 'm06-2x']
DEFAULT_BASIS = 'def2-tzvp'
DEFAULT_MAX_CYCLE = 100
DEFAULT_MAX_NAO_CPU = 1000
DEFAULT_OUT = os.path.join(HERE, 'results_microsoft.jsonl')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--basis', default=DEFAULT_BASIS,
                   help='orbital basis AND ECP name on every atom (def2 sets '
                        'carry both; the 3d metals and light ligands have no '
                        'ECP and run all-electron)')
    p.add_argument('--functionals', nargs='+', default=DEFAULT_FUNCTIONALS)
    p.add_argument('--devices', nargs='+', default=['gpu', 'cpu'],
                   choices=['gpu', 'cpu'])
    p.add_argument('--only', nargs='*', default=None,
                   help='restrict to these ids, formulas, metals or d blocks '
                        '(e.g. --only Mo W, --only 3d, --only rev_xx11161)')
    p.add_argument('--exclude', nargs='*', default=None,
                   help='drop these ids, formulas, metals or d blocks from '
                        'the sweep; applied after --only. Used by the main '
                        'sbatch to hold back the two ill-converging Cr '
                        'complexes, which have their own runners')
    p.add_argument('--cpu-threads', type=int, default=16)
    p.add_argument('--grid', nargs=2, type=int, default=[75, 302],
                   metavar=('NRAD', 'NANG'))
    p.add_argument('--conv-tol', type=float, default=1e-9)
    p.add_argument('--max-cycle', type=int, default=DEFAULT_MAX_CYCLE)
    # SCF convergence aids. All default to None/False, i.e. exactly the
    # behaviour of every run recorded before they existed -- a record written
    # without these flags is directly comparable to the old ones. Setting any
    # of them is stamped into the record (see `scf_opts`) so a stabilised run
    # can never be mistaken for a plain one.
    p.add_argument('--damp', type=float, default=None,
                   help='Fock damping factor applied before DIIS kicks in '
                        '(e.g. 0.3); default none')
    p.add_argument('--level-shift', type=float, default=None,
                   help='virtual level shift in Hartree (e.g. 0.3), released '
                        'automatically once converged; default none')
    p.add_argument('--diis-start-cycle', type=int, default=None,
                   help='delay DIIS until this cycle, letting damping settle '
                        'the density first; default PySCF/gpu4pyscf value')
    p.add_argument('--init-guess', default=None,
                   choices=['minao', 'atom', 'huckel', '1e', 'vsap'],
                   help='SCF initial guess; default is the library default '
                        '(minao)')
    p.add_argument('--second-order', action='store_true',
                   help='wrap the SCF in the second-order (Newton/CIAH) '
                        'solver. Changes what is being timed -- use it to get '
                        'a converged reference energy, not a device timing '
                        'comparable to the first-order sweep')
    p.add_argument('--density-fit', action='store_true',
                   help='density fit J/K on BOTH devices (default: direct SCF)')
    p.add_argument('--auxbasis', default='def2-universal-jkfit',
                   help='DF auxiliary basis when --density-fit is on')
    p.add_argument('--max-nao-cpu', type=int, default=DEFAULT_MAX_NAO_CPU,
                   help='skip the CPU leg above this many AO, recording a '
                        f'skip rather than an error (default {DEFAULT_MAX_NAO_CPU}; '
                        '0 = unlimited)')
    p.add_argument('--shard', default=None, metavar='I/K',
                   help='run only shard I of K (1-based, e.g. --shard 2/4). '
                        'Systems are dealt round-robin in AO order, so every '
                        'shard gets a comparable mix of cheap and expensive '
                        'ones and the K jobs finish together. Each shard '
                        'MUST use its own --out: concurrent jobs appending '
                        'to one JSONL will interleave writes')
    p.add_argument('--max-nao', type=int, default=None,
                   help='drop systems above this many AO from the sweep '
                        'entirely (both devices); default unlimited')
    p.add_argument('--repeat', type=int, default=1,
                   help='timed repeats per run; the minimum wall time is kept')
    p.add_argument('--out', default=DEFAULT_OUT)
    p.add_argument('--resume', action='store_true',
                   help='skip (system, functional, device) already recorded')
    p.add_argument('--no-warmup', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--manifest', default=None, metavar='PATH',
                   help='write a JSON manifest of exactly what this '
                        'invocation would run -- every (system, functional, '
                        'device) with its status (run / already recorded / '
                        'over CPU cap), the SCF settings, the shard, and the '
                        'cost estimate -- then exit without running. The '
                        'sbatch runners call this before srun so the plan is '
                        'on disk before the first SCF; make_manifest.py '
                        'assembles these per shard group')
    args = p.parse_args(argv)
    args.basis = args.basis.lower()
    if args.shard is not None:
        try:
            i, k = (int(x) for x in str(args.shard).split('/'))
        except ValueError:
            p.error(f'--shard wants I/K, got {args.shard!r}')
        if k < 1 or not 1 <= i <= k:
            p.error(f'--shard {args.shard}: need 1 <= I <= K and K >= 1')
        args.shard = (i, k)
    if args.max_nao_cpu is not None and args.max_nao_cpu <= 0:
        args.max_nao_cpu = None
    return args


# --------------------------------------------------------------------------- #
# bookkeeping (same JSONL conventions as inorganic_benchmark)

def opts_key(opts):
    """Hashable, order-independent signature of an scf_opts dict."""
    return tuple(sorted((k, str(v)) for k, v in (opts or {}).items()))


def load_done(path):
    """(uid, xc, basis, device, method, scf_opts) already recorded without
    error. A `skipped` record (CPU over the AO cap) does not count as done.

    scf_opts is part of the key: a plain record must not satisfy --resume for
    a damped or second-order rerun of the same point, nor the other way
    round. Records written before scf_opts existed carry no key and read back
    as the empty signature, which is exactly what a plain run produces."""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (rec.get('kind') == 'run' and not rec.get('error')
                    and not rec.get('skipped')):
                done.add((rec['formula'], rec['xc'], rec['basis'],
                          rec['device'], rec.get('method', 'rks'),
                          opts_key(rec.get('scf_opts'))))
    return done


def append(path, rec):
    with open(path, 'a') as fh:
        fh.write(json.dumps(rec) + '\n')
        fh.flush()
        os.fsync(fh.fileno())


def git_commit():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=HERE,
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def metadata(args):
    import numpy
    import pyscf
    meta = {
        'kind': 'meta',
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'hostname': socket.gethostname(),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'slurm_array_job_id': os.environ.get('SLURM_ARRAY_JOB_ID'),
        'slurm_array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID'),
        'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
        'slurm_nodelist': os.environ.get('SLURM_JOB_NODELIST'),
        # the sbatch exports these; see run_bench_ms_*.sbatch
        'wall_limit': os.environ.get('BENCH_WALL_LIMIT'),
        'exclusive': os.environ.get('BENCH_EXCLUSIVE'),
        'shard_group': os.environ.get('BENCH_GROUP'),
        'argv': sys.argv[1:],
        'shard': ('%d/%d' % args.shard) if args.shard else None,
        'scf_opts': scf_opts(args),
        'only': args.only,
        'exclude': args.exclude,
        'git_commit': git_commit(),
        'systems': 'microsoft',
        'method': 'auto',
        'basis': args.basis,
        'bases': [args.basis],
        'functionals': args.functionals,
        'devices': args.devices,
        'grid': list(args.grid),
        'conv_tol': args.conv_tol,
        'max_cycle': args.max_cycle,
        'density_fit': args.density_fit,
        'auxbasis': args.auxbasis if args.density_fit else None,
        'max_nao_cpu': args.max_nao_cpu,
        'max_nao': args.max_nao,
        'repeat': args.repeat,
        'cpu_threads': args.cpu_threads,
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        'python': sys.version.split()[0],
        'numpy': numpy.__version__,
        'pyscf': pyscf.__version__,
    }
    try:
        import gpu4pyscf
        meta['gpu4pyscf'] = gpu4pyscf.__version__
        meta['gpu4pyscf_path'] = gpu4pyscf.__file__
    except Exception as exc:
        meta['gpu4pyscf'] = f'unavailable: {exc}'
    try:
        import cupy
        meta['cupy'] = cupy.__version__
        props = cupy.cuda.runtime.getDeviceProperties(0)
        meta['gpu'] = props['name'].decode()
        meta['cuda_runtime'] = cupy.cuda.runtime.runtimeGetVersion()
        from gpu4pyscf.lib import cutensor
        meta['contract_engine'] = 'cupy' if cutensor.cutensor is None else 'cutensor'
    except Exception as exc:
        meta['cupy'] = f'unavailable: {exc}'
    return meta


# --------------------------------------------------------------------------- #
# the runs

def build_mf(device, mol, xc, args):
    """SCF object for one (device, molecule, functional). Everything here is a
    function of (mol, xc, args) only. The set is closed shell throughout, so
    this is always RKS."""
    if device == 'gpu':
        from gpu4pyscf.dft import rks
        mf = rks.RKS(mol, xc=xc)
    else:
        from pyscf import dft
        mf = dft.RKS(mol, xc=xc)          # FRESH -- never to_cpu()
    if args.density_fit:
        mf = mf.density_fit(auxbasis=args.auxbasis)
    mf.grids.atom_grid = tuple(args.grid)
    mf.conv_tol = args.conv_tol
    mf.max_cycle = args.max_cycle
    mf.verbose = 0

    # Convergence aids, applied identically on both devices so a stabilised
    # run stays a fair GPU-vs-CPU comparison. Each is a no-op when unset.
    if args.init_guess is not None:
        mf.init_guess = args.init_guess
    if args.damp is not None:
        mf.damp = args.damp
    if args.level_shift is not None:
        mf.level_shift = args.level_shift
    if args.diis_start_cycle is not None:
        mf.diis_start_cycle = args.diis_start_cycle

    # Second order LAST: newton() wraps the configured first-order object, so
    # the settings above are inherited by the wrapper rather than discarded.
    if args.second_order:
        mf = mf.newton()
        mf.conv_tol = args.conv_tol
        mf.max_cycle = args.max_cycle
        mf.verbose = 0
    return mf


def scf_opts(args):
    """The non-default SCF settings of this run, stamped into every record.

    Empty dict for a plain sweep, so old records and new ones compare
    directly; non-empty marks a run whose timing is NOT comparable to the
    first-order default sweep."""
    opts = {}
    for name in ('damp', 'level_shift', 'diis_start_cycle', 'init_guess'):
        val = getattr(args, name)
        if val is not None:
            opts[name] = val
    if args.second_order:
        opts['second_order'] = True
    if args.max_cycle != DEFAULT_MAX_CYCLE:
        opts['max_cycle'] = args.max_cycle
    if args.conv_tol != 1e-9:
        opts['conv_tol'] = args.conv_tol
    return opts


# Per-cycle wall-time model, fitted to job 59601963 (367-692 AO, converged
# runs only, the two non-converged Cr systems excluded). Used ONLY to size
# shards and to put an estimate in the manifest; nothing in the measurement
# depends on it. It is an extrapolation above 692 AO -- treat as a lower
# bound. (device, hybrid?) -> (prefactor, exponent) in seconds per cycle.
COST_MODEL = {
    ('gpu', False): (3.517e-02, 0.56),
    ('gpu', True): (2.064e-06, 2.25),
    ('cpu', False): (9.689e-08, 2.98),
    ('cpu', True): (9.128e-08, 3.01),
}
COST_MODEL_CYCLES = 20          # median observed 17, max 42
HYBRIDS = {'b3lyp', 'pbe0', 'm06-2x', 'wb97x', 'wb97x-d', 'wb97x-v'}


def est_wall(device, xc, nao, cycles=COST_MODEL_CYCLES):
    a, b = COST_MODEL[(device, xc.lower() in HYBRIDS)]
    return a * nao ** b * cycles


def cpu_skipped(device, nao, args):
    return (device == 'cpu' and args.max_nao_cpu is not None
            and nao > args.max_nao_cpu)


def free_gpu():
    try:
        import cupy
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def sync_gpu():
    import cupy
    cupy.cuda.Stream.null.synchronize()


def run_one(device, entry, xc, args):
    """Time one SCF. The Mole is rebuilt per device and per repeat so neither
    device inherits the other's integral caches."""
    best = None
    for _ in range(max(1, args.repeat)):
        mol = sysmod.build_mol(entry, args.basis)
        mf = build_mf(device, mol, xc, args)
        if device == 'gpu':
            sync_gpu()
        t0 = time.perf_counter()
        e_tot = mf.kernel()
        if device == 'gpu':
            sync_gpu()
        wall = time.perf_counter() - t0
        if best is None or wall < best['wall']:
            best = {
                'e_tot': float(e_tot),
                'wall': wall,
                'converged': bool(mf.converged),
                'cycles': int(getattr(mf, 'cycles', -1)),
                'ngrids': int(mf.grids.coords.shape[0]),
            }
        del mf, mol
        if device == 'gpu':
            free_gpu()
    return best


def warmup(functionals, args):
    """One-time NVRTC / libxc compilation per functional on tiny molecules:
    one with a def2-ECP (AgCl) and one all-electron 3d metal (CrO), since the
    set has both kinds and the kernels differ."""
    from pyscf import gto
    from gpu4pyscf.dft import rks
    passes = [
        ('RKS/ECP', gto.M(atom='Ag 0 0 0; Cl 0 0 2.28', basis=args.basis,
                          ecp=args.basis, verbose=0)),
        ('RKS/all-electron 3d', gto.M(atom='Cr 0 0 0; O 0 0 1.62',
                                      basis=args.basis, verbose=0)),
    ]
    for label, mol in passes:
        print(f'warm-up {label} (tiny, results discarded):', end=' ', flush=True)
        for xc in functionals:
            try:
                mf = rks.RKS(mol, xc=xc)
                if args.density_fit:
                    mf = mf.density_fit(auxbasis=args.auxbasis)
                mf.grids.atom_grid = (29, 50)
                mf.conv_tol = 1e-6
                mf.verbose = 0
                mf.kernel()
                print(xc, end=' ', flush=True)
            except Exception as exc:
                print(f'{xc}(FAILED: {type(exc).__name__})', end=' ', flush=True)
            finally:
                free_gpu()
        print()


def main(argv=None):
    args = parse_args(argv)

    from pyscf import lib
    lib.num_threads(args.cpu_threads)

    entries = list(sysmod.iter_systems(args.only))
    if not entries:
        sys.exit(f'no systems matched --only {args.only}')

    if args.exclude:
        drop = {str(x).lower() for x in args.exclude}
        kept = [e for e in entries
                if not (e['uid'].lower() in drop
                        or e['formula'].lower() in drop
                        or e['metal'].lower() in drop
                        or e['block'].lower() in drop)]
        n_dropped = len(entries) - len(kept)
        entries = kept
        print(f'--exclude {" ".join(args.exclude)} -> dropped {n_dropped} '
              f'system(s), {len(entries)} remain')
        if not entries:
            sys.exit(f'--exclude {args.exclude} removed every system')

    # nao per entry up front (a Mole is milliseconds); order the sweep by
    # size so a wall-clock kill leaves the cheap, paired end complete.
    sized = []
    for e in entries:
        mol = sysmod.build_mol(e, args.basis)
        if args.max_nao is not None and mol.nao > args.max_nao:
            continue
        sized.append((mol.nao, e, mol))
    sized.sort(key=lambda t: (t[0], t[1]['uid']))
    if not sized:
        sys.exit(f'every matched system is above --max-nao {args.max_nao}')

    # Shard AFTER the size sort: dealing round-robin down the AO-ordered list
    # gives every shard the same mix of cheap and expensive systems, so K
    # concurrent jobs finish at roughly the same time. Slicing the list into
    # K contiguous blocks instead would hand one job all the big ones.
    if args.shard is not None:
        i, k = args.shard
        total = len(sized)
        sized = sized[i - 1::k]
        if not sized:
            sys.exit(f'--shard {i}/{k}: nothing in this shard '
                     f'({total} systems available)')
        print(f'shard {i}/{k}: {len(sized)} of {total} systems')

    todo = len(sized) * len(args.functionals) * len(args.devices)
    done = load_done(args.out) if args.resume else set()
    opts = scf_opts(args)
    okey = opts_key(opts)
    if opts:
        print(f'non-default SCF settings: {opts}')
        print('  -> these records are NOT timing-comparable to the '
              'plain sweep')
    n_pairable = sum(1 for nao, _, _ in sized
                     if not cpu_skipped('cpu', nao, args))
    print(f'systems={len(sized)} basis={args.basis} '
          f'functionals={len(args.functionals)} devices={args.devices} '
          f'-> {todo} runs, {len(done)} already recorded')
    print(f'AO range {sized[0][0]}-{sized[-1][0]}; CPU leg on '
          f'{n_pairable}/{len(sized)} systems'
          + (f' (cap {args.max_nao_cpu} AO)' if args.max_nao_cpu else ''))
    if args.density_fit:
        print(f'density fitting ON, auxbasis={args.auxbasis}')

    if args.manifest:
        # Built from the SAME `sized` / `done` / `okey` the run loop uses, so
        # this cannot disagree with what actually runs.
        points = []
        est_total = {'gpu': 0.0, 'cpu': 0.0}
        for nao, entry, mol_meta in sized:
            for xc in args.functionals:
                for dev in args.devices:
                    key = (entry['uid'], xc, args.basis, dev, 'rks', okey)
                    if cpu_skipped(dev, nao, args):
                        status = 'over_cpu_cap'
                    elif key in done:
                        status = 'already_recorded'
                    else:
                        status = 'run'
                    pt = {
                        'uid': entry['uid'],
                        'formula': entry['formula'],
                        'metal': entry['metal'],
                        'block': entry['block'],
                        'natm': int(mol_meta.natm),
                        'nao': int(nao),
                        'has_ecp': bool(mol_meta.has_ecp()),
                        'xc': xc,
                        'device': dev,
                        'status': status,
                        'est_wall_s': (round(est_wall(dev, xc, nao), 1)
                                       if status == 'run' else 0.0),
                    }
                    if status == 'run':
                        est_total[dev] += pt['est_wall_s']
                    points.append(pt)
        manifest = {
            'kind': 'manifest',
            'written': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'meta': metadata(args),
            'settings': {
                'basis': args.basis,
                'functionals': args.functionals,
                'devices': args.devices,
                'grid': list(args.grid),
                'conv_tol': args.conv_tol,
                'max_cycle': args.max_cycle,
                'cpu_threads': args.cpu_threads,
                'density_fit': args.density_fit,
                'max_nao_cpu': args.max_nao_cpu,
                'max_nao': args.max_nao,
                'scf_opts': opts,
                'timing_comparable_to_plain_sweep': not opts,
            },
            'selection': {
                'only': args.only,
                'exclude': args.exclude,
                'shard': ('%d/%d' % args.shard) if args.shard else None,
                'n_systems': len(sized),
                'nao_min': int(sized[0][0]),
                'nao_max': int(sized[-1][0]),
            },
            'cost_model': {
                'per_cycle': {f'{d}/{"hybrid" if h else "pure"}': list(v)
                              for (d, h), v in COST_MODEL.items()},
                'assumed_cycles': COST_MODEL_CYCLES,
                'fitted_on': 'job 59601963, 367-692 AO, converged runs; '
                             'LOWER BOUND above 692 AO',
            },
            'counts': {
                'run': sum(p['status'] == 'run' for p in points),
                'already_recorded': sum(p['status'] == 'already_recorded'
                                        for p in points),
                'over_cpu_cap': sum(p['status'] == 'over_cpu_cap'
                                    for p in points),
            },
            'est_wall_s': {k: round(v, 1) for k, v in est_total.items()},
            'est_wall_h_total': round(sum(est_total.values()) / 3600, 2),
            'out': os.path.abspath(args.out),
            'points': points,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.manifest)),
                    exist_ok=True)
        with open(args.manifest, 'w') as fh:
            json.dump(manifest, fh, indent=1)
        print(f'manifest -> {args.manifest}: {manifest["counts"]} '
              f'est {manifest["est_wall_h_total"]} h')
        return 0

    if args.dry_run:
        for nao, entry, _ in sized:
            for xc in args.functionals:
                for dev in args.devices:
                    key = (entry['uid'], xc, args.basis, dev, 'rks', okey)
                    if cpu_skipped(dev, nao, args):
                        flag = 'cap '
                    elif key in done:
                        flag = 'skip'
                    else:
                        flag = 'run '
                    print(f'  {flag} {entry["metal"]:3s} {entry["uid"]:14s} '
                          f'{entry["formula"]:22s} nao={nao:5d} {xc:8s} {dev}')
        return 0

    append(args.out, metadata(args))
    if 'gpu' in args.devices and not args.no_warmup:
        warmup(args.functionals, args)

    t_start = time.perf_counter()
    n_ok = n_skip = n_fail = n_cap = 0

    for nao, entry, mol_meta in sized:
        base = {
            'kind': 'run',
            'element': entry['metal'],
            'formula': entry['uid'],
            'compound': entry['formula'],
            'block': entry['block'],
            'coordination_number': entry['coordination_number'],
            'first_shell': entry['first_shell'],
            'charge': mol_meta.charge,
            'spin': entry['spin'],
            'method': 'rks',
            'basis': args.basis,
            'zeta': args.basis,
            'geometry': 'upstream',
            'natm': int(mol_meta.natm),
            'nao': int(mol_meta.nao),
            'nelectron': int(mol_meta.nelectron),
            'nelec_core': int(sum(mol_meta.atom_nelec_core(i)
                                  for i in range(mol_meta.natm))),
            'cpu_threads': args.cpu_threads,
            'shard': ('%d/%d' % args.shard) if args.shard else None,
            'scf_opts': opts,
            'density_fit': args.density_fit,
            'auxbasis': args.auxbasis if args.density_fit else None,
            # Microsoft's own def2-TZVPP numbers, carried for the report.
            'ms_nbasis_tzvpp': entry['ms_nbasis_tzvpp'],
            'ms_wb97x_time': entry['ms_wb97x']['time_s'],
            'ms_wb97x_cycles': entry['ms_wb97x']['iterations'],
            'ms_m062x_time': entry['ms_m062x']['time_s'],
            'ms_m062x_cycles': entry['ms_m062x']['iterations'],
            'ms_m062x_e': entry['ms_m062x']['energy'],
        }
        tag = f'{entry["metal"]:3s} {entry["uid"]:14s}'
        for xc in args.functionals:
            for device in args.devices:
                if (entry['uid'], xc, args.basis, device,
                        'rks', okey) in done:
                    n_skip += 1
                    continue
                if cpu_skipped(device, nao, args):
                    n_cap += 1
                    reason = f'nao {nao} > max-nao-cpu {args.max_nao_cpu}'
                    append(args.out, dict(base, xc=xc, device=device,
                                          skipped=reason))
                    print(f'{tag} nao={nao:5d} {xc:8s} {device:3s}  '
                          f'SKIPPED {reason}', flush=True)
                    continue
                rec = dict(base, xc=xc, device=device)
                try:
                    rec.update(run_one(device, entry, xc, args))
                    n_ok += 1
                    status = (f"E={rec['e_tot']:.8f} {rec['wall']:8.2f}s "
                              f"cyc={rec['cycles']:>3d}"
                              f"{'' if rec['converged'] else '  NOT CONVERGED'}")
                except Exception as exc:
                    rec['error'] = f'{type(exc).__name__}: {exc}'
                    n_fail += 1
                    status = f'FAILED {rec["error"][:70]}'
                    free_gpu()
                append(args.out, rec)
                print(f'{tag} nao={nao:5d} {xc:8s} {device:3s}  {status}',
                      flush=True)

    dt = time.perf_counter() - t_start
    print(f'\ndone: {n_ok} ok, {n_fail} failed, {n_skip} already recorded, '
          f'{n_cap} over the CPU AO cap in {dt/60:.1f} min -> {args.out}')
    print(f'next: python {os.path.join(HERE, "make_report.py")} --results {args.out}')
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
