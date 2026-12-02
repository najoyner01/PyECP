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

"""Assemble one human-readable manifest per shard group.

Each sbatch runner calls `run_bench.py --manifest` once per shard BEFORE its
first SCF, which leaves `manifests/<group>_s<I>of<K>.json` on disk: the exact
(system, functional, device) list that shard will attempt, with the SCF
settings, the shard assignment, and a cost estimate. This script reads all of
them for a group and writes `manifests/<group>.md`, and -- once results
exist -- fills in what actually happened next to what was planned.

    python make_manifest.py                   # every group present
    python make_manifest.py --group gpu       # one group
    python make_manifest.py --check           # also verify groups partition

Groups are the shard families:

    gpu     run_bench_ms_gpu.sbatch   110 systems, GPU, 4 shards
    cpu     run_bench_ms_cpu.sbatch    46 systems <=1000 AO, CPU, 6 shards
    cpubig  run_bench_cpubig.sbatch    64 systems  >1000 AO, CPU, one task per
                                       system (see make_cpubig_tasks.py)
    cr      run_bench_cr.sbatch        2 hard Cr systems, per-functional array,
                                       NON-DEFAULT SCF settings
    main    run_bench_microsoft.sbatch (legacy paired runner, if used)

--check asserts, across gpu + cpu + cpubig + cr, that every (system,
functional, device) the benchmark owes appears in exactly one shard with
status `run` or `already_recorded`, and that no point is claimed twice. It
exits non-zero otherwise. Run it after generating manifests and before
submitting.
"""

import argparse
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_DIR = os.path.join(HERE, 'manifests')
GROUPS = ['gpu', 'cpu', 'cpubig', 'cr', 'main']
FUNCS = ['svwn', 'pbe', 'tpss', 'b3lyp', 'pbe0', 'm06-2x']


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--group', choices=GROUPS, default=None)
    p.add_argument('--manifest-dir', default=MANIFEST_DIR)
    p.add_argument('--check', action='store_true',
                   help='verify gpu+cpu+cr shards partition the full set')
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# loading

def load_shards(mdir, group):
    """[(shard_tag, manifest_dict)] for one group, in shard order."""
    out = []
    for path in sorted(glob.glob(os.path.join(mdir, f'{group}_*.json'))):
        tag = os.path.basename(path)[len(group) + 1:-5]
        with open(path) as fh:
            out.append((tag, json.load(fh)))
    return out


def opts_key(opts):
    return tuple(sorted((k, str(v)) for k, v in (opts or {}).items()))


def load_results(path):
    """{(uid, xc, device, opts_key): record} from a results JSONL.

    If a point was run more than once (a resubmission after a kill, say), the
    LAST record wins, which is also what the report does."""
    recs = {}
    if not path or not os.path.exists(path):
        return recs
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get('kind') != 'run' or r.get('skipped'):
                continue
            k = (r['formula'], r['xc'], r['device'],
                 opts_key(r.get('scf_opts')))
            recs[k] = r
    return recs


def hms(sec):
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f'{h}:{m:02d}:{s:02d}' if h else f'{m}:{s:02d}'


# --------------------------------------------------------------------------- #
# rendering

def render_group(group, shards):
    A = []
    A.append(f'# Manifest — shard group `{group}`\n\n')
    if not shards:
        A.append('_no shard manifests present_\n')
        return ''.join(A)

    first = shards[0][1]
    S = first['settings']
    meta = first['meta']

    # Fields that may legitimately differ between shards of one group (the
    # cr group is one (system, functional) per task): show the union and say
    # so, rather than silently printing the first shard's value.
    def union(getter):
        seen = []
        for _, m in shards:
            for v in (getter(m) or []):
                if v not in seen:
                    seen.append(v)
        return seen
    all_funcs = union(lambda m: m['settings']['functionals'])
    all_devs = union(lambda m: m['settings']['devices'])
    all_only = union(lambda m: m['selection'].get('only'))
    all_excl = union(lambda m: m['selection'].get('exclude'))
    hetero = any(m['settings']['functionals'] != S['functionals']
                 or m['selection'].get('only') != first['selection'].get('only')
                 for _, m in shards)

    # ---- settings common to the group --------------------------------------
    A.append('## What this group runs\n\n')
    if hetero:
        A.append('Shards in this group differ in which system/functional '
                 'they cover (one pair per shard); the union is shown here '
                 'and the per-shard table below has the breakdown.\n\n')
    A.append('| setting | value |\n|---|---|\n')
    A.append(f'| basis | `{S["basis"]}` on every atom, def2-ECP where the '
             f'set defines one |\n')
    A.append(f'| functionals | {", ".join(all_funcs)} |\n')
    A.append(f'| devices | {", ".join(all_devs)} |\n')
    A.append(f'| method | RKS, direct SCF'
             f'{" with density fitting" if S["density_fit"] else ""} |\n')
    A.append(f'| grid | ({S["grid"][0]}, {S["grid"][1]}) |\n')
    A.append(f'| conv_tol | {S["conv_tol"]:g} |\n')
    mcs = sorted({m['settings']['max_cycle'] for _, m in shards})
    A.append(f'| max_cycle | {" / ".join(str(x) for x in mcs)} |\n')
    A.append(f'| CPU threads | {S["cpu_threads"]} |\n')
    if S.get('max_nao_cpu'):
        A.append(f'| CPU leg skipped above | {S["max_nao_cpu"]} AO |\n')
    if S.get('max_nao'):
        A.append(f'| systems dropped above | {S["max_nao"]} AO |\n')
    A.append(f'| wall limit | {meta.get("wall_limit") or "?"} |\n')
    A.append(f'| exclusive node | {meta.get("exclusive") or "?"} |\n')
    if all_excl:
        A.append(f'| excluded | {", ".join(all_excl)} |\n')
    if all_only:
        A.append(f'| restricted to | {", ".join(all_only)} |\n')
    A.append('\n')

    # ---- SCF aids: the thing transparency is most about -------------------
    A.append('## SCF convergence aids\n\n')
    opts_seen = {}
    for tag, m in shards:
        o = m['settings']['scf_opts']
        opts_seen.setdefault(json.dumps(o, sort_keys=True), []).append(tag)
    if list(opts_seen) == ['{}']:
        A.append('**None.** Every shard uses the library defaults: minao '
                 'guess, DIIS from the start, no damping, no level shift, '
                 'first-order SCF. Wall times are directly comparable to '
                 'every other plain record in this benchmark.\n\n')
    else:
        A.append('**This group uses NON-DEFAULT SCF settings.** Wall times '
                 'from these shards are reference-energy runs and must NOT '
                 'be quoted as GPU-vs-CPU speedups. The settings are '
                 'stamped into every result record as `scf_opts` and are '
                 'part of the resume key.\n\n')
        A.append('| scf_opts | shards |\n|---|---|\n')
        for o, tags in opts_seen.items():
            A.append(f'| `{o}` | {", ".join(tags)} |\n')
        A.append('\n')

    # ---- provenance --------------------------------------------------------
    A.append('## Provenance (from the first shard manifest)\n\n')
    for k in ('git_commit', 'gpu4pyscf', 'pyscf', 'cupy', 'contract_engine',
              'gpu', 'cuda_runtime', 'python', 'numpy', 'hostname'):
        if k in meta:
            A.append(f'- {k}: `{meta[k]}`\n')
    A.append('\n')

    # ---- per-shard summary -------------------------------------------------
    A.append('## Shards\n\n')
    A.append('| shard | systems | AO range | run | recorded | over cap | '
             'est. wall | results file | slurm |\n')
    A.append('|---|---|---|---|---|---|---|---|---|\n')
    for tag, m in shards:
        c = m['counts']
        se = m['selection']
        mm = m['meta']
        job = mm.get('slurm_array_job_id') or mm.get('slurm_job_id') or '-'
        task = mm.get('slurm_array_task_id')
        job = f'{job}_{task}' if task else job
        A.append(f'| {tag} | {se["n_systems"]} | {se["nao_min"]}–'
                 f'{se["nao_max"]} | {c["run"]} | {c["already_recorded"]} | '
                 f'{c["over_cpu_cap"]} | {m["est_wall_h_total"]:.1f} h | '
                 f'`{os.path.basename(m["out"])}` | {job} |\n')
    A.append('\n')
    cm = first['cost_model']
    A.append(f'Estimates use the per-cycle model `{cm["per_cycle"]}` at '
             f'{cm["assumed_cycles"]} cycles ({cm["fitted_on"]}).\n\n')

    # ---- full point list, with outcome if known ---------------------------
    A.append('## Every point, by shard\n\n')
    A.append('Status is what the manifest planned. Where a result exists '
             'in the shard\'s output file, the measured energy, cycles and '
             'wall are shown; `NC` marks a run that hit max_cycle. '
             'A row with a plan but no result has not run yet (or the shard '
             'was killed before reaching it).\n\n')
    for tag, m in shards:
        res = load_results(m['out'])
        A.append(f'### shard {tag}\n\n')
        A.append('| system | metal | nao | ECP | xc | dev | planned | '
                 'E_tot | cyc | wall | note |\n')
        A.append('|---|---|---|---|---|---|---|---|---|---|---|\n')
        okey = opts_key(m['settings']['scf_opts'])
        for p in m['points']:
            r = res.get((p['uid'], p['xc'], p['device'], okey))
            if r is None:
                e = cyc = wall = note = ''
            elif r.get('error'):
                e, cyc, wall = 'FAILED', '', ''
                note = r['error'][:50]
            else:
                e = f'{r["e_tot"]:.8f}'
                cyc = str(r['cycles'])
                wall = hms(r['wall'])
                note = '' if r['converged'] else '**NC**'
            A.append(f'| {p["uid"]} | {p["metal"]} | {p["nao"]} | '
                     f'{"y" if p["has_ecp"] else "-"} | {p["xc"]} | '
                     f'{p["device"]} | {p["status"]} | {e} | {cyc} | '
                     f'{wall} | {note} |\n')
        A.append('\n')
    return ''.join(A)


# --------------------------------------------------------------------------- #
# partition check

def check_partition(mdir):
    """gpu + cpu + cpubig + cr must cover every owed point exactly once."""
    sys.path.insert(0, HERE)
    import systems_microsoft as sysmod

    # What the benchmark owes: GPU on all 112 systems; CPU on every system
    # <=1000 AO; and above 1000 AO, CPU wherever the GPU plain record
    # CONVERGED -- a speedup pair needs a converged plain run on both sides,
    # and a CPU run of a point the GPU could not converge can never be one.
    # Those points are reported below as deferred, not as missing.
    gpu_conv = {}
    for _, m in load_shards(mdir, 'gpu') + load_shards(mdir, 'cr'):
        if m['settings']['scf_opts']:
            continue
        for (uid, xc, dev, _), r in load_results(m['out']).items():
            if dev == 'gpu' and not r.get('error'):
                gpu_conv[(uid, xc)] = bool(r.get('converged'))

    owed = set()
    deferred = []
    for e in sysmod.SYSTEMS:
        nao = sysmod.build_mol(e, 'def2-tzvp').nao
        for xc in FUNCS:
            owed.add((e['uid'], xc, 'gpu'))
            if nao <= 1000:
                owed.add((e['uid'], xc, 'cpu'))
            elif gpu_conv.get((e['uid'], xc)):
                owed.add((e['uid'], xc, 'cpu'))
            else:
                deferred.append((e['uid'], xc, gpu_conv.get((e['uid'], xc))))

    # Coverage is about the PLAIN record for each owed point. A manifest
    # with non-empty scf_opts (the cr group's Newton / damped passes) is a
    # stabilised rerun of a point some plain manifest must also own; it is
    # listed for transparency but does not count toward, or against, the
    # partition.
    claimed = collections.Counter()
    where = collections.defaultdict(list)
    stabilised = collections.defaultdict(list)
    for group in ('gpu', 'cpu', 'cpubig', 'cr'):
        for tag, m in load_shards(mdir, group):
            plain = not m['settings']['scf_opts']
            for p in m['points']:
                if p['status'] not in ('run', 'already_recorded'):
                    continue
                k = (p['uid'], p['xc'], p['device'])
                if plain:
                    claimed[k] += 1
                    where[k].append(f'{group}:{tag}')
                else:
                    stabilised[k].append(f'{group}:{tag}')

    dup = {k: v for k, v in where.items() if len(v) > 1}
    missing = owed - set(claimed)
    extra = set(claimed) - owed
    orphan = set(stabilised) - set(claimed)

    print(f'owed {len(owed)} points; {len(claimed)} distinct plain claims; '
          f'{len(stabilised)} points also have stabilised reruns planned')
    if deferred:
        n_nc = sum(1 for _, _, c in deferred if c is False)
        n_none = len(deferred) - n_nc
        print(f'   {len(deferred)} CPU points above 1000 AO deferred, not '
              f'owed: GPU plain not converged on {n_nc}'
              + (f', no GPU plain record yet on {n_none}' if n_none else ''))
    ok = True
    if orphan:
        ok = False
        print(f'!! {len(orphan)} stabilised reruns with NO plain record '
              f'planned anywhere:')
        for k in sorted(orphan)[:10]:
            print(f'     {k} -> {stabilised[k]}')
    if dup:
        ok = False
        print(f'!! {len(dup)} points claimed by more than one shard:')
        for k, v in sorted(dup.items())[:10]:
            print(f'     {k} -> {v}')
    if missing:
        ok = False
        print(f'!! {len(missing)} owed points in NO shard:')
        for k in sorted(missing)[:10]:
            print(f'     {k}')
    if extra:
        # not an error: cr shards legitimately run CPU on >1000 AO, etc.
        print(f'   {len(extra)} claimed points outside the owed set '
              f'(e.g. stabilised reruns) -- informational')
    print('PARTITION OK' if ok else 'PARTITION BROKEN')
    return ok


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.manifest_dir, exist_ok=True)
    groups = [args.group] if args.group else GROUPS
    for g in groups:
        shards = load_shards(args.manifest_dir, g)
        if not shards:
            continue
        md = render_group(g, shards)
        path = os.path.join(args.manifest_dir, f'{g}.md')
        with open(path, 'w') as fh:
            fh.write(md)
        print(f'wrote {path} ({len(shards)} shards)')
    if args.check:
        return 0 if check_partition(args.manifest_dir) else 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
