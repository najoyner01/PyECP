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

"""The transition-metal subset of Microsoft's Accelerated-DFT test set.

112 transition-metal complexes at REALISTIC geometries, taken from the
329-molecule benchmark set that ships with microsoft/accelerated-dft
(arXiv:2406.11185). The other 217 members of that set are organics and are
not part of this benchmark. Geometries are in `geometries/<id>.xyz`, verbatim
from the upstream `geometries.tar.gz`; the table is `microsoft_tm.json`.

WHAT IS IN IT. 18-143 atoms, 367-2767 AO at def2-TZVP, all neutral and all
closed shell (Microsoft ran every structure as RKS at charge 0, multiplicity
1, and this benchmark keeps those settings so the energies are comparable).
One metal atom per structure except Sc2S@C76, two Pt2 dimers and one Mn2
cluster. Low-valent organometallic chemistry dominates: 58 of the 112 carry
at least one CO ligand, and (arene)Cr(CO)3 / Mo(CO)n / W(CO)n derivatives make
up most of the `rev_xx111nn` series.

    metal   n    block   def2-TZVP treatment
    Sc      2    3d      all-electron
    Cr     23    3d      all-electron
    Mn      1    3d      all-electron
    Fe      2    3d      all-electron
    Y       7    4d      def2-ECP (28 e- core)
    Mo     43    4d      def2-ECP (28)
    Ru      1    4d      def2-ECP (28)
    Rh      1    4d      def2-ECP (28)
    Pd      2    4d      def2-ECP (28)
    La      2    5d      def2-ECP (46)
    W      26    5d      def2-ECP (60)
    Pt      2    5d      def2-ECP (60)

Iodine (2 structures) also carries its def2-ECP. Everything else is
all-electron def2-TZVP, so unlike the LANL f-block set there is NO basis
substitution anywhere: `--basis` is applied to every atom, ECP included
where the set defines one.

HOW IT DIFFERS FROM `inorganic_benchmark/systems_tm.py`. That ladder is 19
idealized MX_n molecules of 2-7 atoms, one per 4d/5d element, run at 46-492 AO
to exercise every def2-ECP. This set is the opposite trade: realistic
coordination spheres (C, N, O, P, S, halide donors, pi-bound rings) at
5-10x the AO count, but only 12 metal elements and only three of them (Mo, W,
Cr) sampled densely enough for per-element statistics. It is a throughput
benchmark at 400-2800 AO, not a per-ECP correctness fixture.

ENTRIES ARE DICTS, like the LANL set: each carries the metal, d block,
coordination number, first-shell composition and Microsoft's own def2-TZVPP
wB97X / M06-2X energy, iteration count and wall time, so the report can put
the gpu4pyscf timing next to the upstream number. The `id` (upstream file
stem) is what the driver records as `formula`, since the chemical formula is
not unique in the set.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'microsoft_tm.json')
GEOM_DIR = os.path.join(HERE, 'geometries')

BLOCK_ORDER = ('3d', '4d', '5d')


def read_xyz(path):
    """Atoms of one XYZ file as [(symbol, (x, y, z)), ...] in Angstrom."""
    with open(path) as fh:
        lines = fh.read().strip().splitlines()
    n = int(lines[0].split()[0])
    atoms = []
    for line in lines[2:2 + n]:
        sym, x, y, z = line.split()[:4]
        atoms.append((sym, (float(x), float(y), float(z))))
    if len(atoms) != n:
        raise ValueError(f'{path}: header says {n} atoms, read {len(atoms)}')
    return atoms


def load_entries(path=DATA):
    with open(path) as fh:
        doc = json.load(fh)
    entries = []
    for row in doc['systems']:
        entry = dict(row)
        entry['uid'] = row['id']
        entry['atoms'] = read_xyz(os.path.join(GEOM_DIR, f'{row["id"]}.xyz'))
        if len(entry['atoms']) != row['natm']:
            raise ValueError(f'{row["id"]}: {len(entry["atoms"])} atoms in xyz, '
                             f'table says {row["natm"]}')
        entries.append(entry)
    return entries


SYSTEMS = load_entries()
METALS = tuple(dict.fromkeys(e['metal'] for e in SYSTEMS))


# --------------------------------------------------------------------------- #
# basis / ECP assignment

def elements(entry):
    return sorted({sym for sym, _ in entry['atoms']})


def ecp_for(entry, basis):
    """Per-element ECP: the def2 one wherever the requested set defines it
    (here Y, Mo, Ru, Rh, Pd, La, W, Pt and I), nothing on the 3d metals or the
    light ligands. Probed rather than hard-coded so a different --basis stays
    correct."""
    from pyscf import gto
    ecp = {}
    for el in elements(entry):
        try:
            if gto.basis.load_ecp(basis, el):
                ecp[el] = basis
        except Exception:
            pass
    return ecp


def build_mol(entry, basis, verbose=0):
    """pyscf Mole for one entry at its upstream geometry."""
    from pyscf import gto
    return gto.M(
        atom=entry['atoms'],
        basis=basis,
        ecp=ecp_for(entry, basis),
        charge=entry['charge'],
        spin=entry['spin'],
        unit='Angstrom',
        verbose=verbose,
    )


def scf_aids(entry):
    """No per-row convergence aids: Microsoft converged every one of these
    from an atomic guess in 6-80 cycles, and the set is closed shell
    throughout. Kept for interface parity with the LANL set."""
    return {}


def iter_systems(only=None):
    """Yield entries, optionally filtered by id, formula, metal or d block.

    `--only Mo` takes all 43 molybdenum rows, `--only 3d` the 28 first-row
    complexes, `--only rev_xx11161` exactly one."""
    if not only:
        yield from SYSTEMS
        return
    wanted = {str(s).lower() for s in only}
    for entry in SYSTEMS:
        if (entry['uid'].lower() in wanted
                or entry['formula'].lower() in wanted
                or entry['metal'].lower() in wanted
                or entry['block'].lower() in wanted):
            yield entry


if __name__ == '__main__':
    # Sanity dump: composition and size of every system, no SCF. CPU only.
    import sys
    from collections import Counter

    basis = sys.argv[1] if len(sys.argv) > 1 else 'def2-tzvp'
    print(f'basis: {basis} on every atom, def2-ECP where the set defines one\n')
    print(f'{"id":14s} {"formula":22s} {"M":3s} {"blk":3s} {"natm":>5s} '
          f'{"nao":>5s} {"nelec":>6s} {"core":>5s} {"lmax":>4s} '
          f'{"MS nbf":>7s} {"MS t(wB97X)":>12s}')
    total_nao = 0
    per_metal = Counter()
    for entry in SYSTEMS:
        mol = build_mol(entry, basis)
        assert (mol.nelectron - entry['spin']) % 2 == 0, entry['uid']
        core = sum(mol.atom_nelec_core(i) for i in range(mol.natm))
        lmax = max(mol.bas_angular(i) for i in range(mol.nbas))
        total_nao += mol.nao
        per_metal[entry['metal']] += 1
        print(f'{entry["uid"]:14s} {entry["formula"]:22s} {entry["metal"]:3s} '
              f'{entry["block"]:3s} {mol.natm:5d} {mol.nao:5d} '
              f'{mol.nelectron:6d} {core:5d} {lmax:4d} '
              f'{entry["ms_nbasis_tzvpp"]:7d} '
              f'{entry["ms_wb97x"]["time_s"]:12.1f}')
    print(f'\n{len(SYSTEMS)} systems, {total_nao} AO total at {basis}')
    print('per metal:', ', '.join(f'{m} {n}' for m, n in per_metal.items()))
