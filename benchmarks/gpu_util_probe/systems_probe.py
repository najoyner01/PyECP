"""Three transition-metal complexes spanning ~200 / ~500 / ~700 AO at def2-TZVP.

Same level of theory as benchmarks/microsoft_benchmark: RKS, def2-TZVP on
every atom, def2-ECP where the set defines one, closed shell, neutral.

The Microsoft set bottoms out at 367 AO, so the small point is TiCl4
(193 AO, d0, all-electron), an experimental Td geometry (Ti-Cl 2.170 A).
The medium and large points are taken verbatim from the Microsoft set so
their timings line up with results_microsoft*.jsonl.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MS = os.path.join(HERE, '..', 'microsoft_benchmark')
sys.path.insert(0, MS)
import systems_microsoft as ms  # noqa: E402

_R = 2.170 / 3 ** 0.5
TICL4 = {
    'uid': 'TiCl4', 'formula': 'TiCl4', 'metal': 'Ti', 'block': '3d',
    'charge': 0, 'spin': 0, 'source': 'exp. Td, Ti-Cl 2.170 A',
    'atoms': [('Ti', (0.0, 0.0, 0.0)),
              ('Cl', (_R, _R, _R)), ('Cl', (-_R, -_R, _R)),
              ('Cl', (-_R, _R, -_R)), ('Cl', (_R, -_R, -_R))],
}

_MS = {e['uid']: e for e in ms.SYSTEMS}
SYSTEMS = [
    dict(TICL4, size='small'),
    dict(_MS['rev_xx11158'], size='medium'),   # C6H14Cl2O5W, 539 AO
    dict(_MS['rev_xx11175'], size='large'),    # C13H11NO5SW, 732 AO
]

build_mol = ms.build_mol


if __name__ == '__main__':
    for e in SYSTEMS:
        mol = build_mol(e, 'def2-tzvp')
        print(f"{e['size']:6s} {e['uid']:12s} {e['formula']:14s} "
              f"natm={mol.natm:3d} nao={mol.nao:4d} nelec={mol.nelectron}")
