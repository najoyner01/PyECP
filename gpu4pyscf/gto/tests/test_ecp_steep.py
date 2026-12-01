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

"""ECP integrals with steep (core-like) primitives on the ECP atom.

def2-TZVP keeps s exponents of ~7e4 on the lanthanides even with the 28e core
removed. On the 128-point fixed radial grid those integrated to only ~1e-9
relative accuracy, which the (2a)^2 factors of the second derivatives turned
into 1e-5..1e-4 absolute errors in ECPscalar_ipipnuc / ipnucip (uncontracted:
O(1)); energies and gradients were fine. This test pins the fix (256-point
rule + closed-form one-centre radial integrals) against the CPU reference with
an UNCONTRACTED steep probe basis so the error cannot hide behind contraction
coefficients.
"""

import unittest
import itertools
import numpy as np
from pyscf import gto
from gpu4pyscf.gto.ecp import get_ecp, get_ecp_ip, get_ecp_ipip

STEEP_BASIS = gto.basis.parse('''
X    S
   70672.982   1.0
X    S
    8000.0     1.0
X    S
     900.0     1.0
X    S
      40.0     1.0
X    S
       1.5     1.0
X    P
    5000.0     1.0
X    P
      60.0     1.0
X    P
       0.8     1.0
X    D
     300.0     1.0
X    D
       0.5     1.0
X    F
       1.1     1.0
X    G
       0.9     1.0
''')

# Combined absolute + relative check (error <= atol + rtol*|ref|), not a bare
# absolute tolerance: this basis deliberately spans exponents from 1.5 to
# ~7e4 as separate UNCONTRACTED shells, so ECPscalar_ipipnuc/_ipnucip
# reference magnitudes themselves run up to ~1e7-1e8 (one derivative order
# per factor of ~2*exponent). A fixed 1e-7 absolute tolerance -- fine for the
# O(1)-magnitude integrals of a normal basis -- is meaningless at that scale;
# what must hold is that the GPU kernel's RELATIVE accuracy matches the CPU
# reference's own floating-point precision (~1e-13..1e-14 here, confirmed by
# isolating a single steep primitive and a realistically contracted version
# of the same exponent and checking |err|/|ref| directly).
SCALAR_RTOL, SCALAR_ATOL = 1e-10, 1e-10
IP_RTOL, IP_ATOL = 1e-10, 1e-9
IPIP_RTOL, IPIP_ATOL = 1e-10, 1e-7


def _sfx(cart):
    return '_cart' if cart else '_sph'


def _assert_close(testcase, ref, got, rtol, atol, tag):
    # rtol scales with the array's OWN overall magnitude (max-norm), not each
    # entry's local reference value: near-zero entries here are near-zero
    # because large terms cancel, so their floating-point noise floor is set
    # by the largest entry in the array (~1e-13 relative to it), not by their
    # own tiny value. An elementwise ref-scaled tolerance flags that noise as
    # an error even though both GPU and CPU are each accurate to machine
    # precision relative to the array's actual scale.
    err = abs(ref - got)
    tol = atol + rtol * abs(ref).max()
    testcase.assertLess(err.max(), tol,
                        f'{tag}: max|err|={err.max():.3e} >= tol={tol:.3e} '
                        f'(atol={atol:.1e}, rtol={rtol:.1e}, |ref|.max()={abs(ref).max():.3e})')


def _compare(testcase, mol, tag):
    import cupy as cp
    sfx = _sfx(mol.cart)
    ref = mol.intor('ECPscalar' + sfx)
    got = cp.asnumpy(get_ecp(mol))
    _assert_close(testcase, ref, got, SCALAR_RTOL, SCALAR_ATOL, f'{tag} scalar')

    ref = mol.intor('ECPscalar_ipnuc' + sfx)
    got = cp.asnumpy(get_ecp_ip(mol).sum(axis=0))
    _assert_close(testcase, ref, got, IP_RTOL, IP_ATOL, f'{tag} ipnuc')

    ref = mol.intor('ECPscalar_ipipnuc' + sfx, comp=9)
    got = cp.asnumpy(get_ecp_ipip(mol, 'ipipv').sum(axis=0))
    _assert_close(testcase, ref, got, IPIP_RTOL, IPIP_ATOL, f'{tag} ipipnuc')

    ref = mol.intor('ECPscalar_ipnucip' + sfx, comp=9)
    got = cp.asnumpy(get_ecp_ipip(mol, 'ipvip').sum(axis=0))
    _assert_close(testcase, ref, got, IPIP_RTOL, IPIP_ATOL, f'{tag} ipnucip')

    h_gpu = get_ecp_ip(mol)
    atoms = sorted(set(mol._ecpbas[:, gto.ATOM_OF]))
    for k, atm_id in enumerate(atoms):
        with mol.with_rinv_at_nucleus(atm_id):
            ref = mol.intor('ECPscalar_iprinv' + sfx)
        _assert_close(testcase, ref, cp.asnumpy(h_gpu[k]), IP_RTOL, IP_ATOL,
                      f'{tag} iprinv atom {atm_id}')


class SteepPrimitives(unittest.TestCase):
    def test_single_atom(self):
        # Pure one-centre case: bra, ket and ECP all on the same nucleus.
        for elem, cart in itertools.product(('Gd', 'U'), (False, True)):
            mol = gto.M(atom=f'{elem} 0 0 0', basis={elem: STEEP_BASIS},
                        ecp={elem: 'stuttgart_rsc'}, cart=cart, spin=None,
                        verbose=0)
            with self.subTest(elem=elem, cart=cart):
                _compare(self, mol, f'{elem}/atom/{_sfx(cart)}')

    def test_homonuclear_dimer(self):
        # One-centre + two-centre terms, same steep basis on both ECP atoms.
        for elem, cart, dist in itertools.product(('Gd', 'U'), (False, True),
                                                  (1.8, 2.4)):
            mol = gto.M(atom=f'{elem} 0 0 0; {elem} 0 0 {dist}',
                        basis={elem: STEEP_BASIS}, ecp={elem: 'stuttgart_rsc'},
                        cart=cart, spin=None, verbose=0)
            with self.subTest(elem=elem, cart=cart, dist=dist):
                _compare(self, mol, f'{elem}2/{dist}/{_sfx(cart)}')

    def test_mixed_centre(self):
        # Steep shells on the ECP atom paired with a normal ligand basis on a
        # neighbour: exercises the one-sided steep terms the 256-point rule
        # (not the closed form) is responsible for.
        for cart in (False, True):
            mol = gto.M(atom='Gd 0 0 0; Cl 0 0 2.4; O 1.9 0.4 -0.9',
                        basis={'Gd': STEEP_BASIS, 'Cl': 'def2-tzvp', 'O': 'def2-svp'},
                        ecp={'Gd': 'stuttgart_rsc'}, cart=cart, spin=None,
                        verbose=0)
            with self.subTest(cart=cart):
                _compare(self, mol, f'GdClO/{_sfx(cart)}')

    def test_contracted_steep_shell(self):
        # A 5-primitive contraction mimicking def2-TZVP's Gd s shell.
        basis = gto.basis.parse('''
X    S
   70672.982   0.0002
    8000.0     0.0021
     900.0     0.0135
      40.0     0.1200
       1.5     0.9000
X    P
      60.0     0.1
       0.8     0.9
X    D
       0.5     1.0
X    F
       1.1     1.0
''')
        mol = gto.M(atom='Gd 0 0 0; Gd 0 0 2.4', basis={'Gd': basis},
                    ecp={'Gd': 'stuttgart_rsc'}, spin=None, verbose=0)
        _compare(self, mol, 'Gd2/contracted')


if __name__ == '__main__':
    print('Full tests for steep-primitive ECP integrals')
    unittest.main()
