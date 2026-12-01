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

'''Model Atomic Potential Approximation (MAPA) for ZORA, on GPU.

MAPA replaces the molecular potential in ZORA's small-component denominator
with a sum of fixed, pre-tabulated spherical neutral-atom potentials:

    V_MAPA(r) = sum_A V_A(|r - R_A|)
    V_A(r)    = -Z_A/r + sum_k q_{A,k} * erf(sqrt(alpha_{A,k}) * r) / r,
                sum_k q_{A,k} = Z_A

so that as r -> infinity, V_A(r) -> 0 exponentially (erfc screening), and as
r -> 0, V_A(r) is finite and smooth (erf(x)/x -> 2*sqrt(alpha/pi) is the
short-range limit, handled explicitly below to avoid 0/0).

The numeric table (Z = 1-104) comes from van Wullen's model-potential ZORA
method (J. Chem. Phys. 109, 392 (1998), doi:10.1063/1.476576), which NWChem
implements directly; see data/model_potential_vanwullen.dat for exact
provenance. Only that numeric table was sourced externally -- every line of
code in this module is original.
'''

import functools
import numpy as np
import cupy as cp
from cupyx.scipy.special import erf
from pyscf import lib

LIGHT_SPEED = lib.param.LIGHT_SPEED

_DATA_FILE = __file__.rsplit('/', 1)[0] + '/data/model_potential_vanwullen.dat'


@functools.lru_cache(maxsize=1)
def load_model_potential_table():
    '''Parse data/model_potential_vanwullen.dat once per process.

    Returns:
        dict mapping Z (int, 1..104) -> (alphas, coeffs), each a 1-D
        np.ndarray of the element's Gaussian-expansion shells.
    '''
    table = {}
    with open(_DATA_FILE) as f:
        lines = [ln for ln in f if not ln.startswith('#') and ln.strip()]
    i = 0
    while i < len(lines):
        z, n = (int(x) for x in lines[i].split())
        i += 1
        alphas = np.empty(n)
        coeffs = np.empty(n)
        for k in range(n):
            a, c = (float(x) for x in lines[i].split())
            alphas[k] = a
            coeffs[k] = c
            i += 1
        table[z] = (alphas, coeffs)
    return table


class ZORAHelperBase:
    '''Shared geometry/model-potential bookkeeping for SFZORAHelper and
    SpinOrbitalZORAHelper: builds the per-atom padded (alpha, coeff) GPU
    arrays once per mol, picks/caches a grid, and caches the final
    get_hcore() result keyed by geometry.

    Attributes:
        mol : pyscf Mole
        model_potential : 'mapa' (default) or 'point_nuc' (bare -Z/r, no
            screening -- intended for 1-electron analytic-ZORA validation,
            not production use).
        light_speed : float, pyscf.lib.param.LIGHT_SPEED by default; may be
            overridden (e.g. to a very large value) to probe the
            non-relativistic limit in tests.
    '''

    def __init__(self, mol, model_potential='mapa', light_speed=LIGHT_SPEED):
        assert model_potential in ('mapa', 'point_nuc')
        self.mol = mol
        self.model_potential = model_potential
        self.light_speed = light_speed
        self.grids = None
        self._atom_params = None   # (atom_coords, atom_charges, atom_alphas, atom_coeffs) GPU arrays, built lazily
        self._cache_key = None
        self._hcore_cache = None

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._atom_params = None
        self._cache_key = None
        self._hcore_cache = None
        self.grids = None
        return self

    def dump_flags(self, verbose=None):
        from gpu4pyscf.lib import logger
        logger.info(self.mol, 'ZORA model_potential = %s, light_speed = %s',
                    self.model_potential, self.light_speed)
        return self

    def _geometry_cache_key(self):
        return self.mol.atom_coords().tobytes()

    def _build_atom_params(self):
        mol = self.mol
        coords = np.asarray(mol.atom_coords())        # [natm, 3], bohr
        charges = np.asarray(mol.atom_charges(), dtype=np.float64)
        natm = mol.natm

        if self.model_potential == 'point_nuc':
            atom_alphas = np.zeros((natm, 0))
            atom_coeffs = np.zeros((natm, 0))
        else:
            table = load_model_potential_table()
            per_atom = []
            max_k = 0
            for ia in range(natm):
                z = mol.atom_charge(ia)
                z_int = int(round(z))
                if z_int < 1 or z_int > 104:
                    raise NotImplementedError(
                        f'No MAPA model potential tabulated for Z={z_int} '
                        f'(atom {ia}); supported range is Z=1-104. Use '
                        f"model_potential='point_nuc' to bypass.")
                alphas, coeffs = table[z_int]
                # The table's charges sum to the INTEGER atomic number; if the
                # mol carries a fractional/ECP-adjusted nuclear charge this
                # would need rescaling, but ZORA and ECP are mutually
                # exclusive (enforced by the caller), so z == z_int always
                # holds whenever this code path is reachable.
                per_atom.append((alphas, coeffs))
                max_k = max(max_k, len(alphas))
            atom_alphas = np.zeros((natm, max_k))
            atom_coeffs = np.zeros((natm, max_k))
            for ia, (alphas, coeffs) in enumerate(per_atom):
                atom_alphas[ia, :len(alphas)] = alphas
                atom_coeffs[ia, :len(coeffs)] = coeffs

        self._atom_params = (
            cp.asarray(coords), cp.asarray(charges),
            cp.asarray(atom_alphas), cp.asarray(atom_coeffs))
        return self._atom_params

    def get_atom_params(self):
        if self._atom_params is None:
            self._build_atom_params()
        return self._atom_params

    def get_grids(self, mf=None):
        '''Reuse mf.grids if mf is a KohnShamDFT instance (RKS/UKS/GKS/...);
        otherwise build a standalone, denser-than-default grid, since the
        ZORA correction is only ever built once per geometry regardless.'''
        if self.grids is not None:
            return self.grids
        from gpu4pyscf.dft import gen_grid
        if mf is not None and getattr(mf, 'grids', None) is not None:
            grids = mf.grids
        else:
            grids = gen_grid.Grids(self.mol)
            grids.atom_grid = (99, 302)
            grids.build()
        self.grids = grids
        return grids


def eval_dkappa(coords, atom_params, light_speed, model_potential):
    '''Evaluate Delta-kappa(r) = V_MAPA(r) / (4c^2 - 2*V_MAPA(r)) on a block
    of grid points.

    Args:
        coords : cp.ndarray [nblk, 3]
        atom_params : (atom_coords [natm,3], atom_charges [natm],
                       atom_alphas [natm,max_k], atom_coeffs [natm,max_k])
        light_speed : float
        model_potential : 'mapa' or 'point_nuc'

    Returns:
        cp.ndarray [nblk], real.
    '''
    atom_coords, atom_charges, atom_alphas, atom_coeffs = atom_params
    diff = coords[None, :, :] - atom_coords[:, None, :]      # [natm, nblk, 3]
    r = cp.linalg.norm(diff, axis=-1)                        # [natm, nblk]
    r_safe = cp.where(r < 1e-12, cp.ones_like(r), r)

    v = -cp.einsum('a,ag->g', atom_charges, 1.0 / r_safe)    # [nblk]

    if model_potential == 'mapa' and atom_alphas.shape[1] > 0:
        alpha = atom_alphas[:, :, None]                       # [natm, max_k, 1]
        rr = r[:, None, :]                                    # [natm, 1, nblk]
        rr_safe = r_safe[:, None, :]
        near0 = rr < 1e-8
        far_term = erf(cp.sqrt(alpha) * rr_safe) / rr_safe
        near_term = 2.0 * cp.sqrt(alpha / cp.pi) * cp.ones_like(rr)
        screened = cp.where(near0, near_term, far_term)       # [natm, max_k, nblk]
        v = v + cp.einsum('ak,akg->g', atom_coeffs, screened)

    c2 = light_speed * light_speed
    return v / (4.0 * c2 - 2.0 * v)


def eval_kappa_scaled_weight(coords, atom_params, light_speed, model_potential):
    '''kappa(r)^2 / c^2, the weight needed for the scaled-ZORA metric matrix
    S^ZORA (van Lenthe scaled orbital energies). kappa = 1/2 + Delta-kappa.'''
    dkappa = eval_dkappa(coords, atom_params, light_speed, model_potential)
    kappa = 0.5 + dkappa
    return kappa * kappa / (light_speed * light_speed)
