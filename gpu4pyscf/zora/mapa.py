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
    V_A(r)    = -Z_A/r + sum_k q_{A,k} * erf(alpha_{A,k} * r) / r,
                sum_k q_{A,k} = Z_A

where alpha_{A,k} = sqrt(zeta_{A,k}) (in Bohr^-1) is the square-root Gaussian
exponent stored directly in data/model_potential_vanwullen.dat. As r -> infinity,
V_A(r) -> 0 exponentially (erfc screening), and as r -> 0, erf(alpha*r)/r ->
(2/sqrt(pi)) * alpha is the finite short-range limit (handled explicitly below
to avoid 0/0).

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

    def _check_geometry(self):
        '''Returns (key, cached_hcore_or_None). If the geometry moved since the
        last build, drop every geometry-dependent cache (atom params and the
        helper-owned grid) so a stale coordinate set can never be reused.'''
        key = self._geometry_cache_key()
        if self._hcore_cache is not None and key == self._cache_key:
            return key, self._hcore_cache
        if self._cache_key is not None and key != self._cache_key:
            self._atom_params = None
            self.grids = None
        return key, None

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
                if z_int == 0:
                    # Ghost / counterpoise atom: zero nuclear charge and zero screening
                    per_atom.append((np.zeros(0), np.zeros(0)))
                    continue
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
        '''Build a dedicated ZORA quadrature grid (never reuse mf.grids).

        The integrand Delta-kappa(r) grad(chi_u).grad(chi_v) is dominated by
        the tightest core functions and by the region r < Z/(2c^2) where
        Delta-kappa saturates at -1/2.  A default level-3 DFT grid gives heavy
        atoms only ~75-100 Treutler radial points, which leaves the correction
        unconverged by ~2 Ha (Hg), ~300 Ha (Pb) and ~1300 Ha (U) in tr(D dT).
        The radial count is therefore chosen per element from the tightest
        primitive exponent on that atom (converged to ~1e-6 Ha against a
        (4000, 302) reference for sarc-dkh2 Hg/U); the angular grid matters
        little because the near-nuclear integrand is nearly spherical.  The
        build is a one-time cost per geometry.  `mf` is accepted for API
        compatibility and ignored.
        '''
        if self.grids is not None:
            return self.grids
        from gpu4pyscf.dft import gen_grid
        mol = self.mol
        grids = gen_grid.Grids(mol)
        grids.atom_grid = zora_atom_grid(mol)
        grids.build()
        self.grids = grids
        return grids


def zora_radial_points(max_exponent):
    '''Treutler radial points needed to converge the ZORA integrals for an
    atom whose tightest primitive exponent is `max_exponent` (Bohr^-2).'''
    if max_exponent < 1e3:
        return 100
    if max_exponent < 1e5:
        return 200
    if max_exponent < 1e7:
        return 350
    return 500


def zora_atom_grid(mol, n_ang=302):
    '''Per-element (n_rad, n_ang) dict for gen_grid.Grids.atom_grid, with
    n_rad from zora_radial_points() of the tightest exponent on each element
    (max over all atoms of that symbol, so a dict keyed by symbol is safe).'''
    max_exp = {}
    for ia in range(mol.natm):
        symb = mol.atom_symbol(ia)
        shells = mol.atom_shell_ids(ia)
        if len(shells) == 0:
            continue
        e = max(float(mol.bas_exp(b).max()) for b in shells)
        max_exp[symb] = max(e, max_exp.get(symb, 0.0))
    return {symb: (zora_radial_points(e), n_ang) for symb, e in max_exp.items()}


_ATOM_BATCH = 16
_TWO_OVER_SQRT_PI = 2.0 / np.sqrt(np.pi)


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
    natm = atom_coords.shape[0]
    nblk = coords.shape[0]
    v = cp.zeros(nblk, dtype=cp.float64)
    has_mapa = (model_potential == 'mapa' and atom_alphas.shape[1] > 0)

    # Accumulate in atom batches so peak [batch, max_k, nblk] stays < 40 MB
    # even on 200+ atom actinide complexes.
    for a0 in range(0, natm, _ATOM_BATCH):
        a1 = min(a0 + _ATOM_BATCH, natm)
        ac = atom_coords[a0:a1]                              # [b, 3]
        az = atom_charges[a0:a1]                             # [b]
        diff = coords[None, :, :] - ac[:, None, :]           # [b, nblk, 3]
        r = cp.linalg.norm(diff, axis=-1)                    # [b, nblk]
        r_safe = cp.where(r < 1e-12, 1e-12, r)
        v -= cp.einsum('a,ag->g', az, 1.0 / r_safe)

        if has_mapa:
            # atom_alphas stores alpha_k = sqrt(zeta_k) in Bohr^-1 directly
            alpha = atom_alphas[a0:a1, :, None]              # [b, max_k, 1]
            coeffs = atom_coeffs[a0:a1]                      # [b, max_k]
            rr = r[:, None, :]                               # [b, 1, nblk]
            rr_safe = r_safe[:, None, :]
            near0 = rr < 1e-8
            far_term = erf(alpha * rr_safe) / rr_safe
            near_term = _TWO_OVER_SQRT_PI * alpha
            screened = cp.where(near0, near_term, far_term)  # [b, max_k, nblk]
            v += cp.einsum('ak,akg->g', coeffs, screened)

    c2 = light_speed * light_speed
    return v / (4.0 * c2 - 2.0 * v)


def eval_kappa_scaled_weight(coords, atom_params, light_speed, model_potential,
                             dkappa=None):
    '''kappa(r)^2 / c^2, the weight needed for the scaled-ZORA metric matrix
    S^ZORA (van Lenthe scaled orbital energies). kappa = 1/2 + Delta-kappa.'''
    if dkappa is None:
        dkappa = eval_dkappa(coords, atom_params, light_speed, model_potential)
    kappa = 0.5 + dkappa
    return kappa * kappa / (light_speed * light_speed)
