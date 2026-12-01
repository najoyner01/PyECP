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

'''2-component Spin-Orbit ZORA: GHF/GKS.

    H^2c-ZORA = block_diag(h^sf-ZORA, h^sf-ZORA) + H^SO-ZORA
    H^SO-ZORA_s,mu;s',nu = sum_a (-i*0.5*sigma^a_ss') W^a_mu,nu
    W^a_mu,nu = int Delta-kappa(r) (grad(chi_mu) x grad(chi_nu))_a dr,  W^a = -(W^a)^T

The -i*0.5*sigma convention is taken verbatim from gpu4pyscf/gto/ecp.py's
get_soc_1e(), which builds the identical 2-component spin-orbit block
(einsum('sxy,spq->xpyq', -1j*0.5*PauliMatrices, W)) from its own real
antisymmetric [3,nao,nao] tensor, and whose docstring confirms this is what
pyscf.scf.ghf.GHF.get_hcore expects. ZORA's W plays the same role here, so
the same assembly is reused rather than re-derived.

Mirrors gpu4pyscf/x2c/x2c.py's X2C1E_GSCF / SpinOrbitalX2CHelper pattern.
'''

import cupy as cp
from cupyx.scipy.linalg import block_diag
from pyscf import lib as pyscf_lib
from gpu4pyscf.lib import utils
from gpu4pyscf.lib.cupy_helper import add_sparse
from gpu4pyscf.dft import numint
from gpu4pyscf.dft.numint import _dot_ao_ao, _scale_ao
from gpu4pyscf.scf import hf, ghf
from . import mapa

_PAULI = cp.asarray(pyscf_lib.PauliMatrices).astype(cp.complex128)  # [3,2,2]


class SpinOrbitalZORAHelper(mapa.ZORAHelperBase):
    '''2-component spin-orbit ZORA correction, built once per geometry.'''

    def get_zora_corr(self, mf=None):
        '''Returns (dt_sf, Wx, Wy, Wz, s_sf): dt_sf/s_sf [nao,nao] real
        symmetric; Wx/Wy/Wz [nao,nao] real antisymmetric.'''
        mol = self.mol
        grids = self.get_grids(mf)
        atom_params = self.get_atom_params()
        c = self.light_speed
        mp = self.model_potential

        ni = numint.NumInt()
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
        _sorted_mol = opt._sorted_mol
        nao = _sorted_mol.nao

        dt_sorted = cp.zeros((nao, nao))
        s_sorted = cp.zeros((nao, nao))
        myz_sorted = cp.zeros((nao, nao))   # <d_y mu| w |d_z nu>
        mzx_sorted = cp.zeros((nao, nao))   # <d_z mu| w |d_x nu>
        mxy_sorted = cp.zeros((nao, nao))   # <d_x mu| w |d_y nu>
        for ao, idx, weight, coords in ni.block_loop(_sorted_mol, grids, nao, deriv=1):
            dkappa = mapa.eval_dkappa(coords, atom_params, c, mp)
            wv = weight * dkappa
            from gpu4pyscf.dft.numint2c import _tau_dot
            vtmp = _tau_dot(_sorted_mol, ao, ao, wv, None, None, None)
            add_sparse(dt_sorted, vtmp, idx)

            wv_s = weight * mapa.eval_kappa_scaled_weight(coords, atom_params, c, mp)
            stmp = _tau_dot(_sorted_mol, ao, ao, wv_s, None, None, None)
            add_sparse(s_sorted, stmp, idx)

            aow_z = _scale_ao(ao[3], wv)
            add_sparse(myz_sorted, _dot_ao_ao(_sorted_mol, ao[2], aow_z, None, None, None), idx)
            aow_x = _scale_ao(ao[1], wv)
            add_sparse(mzx_sorted, _dot_ao_ao(_sorted_mol, ao[3], aow_x, None, None, None), idx)
            aow_y = _scale_ao(ao[2], wv)
            add_sparse(mxy_sorted, _dot_ao_ao(_sorted_mol, ao[1], aow_y, None, None, None), idx)

        dt_sf = opt.unsort_orbitals(dt_sorted, axis=[0, 1])
        s_sf = opt.unsort_orbitals(s_sorted, axis=[0, 1])
        m_yz = opt.unsort_orbitals(myz_sorted, axis=[0, 1])
        m_zx = opt.unsort_orbitals(mzx_sorted, axis=[0, 1])
        m_xy = opt.unsort_orbitals(mxy_sorted, axis=[0, 1])

        dt_sf = (dt_sf + dt_sf.T) * 0.5
        s_sf = (s_sf + s_sf.T) * 0.5
        # W^a_mu,nu = <d_b mu|w|d_c nu> - <d_c mu|w|d_b nu> = M_bc - M_bc.T
        Wx = m_yz - m_yz.T
        Wy = m_zx - m_zx.T
        Wz = m_xy - m_xy.T
        return dt_sf, Wx, Wy, Wz, s_sf

    def get_hcore(self, mol=None, mf=None):
        if mol is None:
            mol = self.mol
        assert not mol.has_ecp(), (
            'ZORA and ECP relativistic treatments are mutually exclusive; '
            'use an all-electron basis with .zora(), not an ECP.')

        key = self._geometry_cache_key()
        if self._hcore_cache is not None and key == self._cache_key:
            return self._hcore_cache

        dt_sf, Wx, Wy, Wz, s_sf = self.get_zora_corr(mf)
        h_sf = hf.get_hcore(mol) + dt_sf
        hcore = block_diag(h_sf, h_sf).astype(cp.complex128)

        W = cp.stack([Wx, Wy, Wz]).astype(cp.complex128)       # [3,nao,nao]
        hso = cp.einsum('sxy,spq->xpyq', -1j * 0.5 * _PAULI, W)
        nao = h_sf.shape[-1]
        hcore = hcore + hso.reshape(2 * nao, 2 * nao)

        self._s_zora = s_sf
        self._W = (Wx, Wy, Wz)
        self._cache_key = key
        self._hcore_cache = hcore
        return hcore


class _ZORA_GSCF_Tag:
    '''Tiny tag mixin: delegate dump_flags/reset to the helper first, mirrors
    x2c.py's _X2C_SCF.'''

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        if self.with_zora:
            self.with_zora.dump_flags(verbose)
        return self

    def reset(self, mol=None):
        self.with_zora.reset(mol)
        return super().reset(mol)


class ZORA_GSCF(_ZORA_GSCF_Tag):
    '''Mixin: spin-orbit ZORA 2-component GHF/GKS. Mirrors X2C1E_GSCF.'''

    __name_mixin__ = 'ZORA'
    _keys = {'with_zora'}

    to_gpu = utils.to_gpu
    device = utils.device

    def __init__(self, mf, model_potential='mapa'):
        self.__dict__.update(mf.__dict__)
        self.with_zora = SpinOrbitalZORAHelper(mf.mol, model_potential=model_potential)

    def undo_zora(self):
        obj = pyscf_lib.view(self, pyscf_lib.drop_class(self.__class__, ZORA_GSCF))
        del obj.with_zora
        return obj

    def get_hcore(self, mol=None):
        if mol is None:
            mol = self.mol
        return self.with_zora.get_hcore(mol, mf=self)


def zora(mf, model_potential='mapa'):
    '''Attach spin-orbit ZORA to a GHF/GKS object.'''
    assert isinstance(mf, ghf.GHF)
    assert not mf.mol.has_ecp(), (
        'ZORA and ECP relativistic treatments are mutually exclusive.')
    if isinstance(mf, ZORA_GSCF):
        if mf.with_zora.model_potential != model_potential:
            mf.with_zora = SpinOrbitalZORAHelper(mf.mol, model_potential=model_potential)
        return mf
    return pyscf_lib.set_class(ZORA_GSCF(mf, model_potential),
                                (ZORA_GSCF, mf.__class__))


def _attach():
    from gpu4pyscf.scf.ghf import GHF
    GHF.zora = zora


_attach()
