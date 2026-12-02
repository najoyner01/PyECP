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

'''1-component Scalar ZORA (sf-ZORA): RHF/UHF/ROHF/RKS/UKS/ROKS.

    h^sf-ZORA = T^NR + V^nuc + Delta-T^sf-ZORA
    Delta-T^sf-ZORA_uv = int Delta-kappa(r) grad(chi_u).grad(chi_v) dr

evaluated on a Becke grid, added once (cached by geometry) on top of the
ordinary analytic T^NR + V^nuc (+ ECP, though ZORA and ECP relativity are
mutually exclusive and this module asserts against combining them).

Mirrors gpu4pyscf/x2c/sfx2c1e.py's SFX2C1E_SCF mixin pattern exactly.
'''

import cupy as cp
from pyscf import lib as pyscf_lib
from gpu4pyscf.lib import logger
from gpu4pyscf.lib import utils
from gpu4pyscf.lib.cupy_helper import add_sparse
from gpu4pyscf.dft import numint
from gpu4pyscf.dft.numint2c import _tau_dot
from gpu4pyscf.scf import hf
from . import mapa


class SFZORAHelper(mapa.ZORAHelperBase):
    '''1-component scalar-ZORA correction matrices, built once per geometry.'''

    def get_zora_corr(self, mf=None):
        '''Returns (dt_sf, s_sf): both cp.ndarray [nao, nao], real symmetric.
        s_sf is the scaled-ZORA metric correction (cheap, same grid pass);
        see SFZORA_SCF.get_scaled_mo_energy() for how it is used.
        '''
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
        for ao, idx, weight, coords in ni.block_loop(_sorted_mol, grids, nao, deriv=1):
            dkappa = mapa.eval_dkappa(coords, atom_params, c, mp)
            wv = weight * dkappa
            vtmp = _tau_dot(_sorted_mol, ao, ao, wv, None, None, None)
            add_sparse(dt_sorted, vtmp, idx)

            wv_s = weight * mapa.eval_kappa_scaled_weight(
                coords, atom_params, c, mp, dkappa=dkappa)
            stmp = _tau_dot(_sorted_mol, ao, ao, wv_s, None, None, None)
            add_sparse(s_sorted, stmp, idx)

        dt_sf = opt.unsort_orbitals(dt_sorted, axis=[0, 1])
        s_sf = opt.unsort_orbitals(s_sorted, axis=[0, 1])
        # _tau_dot sums <d_x bra|w|d_x ket> without symmetrizing over bra/ket
        # order; it is exactly symmetric already since bra==ket==ao here, but
        # round symmetrize defensively against any upstream asymmetry.
        dt_sf = (dt_sf + dt_sf.T) * 0.5
        s_sf = (s_sf + s_sf.T) * 0.5
        return dt_sf, s_sf

    def get_hcore(self, mol=None, mf=None):
        if mol is None:
            mol = self.mol
        assert not mol.has_ecp(), (
            'ZORA and ECP relativistic treatments are mutually exclusive; '
            'use an all-electron basis with .sfzora()/.zora(), not an ECP.')

        key, cached = self._check_geometry()
        if cached is not None:
            return cached

        dt_sf, s_sf = self.get_zora_corr(mf)
        hcore = hf.get_hcore(mol) + dt_sf
        self._s_zora = s_sf
        self._cache_key = key
        self._hcore_cache = hcore
        return hcore


class SFZORA_SCF(hf.SCF):
    '''Mixin: scalar-ZORA 1-component SCF. Mirrors SFX2C1E_SCF.'''

    __name_mixin__ = 'sfZORA'
    _keys = {'with_zora'}

    to_gpu = utils.to_gpu
    device = utils.device

    def __init__(self, mf, model_potential='mapa'):
        self.__dict__.update(mf.__dict__)
        self.with_zora = SFZORAHelper(mf.mol, model_potential=model_potential)

    def to_cpu(self):
        # PySCF has no ZORA; utils.to_cpu would hand back a plain RKS/UKS/...
        # that silently drops the relativistic Hamiltonian.
        raise NotImplementedError(
            'ZORA has no CPU (PySCF) counterpart; call .undo_zora().to_cpu() '
            'if a non-relativistic CPU object is really what you want.')

    def undo_zora(self):
        '''Remove the ZORA mixin.'''
        obj = pyscf_lib.view(self, pyscf_lib.drop_class(self.__class__, SFZORA_SCF))
        del obj.with_zora
        return obj

    def get_hcore(self, mol=None):
        if mol is None:
            mol = self.mol
        return self.with_zora.get_hcore(mol, mf=self)

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        self.with_zora.dump_flags(verbose)
        return self

    def reset(self, mol=None):
        self.with_zora.reset(mol)
        return super().reset(mol)

    def Gradients(self):
        raise NotImplementedError(
            'Analytical nuclear gradients for ZORA are not yet implemented.')

    nuc_grad_method = Gradients

    def Hessian(self):
        raise NotImplementedError(
            'Analytical nuclear Hessians for ZORA are not yet implemented.')

    def get_scaled_mo_energy(self, mo_energy=None, mo_coeff=None):
        '''van Lenthe scaled-ZORA orbital energies & total-energy correction.
        Must be called after the SCF has converged (uses self.with_zora's
        cached S^ZORA from the last get_hcore() call).
        '''
        if mo_energy is None:
            mo_energy = self.mo_energy
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        s_zora = self.with_zora._s_zora
        mo_energy = cp.asarray(mo_energy)
        mo_coeff = cp.asarray(mo_coeff)
        mo_occ = cp.asarray(self.mo_occ)

        if mo_coeff.ndim == 3:
            # UHF/UKS/... : mo_coeff is [2 (spin), nao, nmo]
            sc = cp.einsum('pq,sqi->spi', s_zora, mo_coeff)
            denom = 1.0 + cp.einsum('spi,spi->si', mo_coeff.conj(), sc).real
        else:
            # RHF/RKS/ROHF/ROKS : mo_coeff is [nao, nmo]
            sc = s_zora.dot(mo_coeff)
            denom = 1.0 + cp.einsum('pi,pi->i', mo_coeff.conj(), sc).real

        scaled = mo_energy / denom
        self.mo_energy_scaled = scaled
        self.e_scaled_zora_corr = float(
            (-mo_occ * mo_energy * (denom - 1.0) / denom).sum().get())
        return scaled


def sfzora(mf, model_potential='mapa'):
    '''Attach scalar ZORA to a 1-component SCF object (RHF/UHF/ROHF/RKS/UKS/ROKS).'''
    if isinstance(mf, SFZORA_SCF):
        if mf.with_zora.model_potential != model_potential:
            mf.with_zora = SFZORAHelper(mf.mol, model_potential=model_potential)
        return mf
    return pyscf_lib.set_class(SFZORA_SCF(mf, model_potential),
                                (SFZORA_SCF, mf.__class__))


def _attach():
    '''Wire .sfzora() and the .zora() alias onto the 1-component SCF/KS
    classes, mirroring how .density_fit()/.sfx2c1e() are attached.'''
    from gpu4pyscf.scf import hf as _hf, uhf as _uhf, rohf as _rohf
    from gpu4pyscf.dft import rks as _rks, uks as _uks, roks as _roks

    for cls in (_hf.RHF, _uhf.UHF, _rohf.ROHF,
                _rks.RKS, _uks.UKS, _roks.ROKS):
        cls.sfzora = sfzora
        cls.zora = sfzora


_attach()
