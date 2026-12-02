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
    H^SO-ZORA_s,mu;s',nu = sum_a (+i * sigma^a_ss') W^a_mu,nu
    W^a_mu,nu = int Delta-kappa(r) (grad(chi_mu) x grad(chi_nu))_a dr,  W^a = -(W^a)^T

Derivation of the +i*sigma prefactor (contrast with SO-ECP's -i*0.5*sigma):
    <chi_mu| (sigma . p) Delta-kappa (sigma . p) |chi_nu>
      = <grad chi_mu| Delta-kappa |grad chi_nu> I_2
        + i sigma . <grad chi_mu| Delta-kappa x |grad chi_nu>.
Because p = -i grad gives (-i)(+i) = +1 on the Hermitian bra/ket derivative and
sigma_b sigma_c = delta_bc I_2 + i eps_abc sigma_a, the spin-orbit block is
+i * sigma . W directly (the factor of 1/2 is already inside Delta-kappa =
V / (4c^2 - 2V) ~ -Z/(4c^2 r) < 0, which makes W^z_{p_x, p_y} < 0 and places
j = l - 1/2 below j = l + 1/2).

Mirrors gpu4pyscf/x2c/x2c.py's X2C1E_GSCF / SpinOrbitalX2CHelper pattern.
'''

import numpy as np
import cupy as cp
from cupyx.scipy.linalg import block_diag
from pyscf import lib as pyscf_lib
from gpu4pyscf.lib import utils
from gpu4pyscf.lib.cupy_helper import add_sparse
from gpu4pyscf.dft import numint
from gpu4pyscf.dft.numint import _dot_ao_ao, _scale_ao
from gpu4pyscf.dft.numint2c import _tau_dot
from gpu4pyscf.scf import hf, ghf
from . import mapa

_PAULI_NP = np.asarray(pyscf_lib.PauliMatrices, dtype=np.complex128)  # [3,2,2]


def _pauli():
    '''Pauli matrices on the *current* device (allocated lazily rather than on
    device 0 at import time, so multi-GPU contexts never cross devices).'''
    return cp.asarray(_PAULI_NP)


class SpinOrbitalZORAHelper(mapa.ZORAHelperBase):
    '''2-component spin-orbit ZORA correction, built once per geometry.'''

    def get_zora_corr(self, mf=None):
        '''Returns (dt_sf, Wx, Wy, Wz, s_sf, Ws): dt_sf/s_sf [nao,nao] real
        symmetric; Wx/Wy/Wz [nao,nao] real antisymmetric; Ws is the
        [3,nao,nao] antisymmetric spin-orbit part of the scaled-ZORA metric
        (same cross integrals, weighted by kappa^2/c^2 instead of Delta-kappa),
        so that S^ZORA_2c = block_diag(s_sf, s_sf) + i sigma . Ws.'''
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
        # cross[0] weighted by Delta-kappa (spin-orbit H), cross[1] by kappa^2/c^2
        # (spin-orbit part of the scaled-ZORA metric); each holds
        # (<d_y mu|w|d_z nu>, <d_z mu|w|d_x nu>, <d_x mu|w|d_y nu>).
        cross = [[cp.zeros((nao, nao)) for _ in range(3)] for _ in range(2)]
        for ao, idx, weight, coords in ni.block_loop(_sorted_mol, grids, nao, deriv=1):
            dkappa = mapa.eval_dkappa(coords, atom_params, c, mp)
            wv = weight * dkappa
            vtmp = _tau_dot(_sorted_mol, ao, ao, wv, None, None, None)
            add_sparse(dt_sorted, vtmp, idx)

            wv_s = weight * mapa.eval_kappa_scaled_weight(
                coords, atom_params, c, mp, dkappa=dkappa)
            stmp = _tau_dot(_sorted_mol, ao, ao, wv_s, None, None, None)
            add_sparse(s_sorted, stmp, idx)

            for acc, w in ((cross[0], wv), (cross[1], wv_s)):
                for k, (b, cc) in enumerate(((2, 3), (3, 1), (1, 2))):
                    aow = _scale_ao(ao[cc], w)
                    add_sparse(acc[k], _dot_ao_ao(_sorted_mol, ao[b], aow, None, None, None), idx)

        dt_sf = opt.unsort_orbitals(dt_sorted, axis=[0, 1])
        s_sf = opt.unsort_orbitals(s_sorted, axis=[0, 1])
        dt_sf = (dt_sf + dt_sf.T) * 0.5
        s_sf = (s_sf + s_sf.T) * 0.5

        # W^a_mu,nu = <d_b mu|w|d_c nu> - <d_c mu|w|d_b nu> = M_bc - M_bc.T
        def antisym(acc):
            return [m - m.T for m in (opt.unsort_orbitals(x, axis=[0, 1]) for x in acc)]
        Wx, Wy, Wz = antisym(cross[0])
        Ws = cp.stack(antisym(cross[1]))
        return dt_sf, Wx, Wy, Wz, s_sf, Ws

    def get_hcore(self, mol=None, mf=None):
        if mol is None:
            mol = self.mol
        assert not mol.has_ecp(), (
            'ZORA and ECP relativistic treatments are mutually exclusive; '
            'use an all-electron basis with .zora(), not an ECP.')

        key, cached = self._check_geometry()
        if cached is not None:
            return cached

        dt_sf, Wx, Wy, Wz, s_sf, Ws = self.get_zora_corr(mf)
        h_sf = hf.get_hcore(mol) + dt_sf
        nao = h_sf.shape[-1]
        pauli = _pauli()

        def two_component(h1, W):
            '''block_diag(h1, h1) + i sigma . W  as a [2nao, 2nao] matrix.'''
            out = block_diag(h1, h1).astype(cp.complex128)
            so = cp.einsum('sxy,spq->xpyq', 1j * pauli, W.astype(cp.complex128))
            return out + so.reshape(2 * nao, 2 * nao)

        hcore = two_component(h_sf, cp.stack([Wx, Wy, Wz]))
        # Full 2-component scaled-ZORA metric (scalar + spin-orbit parts), used
        # by ZORA_GSCF.get_scaled_mo_energy().
        self._s_zora = two_component(s_sf, Ws)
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

    def Gradients(self):
        raise NotImplementedError(
            'Analytical nuclear gradients for ZORA are not yet implemented.')

    nuc_grad_method = Gradients

    def Hessian(self):
        raise NotImplementedError(
            'Analytical nuclear Hessians for ZORA are not yet implemented.')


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

    def to_cpu(self):
        raise NotImplementedError(
            'ZORA has no CPU (PySCF) counterpart; call .undo_zora().to_cpu() '
            'if a non-relativistic CPU object is really what you want.')

    def get_hcore(self, mol=None):
        if mol is None:
            mol = self.mol
        return self.with_zora.get_hcore(mol, mf=self)

    def get_scaled_mo_energy(self, mo_energy=None, mo_coeff=None):
        '''van Lenthe scaled-ZORA spinor energies & total-energy correction,
        using the full 2-component S^ZORA (scalar + spin-orbit). Call after
        the SCF has converged.'''
        if mo_energy is None:
            mo_energy = self.mo_energy
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        s_zora = self.with_zora._s_zora
        mo_energy = cp.asarray(mo_energy)
        mo_coeff = cp.asarray(mo_coeff)
        mo_occ = cp.asarray(self.mo_occ)
        sc = s_zora.dot(mo_coeff)
        denom = 1.0 + cp.einsum('pi,pi->i', mo_coeff.conj(), sc).real
        scaled = mo_energy / denom
        self.mo_energy_scaled = scaled
        self.e_scaled_zora_corr = float(
            (-mo_occ * mo_energy * (denom - 1.0) / denom).sum().get())
        return scaled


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
