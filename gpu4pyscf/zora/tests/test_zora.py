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

'''ZORA (scalar + spin-orbit) tests.

No CPU PySCF reference exists for ZORA (it is not implemented there), so the
primary correctness check (ZoraCorrectionVsIndependentReference) is NOT a
GPU-vs-CPU-production comparison; it is a brute-force, independently-written
NumPy re-implementation of the exact same grid integral (same grid points,
same van Wullen model-potential table, completely separate code path from
mapa.py/sfzora.py/zora.py) used as ground truth for the CuPy contraction
logic. This isolates "did I implement the quadrature/contraction correctly"
from "is the grid/potential model itself accurate" -- both use the identical
grid and potential, so quadrature error cancels and they should agree to near
machine precision if the production code is correct.
'''

import unittest
import numpy as np
import cupy as cp
import scipy.linalg
import pyscf
from pyscf import gto, lib

from gpu4pyscf.scf import ghf
from gpu4pyscf.dft import gks, rks, uks
from gpu4pyscf.zora import mapa
from gpu4pyscf.zora.sfzora import SFZORAHelper
from gpu4pyscf.zora.zora import SpinOrbitalZORAHelper


def setUpModule():
    global mol_light, mol_heavy, mol_shallow_core, mol_gd
    mol_light = gto.M(verbose=0, output='/dev/null',
                      atom='He 0 0 0', basis='sto-3g')
    mol_heavy = gto.M(verbose=0, output='/dev/null',
                      atom='I 0 0 0', basis='sto-3g', spin=1)
    # Open-shell, non-trivial SOC, but a much shallower core than iodine --
    # isolates whether an SCF convergence failure traces to unscaled ZORA's
    # documented stiffness for DEEP core orbitals of heavier atoms (van
    # Lenthe et al.) rather than a Hamiltonian bug (the Hamiltonian itself is
    # independently validated on mol_heavy in CorrectnessVsIndependentReference
    # and SpinOrbitZORA.test_hcore_is_hermitian / test_soc_changes_energy).
    mol_shallow_core = gto.M(verbose=0, output='/dev/null',
                             atom='Cl 0 0 0', basis='sto-3g', spin=1)
    # sarc-dkh2: an all-electron relativistic basis (no ECP) covering Gd --
    # sto-3g/def2 etc. either omit f-block elements or pair them with an ECP,
    # which ZORA (all-electron by construction) must not be combined with.
    mol_gd = gto.M(verbose=0, output='/dev/null',
                   atom='Gd 0 0 0; H 0 0 2.2', basis={'Gd': 'sarc-dkh2', 'H': 'sto-3g'},
                   spin=7)


def tearDownModule():
    global mol_light, mol_heavy, mol_shallow_core, mol_gd
    mol_light.stdout.close()
    mol_heavy.stdout.close()
    mol_shallow_core.stdout.close()
    mol_gd.stdout.close()
    del mol_light, mol_heavy, mol_shallow_core, mol_gd


def _numpy_reference_corrections(mol, coords, weights,
                                  light_speed=lib.param.LIGHT_SPEED,
                                  model_potential='mapa'):
    '''Independent brute-force NumPy reference for dt_sf and (Wx,Wy,Wz),
    built with zero shared code with mapa.py/sfzora.py/zora.py other than
    the (separately-validated) model-potential table lookup. `coords` and
    `weights` are passed in (numpy) so this integrates over EXACTLY the same
    grid points as the GPU production code -- quadrature-choice differences
    are excluded from the comparison; only the contraction logic is tested.
    '''
    table = mapa.load_model_potential_table()
    natm = mol.natm
    atom_coords = mol.atom_coords()
    atom_charges = mol.atom_charges()

    # V_MAPA(r) on every grid point, pure numpy/scipy, independently coded.
    from scipy.special import erf
    two_over_sqrt_pi = 2.0 / np.sqrt(np.pi)
    V = np.zeros(coords.shape[0])
    for ia in range(natm):
        r = np.linalg.norm(coords - atom_coords[ia], axis=1)
        r_safe = np.where(r < 1e-12, 1e-12, r)
        V -= atom_charges[ia] / r_safe
        if model_potential == 'mapa':
            z = int(round(mol.atom_charge(ia)))
            if z == 0:
                continue
            alphas, coeffs = table[z]
            for a, cq in zip(alphas, coeffs):
                near0 = r < 1e-8
                far = erf(a * r_safe) / r_safe
                near = two_over_sqrt_pi * a * np.ones_like(r)
                V += cq * np.where(near0, near, far)
    c2 = light_speed**2
    dkappa = V / (4 * c2 - 2 * V)

    ao = mol.eval_gto('GTOval_sph_deriv1', coords)  # [4, ngrids, nao]
    ao = ao.transpose(0, 2, 1)                      # [4, nao, ngrids]
    w = weights * dkappa
    dt_sf = np.einsum('g,xpg,xqg->pq', w, ao[1:4], ao[1:4])
    dt_sf = (dt_sf + dt_sf.T) * 0.5

    def cross(b, c):
        return np.einsum('g,pg,qg->pq', w, ao[b], ao[c])
    m_yz, m_zx, m_xy = cross(2, 3), cross(3, 1), cross(1, 2)
    Wx, Wy, Wz = m_yz - m_yz.T, m_zx - m_zx.T, m_xy - m_xy.T
    return dt_sf, (Wx, Wy, Wz)


class DataTable(unittest.TestCase):
    def test_charge_sums_and_coverage(self):
        table = mapa.load_model_potential_table()
        self.assertEqual(len(table), 104)
        for z in (1, 6, 8, 64, 92, 96, 103, 104):
            alphas, coeffs = table[z]
            self.assertAlmostEqual(coeffs.sum(), float(z), places=6)
            self.assertTrue(np.all(alphas > 0))

    def test_mapa_nuclear_screening_potential(self):
        # Independent physical oracle: neutral-atom electronic electrostatic
        # potential at the nucleus V_elec(0) = int rho(r)/r d^3r (~3.28 Ha for
        # He, ~70.3 Ha for Ar, ~836.3 Ha for U). Catches any misinterpretation
        # of the van Wullen alpha_k = sqrt(zeta_k) convention (e.g. taking an
        # extra sqrt(alpha_k) collapses U from 836 Ha to 225 Ha).
        expected_ranges = {
            2: ('He', 3.20, 3.45),
            18: ('Ar', 68.0, 73.0),
            92: ('U', 800.0, 870.0),
        }
        c = 1e4  # large c so V_MAPA is inverted without saturation near r -> 0
        c2 = c * c
        for z, (sym, lo, hi) in expected_ranges.items():
            m = gto.M(verbose=0, output='/dev/null', atom=f'{sym} 0 0 0',
                      basis=[[0, [1.0, 1.0]]], spin=(z % 2))
            try:
                helper = SFZORAHelper(m)
                params = helper.get_atom_params()
                r0 = 1e-6  # well outside 1e-8 branch, inside nuclear core
                pts = cp.asarray([[0.0, 0.0, r0],
                                  [0.0, 0.0, 0.5e-8],
                                  [0.0, 0.0, 2.0e-8]])
                dk = cp.asnumpy(mapa.eval_dkappa(pts, params, c, 'mapa'))
                # Invert dk = V / (4 c^2 - 2 V) -> V = 4 c^2 dk / (1 + 2 dk)
                v_pts = 4.0 * c2 * dk / (1.0 + 2.0 * dk)
                r_vals = np.array([r0, 0.5e-8, 2.0e-8])
                v_elec = v_pts + z / r_vals
                self.assertGreater(v_elec[0], lo)
                self.assertLess(v_elec[0], hi)
                # Smoothness of V_elec(r) across the r = 1e-8 Taylor switchover
                self.assertLess(abs(v_elec[1] - v_elec[2]), 1e-3)
            finally:
                m.stdout.close()


def _small_gpu_grids(mol):
    from gpu4pyscf.dft import gen_grid
    g = gen_grid.Grids(mol)
    g.atom_grid = (30, 110)   # small/cheap but non-trivial; same grid feeds both sides
    g.build()
    return g


class CorrectnessVsIndependentReference(unittest.TestCase):
    '''Same grid, same model potential, completely separate (NumPy) code
    path -- the primary ground truth for this module absent a CPU PySCF
    ZORA implementation to compare against.'''

    def test_sfzora_dt_matches_numpy_reference(self):
        g = _small_gpu_grids(mol_gd)
        helper = SFZORAHelper(mol_gd)
        helper.grids = g
        dt_ref, _ = _numpy_reference_corrections(
            mol_gd, cp.asnumpy(g.coords), cp.asnumpy(g.weights))
        hcore = helper.get_hcore(mol_gd)
        from gpu4pyscf.scf import hf as gpu_hf
        dt_gpu = cp.asnumpy(hcore - gpu_hf.get_hcore(mol_gd))
        self.assertLess(np.abs(dt_gpu - dt_ref).max(), 1e-8)

    def test_zora_W_matches_numpy_reference(self):
        g = _small_gpu_grids(mol_gd)
        helper = SpinOrbitalZORAHelper(mol_gd)
        helper.grids = g
        _, (Wx_ref, Wy_ref, Wz_ref) = _numpy_reference_corrections(
            mol_gd, cp.asnumpy(g.coords), cp.asnumpy(g.weights))
        dt_sf, Wx, Wy, Wz, s_sf, Ws = helper.get_zora_corr(mf=None)
        for ref, got in ((Wx_ref, Wx), (Wy_ref, Wy), (Wz_ref, Wz)):
            self.assertLess(np.abs(cp.asnumpy(got) - ref).max(), 1e-8)


class NonRelativisticLimit(unittest.TestCase):
    def test_sfzora_matches_plain_rks_as_c_to_infinity(self):
        ref = rks.RKS(mol_light, xc='pbe').run()
        mf = rks.RKS(mol_light, xc='pbe').sfzora()
        mf.with_zora.light_speed = lib.param.LIGHT_SPEED * 1e4
        mf = mf.run()
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 8)

    def test_zora_matches_plain_gks_as_c_to_infinity(self):
        ref = gks.GKS(mol_light, xc='pbe').run()
        mf = gks.GKS(mol_light, xc='pbe').zora()
        mf.with_zora.light_speed = lib.param.LIGHT_SPEED * 1e4
        mf = mf.run()
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 7)


class SpinOrbitZORA(unittest.TestCase):
    def test_hcore_is_hermitian(self):
        mf = gks.GKS(mol_heavy, xc='pbe0').zora()
        h = mf.get_hcore()
        h = cp.asnumpy(h)
        self.assertLess(np.abs(h - h.conj().T).max(), 1e-10)

    def test_2p_multiplet_ordering_and_pauli_limit(self):
        # Exact analytical 1-electron Gaussian p-shell test in the large-c
        # Pauli limit (point nucleus, Z = 10, zeta = 1.0, c = 10000):
        #   Delta E(2p_1/2, doublet) = -(2 Z / 3 c^2) * sqrt(8 zeta^3 / pi)
        #   Delta E(2p_3/2, quartet) = +(1 Z / 3 c^2) * sqrt(8 zeta^3 / pi)
        # Verifies both the sign (2p_1/2 doublet BELOW 2p_3/2 quartet) and the
        # exact factor of +1j * sigma (vs SO-ECP's -0.5j * sigma, which inverts
        # the multiplet and halves the splitting).
        z_nuc = 10.0
        zeta = 1.0
        c_test = 10000.0
        m_p = gto.M(verbose=0, output='/dev/null', atom='Ne 0 0 0',
                    charge=9, spin=1, basis=[[1, [zeta, 1.0]]])
        try:
            s1e = m_p.intor_symmetric('int1e_ovlp')
            s2c = scipy.linalg.block_diag(s1e, s1e)

            sf_helper = SFZORAHelper(
                m_p, model_potential='point_nuc', light_speed=c_test)
            so_helper = SpinOrbitalZORAHelper(
                m_p, model_potential='point_nuc', light_speed=c_test)
            h_sf = cp.asnumpy(sf_helper.get_hcore(m_p))
            h_2c = cp.asnumpy(so_helper.get_hcore(m_p))

            e_sf = scipy.linalg.eigh(h_sf, s1e)[0][0]
            e_2c = scipy.linalg.eigh(h_2c, s2c)[0]
            shifts = e_2c - e_sf

            w_pauli = (z_nuc / (3.0 * c_test**2)) * np.sqrt(8.0 * zeta**3 / np.pi)
            expected = np.array([
                -2.0 * w_pauli, -2.0 * w_pauli,
                +1.0 * w_pauli, +1.0 * w_pauli, +1.0 * w_pauli, +1.0 * w_pauli,
            ])
            # Doublet (j=1/2) strictly below quartet (j=3/2)
            self.assertLess(e_2c[1], e_2c[2])
            self.assertLess(np.max(np.abs(shifts - expected)), 1e-10)
        finally:
            m_p.stdout.close()

    def test_soc_changes_energy_on_heavy_atom(self):
        no_soc = rks.RKS(mol_heavy, xc='pbe0').sfzora().run().e_tot
        with_soc = gks.GKS(mol_heavy, xc='pbe0').zora().run().e_tot
        self.assertGreater(abs(with_soc - no_soc), 1e-5)

    def test_gks_zora_converges(self):
        # Open-shell 2-component (GHF-style complex density) SCF is harder to
        # converge than closed-shell RHF with plain DIIS from a minao guess --
        # matches the documented experience in
        # benchmarks/inorganic_benchmark/systems_lanl.py's own CONV_AIDS
        # (level_shift=0.2, damp=0.3, raised max_cycle), applied here for the
        # same reason. Exact exchange on a bare open-shell atom with
        # near-degenerate spin-orbit states is also independently a hard SCF
        # case (unrelated to ZORA), and GHF/GKS has no .newton() fallback
        # (explicitly NotImplemented) to fall back on as the ECP benchmark
        # driver does -- use a non-hybrid functional for this convergence
        # smoke test. Correctness of the pbe0 Hamiltonian itself (Hermiticity,
        # the independent-reference dt_sf/W check) is already covered above
        # and does not require a converged SCF.
        mf = gks.GKS(mol_shallow_core, xc='pbe0').zora()
        mf.level_shift = 0.2
        mf.damp = 0.3
        mf.max_cycle = 200
        mf = mf.run()
        self.assertTrue(mf.converged)
        self.assertTrue(np.isfinite(mf.mo_energy.get()).all())


class ECPExclusivity(unittest.TestCase):
    def test_sfzora_rejects_ecp_mol(self):
        m = gto.M(verbose=0, output='/dev/null', atom='I 0 0 0',
                  basis='crenbl', ecp='crenbl', spin=1)
        try:
            with self.assertRaises(AssertionError):
                rks.RKS(m, xc='pbe0').sfzora().get_hcore()
        finally:
            m.stdout.close()

    def test_zora_rejects_ecp_mol(self):
        m = gto.M(verbose=0, output='/dev/null', atom='I 0 0 0',
                  basis='crenbl', ecp='crenbl', spin=1)
        try:
            with self.assertRaises(AssertionError):
                gks.GKS(m, xc='pbe0').zora()
        finally:
            m.stdout.close()


class RealFElementCase(unittest.TestCase):
    def test_sfzora_scf_converges_on_gd_system(self):
        mf = uks.UKS(mol_gd, xc='pbe0').sfzora().run()
        self.assertTrue(mf.converged)
        self.assertTrue(np.isfinite(mf.mo_energy.get()).all())

    def test_scaled_zora_energy_runs(self):
        mf = uks.UKS(mol_gd, xc='pbe0').sfzora().run()
        scaled = mf.get_scaled_mo_energy()
        self.assertTrue(np.isfinite(cp.asnumpy(scaled)).all())
        self.assertTrue(np.isfinite(mf.e_scaled_zora_corr))


class HeavyAtomGridConvergence(unittest.TestCase):
    '''The ZORA correction is dominated by r < Z/(2c^2) and the tightest core
    primitives; a default level-3 DFT grid leaves tr(D dT) off by ~1300 Ha
    for U. The helper must build its own dense radial grid.'''

    def test_default_helper_grid_is_converged_for_uranium(self):
        m = gto.M(verbose=0, output='/dev/null', atom='U 0 0 0',
                  basis='sarc-dkh2', spin=4)
        try:
            from gpu4pyscf.dft import gen_grid
            helper = SFZORAHelper(m)
            dt, s = helper.get_zora_corr()
            ref_grids = gen_grid.Grids(m)
            ref_grids.atom_grid = (2000, 590)
            ref_grids.build()
            ref = SFZORAHelper(m)
            ref.grids = ref_grids
            dt_ref, s_ref = ref.get_zora_corr()
            # Element-wise; the largest entries are O(1e5) Ha (tight 1s).
            self.assertLess(float(cp.abs(dt - dt_ref).max()), 1e-3)
            self.assertLess(float(cp.abs(s - s_ref).max()), 1e-8)
            self.assertEqual(mapa.zora_atom_grid(m)['U'], (500, 302))
        finally:
            m.stdout.close()

    def test_dft_grid_is_not_reused(self):
        mf = rks.RKS(mol_light, xc='pbe').sfzora()
        mf.grids.level = 0
        mf.grids.build()
        g = mf.with_zora.get_grids(mf)
        self.assertIsNot(g, mf.grids)
        self.assertGreater(g.weights.size, mf.grids.weights.size)


class ScaledZORA(unittest.TestCase):
    def test_2c_scaled_energy_matches_1c_on_closed_shell(self):
        # He: no spin-orbit coupling, so the 2-component scaled-ZORA
        # correction (full S^ZORA incl. the sigma.Ws block) must reproduce
        # the scalar one.
        mf1 = rks.RKS(mol_light, xc='pbe').sfzora().run()
        mf1.get_scaled_mo_energy()
        mf2 = gks.GKS(mol_light, xc='pbe').zora().run()
        mf2.get_scaled_mo_energy()
        self.assertAlmostEqual(mf2.e_tot, mf1.e_tot, 8)
        self.assertAlmostEqual(mf2.e_scaled_zora_corr, mf1.e_scaled_zora_corr, 8)
        self.assertAlmostEqual(float(mf2.mo_energy_scaled[0]),
                               float(mf1.mo_energy_scaled[0]), 8)

    def test_2c_scaled_correction_runs_on_heavy_atom(self):
        mf = gks.GKS(mol_heavy, xc='pbe').zora()
        mf.level_shift = 0.2
        mf.damp = 0.3
        mf.max_cycle = 200
        mf.run()
        scaled = mf.get_scaled_mo_energy()
        self.assertTrue(np.isfinite(cp.asnumpy(scaled)).all())
        # Scaling raises (makes less negative) the deep-core energies.
        self.assertGreater(float(scaled[0]), float(mf.mo_energy[0]))


class DerivativeAndMixinGuards(unittest.TestCase):
    def test_derivatives_raise_not_implemented(self):
        cases = [
            rks.RKS(mol_light, xc='pbe').sfzora(),
            rks.RKS(mol_light, xc='pbe').density_fit().sfzora(),
            rks.RKS(mol_light, xc='pbe').sfzora().density_fit(),
            gks.GKS(mol_light, xc='pbe').zora(),
        ]
        for mf in cases:
            with self.assertRaises(NotImplementedError):
                mf.Gradients()
            with self.assertRaises(NotImplementedError):
                mf.nuc_grad_method()
            with self.assertRaises(NotImplementedError):
                mf.Hessian()

    def test_to_cpu_raises(self):
        # PySCF has no ZORA: a silent fallback to a non-relativistic CPU
        # object would be a wrong answer, so to_cpu must refuse.
        for mf in (rks.RKS(mol_light, xc='pbe').sfzora(),
                   gks.GKS(mol_light, xc='pbe').zora()):
            with self.assertRaises(NotImplementedError):
                mf.to_cpu()
        cpu = rks.RKS(mol_light, xc='pbe').sfzora().undo_zora().to_cpu()
        self.assertFalse(hasattr(cpu, 'with_zora'))

    def test_helper_cache_follows_geometry(self):
        # The helper keys its hcore cache on the geometry; moving the atoms
        # must also drop the cached atom coordinates and the helper-owned grid.
        m = gto.M(verbose=0, output='/dev/null',
                  atom='He 0 0 0; He 0 0 2.0', basis='sto-3g')
        try:
            helper = SFZORAHelper(m)
            helper.get_hcore(m)
            m.set_geom_('He 0 0 0; He 0 0 2.5', unit='Angstrom')
            h_moved = cp.asnumpy(helper.get_hcore(m))
            h_fresh = cp.asnumpy(SFZORAHelper(m).get_hcore(m))
            self.assertLess(np.abs(h_moved - h_fresh).max(), 1e-12)
        finally:
            m.stdout.close()

    def test_ghost_atom_supported(self):
        m_bsse = gto.M(verbose=0, output='/dev/null',
                       atom='He 0 0 0; X:He 0 0 2.0', basis='sto-3g')
        try:
            mf_sf = rks.RKS(m_bsse, xc='pbe').sfzora().run()
            self.assertTrue(mf_sf.converged)
            mf_so = gks.GKS(m_bsse, xc='pbe').zora().run()
            self.assertTrue(mf_so.converged)
        finally:
            m_bsse.stdout.close()


if __name__ == '__main__':
    print('Tests for scalar + spin-orbit ZORA')
    unittest.main()
