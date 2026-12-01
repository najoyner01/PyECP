# Agentic Implementation Plan: ZORA (Scalar & Spin-Orbit) and Spin-Orbit Nuclear Gradients in PyECP (`lbl_pyscf_v2`)

> **Target Repository:** `/global/homes/n/najoyner/PyECP/lbl_pyscf_v2` (`gpu4pyscf` plugin on Perlmutter A100, `sm_80`, CUDA 13.2, Python 3.13 venv)  
> **Companion Design Docs:**  
> - [`CLAUDE.md`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/CLAUDE.md) — Build, test, CuPy/cuTENSOR conventions, and ctypes CUDA patterns  
> - [`docs/adf-parity-strategy.md`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/docs/adf-parity-strategy.md) — Overall ADF replacement roadmap  
> - [`docs/ecp-so-design.md`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/docs/ecp-so-design.md) — Spin-orbit ECP (`get_ecp_so` / `get_soc_1e`) architecture  
> - [`docs/ghf-gradient-design.md`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/docs/ghf-gradient-design.md) — First-principles derivation of the 2-component `GHF` nuclear gradient  

---

## 0. Context, Scope, & Architectural Framing

### 0.1 Why Both ZORA and SO-ECP Are Needed for Actinide Benchmarks
PyECP targets two complementary $f$-element benchmark suites:
1. **70 ADF Benchmark Cases (`/global/homes/n/najoyner/work/f-element_tests_extracted/ADF_cases`):**
   - Actinides (`U`, `Pu`, `Am`, `Cm`) and Lanthanides (`Ce`, `Pr`, `Nd`, `Pm`, `Eu`, `Gd`, `Tb`, `Tm`, `Yb`), 38–202 atoms.
   - All 70 inputs specify `Relativity / Formalism ZORA` (`Potential MAPA`, `Level Scalar`), using `PBE`, `PBE0`, `TPSSh`, or `M06-2X`, `Grimme3` (`D3zero`) or `Grimme4` (`D4`), and `COSMO` solvation (`Water`, `Hexane`, `Toluene`) or gas phase.
2. **39 LANL Experimental $f$-Element Complexes (`benchmarks/inorganic_benchmark/systems_lanl.py`):**
   - Actinides (`Th`, `U`, `Np`, `Pu`, `Am`, `Cm`) and Lanthanides (`Ce`–`Er`), 16–211 atoms, 570–3747 AOs at `def2-TZVP` + `stuttgart-rsc`.

In a Gaussian-Type Orbital (GTO) code like `gpu4pyscf`, relativistic treatments divide across **two axes**:
- **Level of Theory:** **Scalar Relativity (1-component, spin-free)** vs. **Spin-Orbit Relativity (2-component, spin-dependent)**
- **Hamiltonian Family:** **All-Electron ZORA (with MAPA)** vs. **All-Electron X2C (`sfx2c1e` / `x2c1e`)** vs. **Small-Core Relativistic ECP (`get_ecp` + `get_soc_1e`)**

| Relativistic Family | **1-Component Scalar (`RHF`/`UHF`/`RKS`/`UKS`)** | **2-Component Spin-Orbit (`GHF`/`GKS`)** | **Nuclear Gradients (1c Scalar / 2c Spin-Orbit)** |
| :--- | :--- | :--- | :--- |
| **ZORA (`MAPA`)**<br>*(Direct ADF parity; grid-integrated)* | **Phase 1.2** (`mf.sfzora()`) | **Phase 1.3** (`mf.zora()` on `GHF`/`GKS`) | **Phase 3.1** (Grid derivative of $\Delta\kappa(\mathbf{r})$ — both 1c & 2c) |
| **Relativistic ECP**<br>*(Fastest for 50–210 atom complexes)* | ✅ **Done** (`get_ecp` in `gto/ecp.py`) | ✅ **Done** (`get_ecp_so` / `get_soc_1e` in `gto/ecp.py`) | 1c Scalar: ✅ **Done** (`grad/rhf.py`)<br>2c SO-ECP: **Phase 3.2** (`ecp_so_ip.cu`) |
| **1-Electron X2C**<br>*(Exact 1e Dirac decoupling)* | ✅ **Done** (`x2c/sfx2c1e.py`) | ✅ **Done** (`x2c/x2c.py:SpinOrbitalX2CHelper`) | Deferred (requires differentiating $\mathbf{X}$ and $\mathbf{R}$ decoupling matrices) |

### 0.2 Performance & Usage Guidance for Agents
- **All-electron ZORA (`SARC-ZORA-TZVP` / `SARC-DKH2` / `ano-rcc`)** carries all 92–96 electrons on an actinide and steep core primitives ($\alpha \sim 10^5\text{--}10^7\text{ Bohr}^{-2}$). Its 2-electron J/K/DF cost is identical to all-electron X2C and significantly higher than a small-core ECP. Never combine `.zora()` or `.x2c()` with `mol.has_ecp()`; raise `NotImplementedError` if both are requested on the same atom.
- **Density Fitting (`mf.density_fit(auxbasis=make_auxbasis(mol, mp2fit=False))`)** is mandatory for large (>1000 AO) actinide complexes on both CPU and GPU. Every SCF and gradient path implemented below **must** support both direct 4-center JK and density-fitted (`_DFHF`) JK.

### 0.3 Environment & Build Quick Reference
```bash
cd /global/homes/n/najoyner/PyECP/lbl_pyscf_v2
source env.sh   # loads python/3.13 + cudatoolkit/13.2, activates venv, sets PYTHONPATH

# Rebuild CUDA extensions when modifying gpu4pyscf/lib/**/*.cu
cmake -S gpu4pyscf/lib -B build/temp.gpu4pyscf -DCUDA_ARCHITECTURES=80-real -DBUILD_LIBXC=OFF
cmake --build build/temp.gpu4pyscf -j 16
```

---

## Phase 0: Pre-Requisite $f$-Element Fixes in Existing Modules

Before landing ZORA and 2c gradients, fix two concrete issues identified during the $f$-element benchmark audit:

### 0.1 Fix Missing Lanthanide/Actinide Cavity Radii in `PCM` / `COSMO`
- **Problem:** `gpu4pyscf/solvent/pcm.py` defaults to `pyscf.data.radii.VDW`. In `pyscf/data/radii.py`, `VDW` sets `unknown = 1.999999` Å for **all lanthanides (`La`–`Lu`, $Z=57\text{--}71$) and all actinides except Uranium (`Ac`, `Th`, `Pa`, `Np`, `Pu`, `Am`, `Cm`–`Lr`)**. `radii.MM3` also has `unknown` for `Am` ($Z=95$) and `Cm` ($Z=96$).
- **Fix in [`gpu4pyscf/solvent/pcm.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/solvent/pcm.py):**
  - Define a helper `get_default_pcm_radii_table()` that starts from `radii.VDW.copy()` and replaces any entry equal to `radii.VDW[0]` (`1.999999 / BOHR`) with `radii.UFF[z]` (or Mantina/Bondi/Alvarez $f$-block VDW radii) so `Cm`, `Am`, `Pu`, `Np`, `Gd`, `Eu`, `Pm`, `Pr`, `Tm`, `Yb` receive physical radii automatically without breaking main-group `VDW` parity with CPU PySCF.
- **Enable `.PCM()` and `.SMD()` on `GHF` / `GKS`:**
  - In [`gpu4pyscf/solvent/_attach_solvent.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/solvent/_attach_solvent.py) and [`gpu4pyscf/scf/ghf.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/scf/ghf.py#L154-L158):
    - Replace `GHF.PCM = NotImplementedError` with `pcm_for_scf`.
    - Because the solvent reaction field is a spin-independent electrostatic potential, `_attach_solvent` on a 2-component `GHF`/`GKS` object with density matrix `dm` ($2N_{\text{AO}} \times 2N_{\text{AO}}$) simply passes the real spin-traced density $\mathbf{D}_{\text{tot}} = \operatorname{Re}(\mathbf{D}_{\alpha\alpha} + \mathbf{D}_{\beta\beta})$ into `with_solvent._get_vind(D_tot)`, and adds the resulting $N_{\text{AO}} \times N_{\text{AO}}$ solvent potential matrix `v_solv` to both diagonal spin blocks (`block_diag(v_solv, v_solv)`).
    - Similarly, for `GHF`/`GKS` gradients, pass `D_tot` into the PCM nuclear gradient contribution.

### 0.2 Expand `F_BLOCK` Lists in Benchmark Drivers
- Update [`benchmarks/inorganic_benchmark/systems_lanl.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/benchmarks/inorganic_benchmark/systems_lanl.py#L57-L59) so `LANTHANIDES` includes all 15 lanthanides (`La`–`Lu`) and `ACTINIDES` includes all 15 actinides (`Ac`–`Lr`), with a clean fallback to `crenbl` (or BSE `def2-tzvp`) for `La` and `Lu` (which are absent from `stuttgart_rsc.dat`'s ECP table).

---

## Phase 1: ZORA (Scalar & Spin-Orbit) Implementation (`gpu4pyscf/zora/`)

### 1.1 Mathematical Formulation of ZORA with Model Atomic Potential (`MAPA`)

Starting from the 4-component Dirac equation with van Lenthe's **Model Atomic Potential Approximation (MAPA)**, where the molecular potential in the small-component denominator is replaced by a superposition of pre-tabulated neutral spherical atomic potentials:

$$V_{\text{MAPA}}(\mathbf{r}) = \sum_{A=1}^{N_{\text{atm}}} V_A^{\text{atom}}\!\left(|\mathbf{r} - \mathbf{R}_A|\right) < 0$$

Define the dimensionless positive relativistic factor $\kappa(\mathbf{r})$ and its short-range deviation $\Delta\kappa(\mathbf{r})$ from the non-relativistic kinetic factor $\frac{1}{2}$:

$$\kappa(\mathbf{r}) = \frac{c^2}{2c^2 - V_{\text{MAPA}}(\mathbf{r})}, \qquad \Delta\kappa(\mathbf{r}) = \kappa(\mathbf{r}) - \frac{1}{2} = \frac{V_{\text{MAPA}}(\mathbf{r})}{4c^2 - 2V_{\text{MAPA}}(\mathbf{r})} \in \left(-\tfrac{1}{2}, 0\right)$$

where $c = \text{lib.param.LIGHT\_SPEED} = 137.035999679\text{ a.u.}$

#### Why the $\Delta\kappa(\mathbf{r})$ Split Is Critical on GTO Grids
Evaluating the full kinetic integral $\frac{1}{2}\int |\nabla\chi_\mu|^2 d\mathbf{r}$ numerically on a Becke grid introduces quadrature noise in valence/tail regions. By splitting $\kappa(\mathbf{r}) = \frac{1}{2} + \Delta\kappa(\mathbf{r})$, we use the **exact analytical GTO kinetic integral** $T^{\text{NR}}_{\mu\nu} = \text{int1e\_kin}$ for the $\frac{1}{2}$ term and only integrate the short-range relativistic correction $\Delta\kappa(\mathbf{r})$ on the DFT grid (where $\Delta\kappa(\mathbf{r}) \propto -Z_A/r$ is localized near the nuclei and vanishes as $r \to \infty$):

1. **1-Component Scalar ZORA (`Level Scalar`):**
   $$h^{\text{sf-ZORA}}_{\mu\nu} = T^{\text{NR}}_{\mu\nu} + V^{\text{nuc}}_{\mu\nu} + \Delta T^{\text{sf-ZORA}}_{\mu\nu}$$
   $$\Delta T^{\text{sf-ZORA}}_{\mu\nu} = \int \Delta\kappa(\mathbf{r})\,\nabla\chi_\mu(\mathbf{r}) \cdot \nabla\chi_\nu(\mathbf{r})\,d\mathbf{r} \quad (\text{real, symmetric } N_{\text{AO}}\times N_{\text{AO}})$$

2. **2-Component Spin-Orbit ZORA (`Level Spin-Orbit`):**
   In the $2N_{\text{AO}} \times 2N_{\text{AO}}$ spin-orbital basis $(\alpha, \beta)$, integration by parts moves $\nabla V_{\text{MAPA}}$ onto the AO basis functions so no numerical derivative of $V_{\text{MAPA}}$ is required for the 0th-order Hamiltonian:
   $$\mathbf{H}^{\text{2c-ZORA}} = \begin{pmatrix} \mathbf{h}^{\text{sf-ZORA}} & \mathbf{0} \\ \mathbf{0} & \mathbf{h}^{\text{sf-ZORA}} \end{pmatrix} + \mathbf{H}^{\text{SO-ZORA}}$$
   where the spin-orbit matrix is constructed from the 3-component real antisymmetric spatial integral tensor $\mathbf{W} = (W^x, W^y, W^z)$ of shape `[3, nao, nao]`:
   $$W^a_{\mu\nu} = \int \Delta\kappa(\mathbf{r}) \left(\nabla\chi_\mu(\mathbf{r}) \times \nabla\chi_\nu(\mathbf{r})\right)_a d\mathbf{r} = -W^a_{\nu\mu}, \qquad a \in \{x, y, z\}$$
   contracted with the Pauli matrices $\boldsymbol{\sigma} = (\sigma_x, \sigma_y, \sigma_z)$:
   $$H^{\text{SO-ZORA}}_{s\mu,\,s'\nu} = \sum_{a \in \{x,y,z\}} (-i\,\sigma^a_{ss'})\,W^a_{\mu\nu} \implies \begin{pmatrix} -i W^z & -i W^x - W^y \\ -i W^x + W^y & +i W^z \end{pmatrix}$$
   *(Note on sign & factor of $\frac{1}{2}$: Since $(\boldsymbol{\sigma}\cdot\mathbf{p})\kappa(\mathbf{r})(\boldsymbol{\sigma}\cdot\mathbf{p}) = \mathbf{p}\cdot\kappa\mathbf{p}\,\mathbf{I}_2 + i\boldsymbol{\sigma}\cdot(\mathbf{p}\kappa \times \mathbf{p})$ and $\mathbf{p} = -i\nabla$, we have $\langle \chi_\mu | (\boldsymbol{\sigma}\cdot\mathbf{p})\Delta\kappa(\boldsymbol{\sigma}\cdot\mathbf{p}) | \chi_\nu \rangle = \int \Delta\kappa\,\nabla\chi_\mu\cdot\nabla\chi_\nu\,\mathbf{I}_2\,d\mathbf{r} + i\,\boldsymbol{\sigma}\cdot \int \Delta\kappa\,(\nabla\chi_\mu \times \nabla\chi_\nu)\,d\mathbf{r}$. Because $W^a_{\mu\nu}$ is real and antisymmetric $(W^a)^T = -W^a$ and $\boldsymbol{\sigma}$ is Hermitian, $i\sum_a \sigma^a \otimes W^a$ is manifestly Hermitian: $(i\sigma^a \otimes W^a)^\dagger = -i(\sigma^a)^\dagger \otimes (W^a)^T = i\sigma^a \otimes W^a$. Verify the sign convention against `x2c._sigma_dot` in [`gpu4pyscf/x2c/x2c.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/x2c/x2c.py#L501-L509) where `int1e_spnucsp` has $\langle \nabla\chi_\mu \times \nabla\chi_\nu \rangle$ paired with `+1j * lib.PauliMatrices`.)*

3. **Scaled ZORA Energy Correction:**
   - Define the metric-scaling integral matrix (`[nao, nao]` for 1c, `[2*nao, 2*nao]` for 2c):
     $$S^{\text{ZORA}}_{\mu\nu} = \int \frac{\kappa(\mathbf{r})^2}{c^2} (\boldsymbol{\sigma}\cdot\nabla\chi_\mu)^\dagger (\boldsymbol{\sigma}\cdot\nabla\chi_\nu)\,d\mathbf{r}$$
     - For 1c Scalar ZORA: $S^{\text{sf-ZORA}}_{\mu\nu} = \int \frac{\kappa(\mathbf{r})^2}{c^2} \nabla\chi_\mu(\mathbf{r}) \cdot \nabla\chi_\nu(\mathbf{r})\,d\mathbf{r}$.
     - For 2c Spin-Orbit ZORA: $\mathbf{S}^{\text{2c-ZORA}} = \operatorname{block\_diag}(\mathbf{S}^{\text{sf-ZORA}}, \mathbf{S}^{\text{sf-ZORA}}) + i\sum_a \sigma^a \otimes \int \frac{\kappa(\mathbf{r})^2}{c^2} (\nabla\chi_\mu \times \nabla\chi_\nu)_a d\mathbf{r}$.
   - For each converged MO $\psi_i = \sum_\mu C_{\mu i} \chi_\mu$ with ZORA orbital energy $\varepsilon_i$, the van Lenthe scaled orbital energy is:
     $$\varepsilon_i^{\text{scaled}} = \frac{\varepsilon_i}{1 + \mathbf{C}_i^\dagger \mathbf{S}^{\text{ZORA}} \mathbf{C}_i}, \qquad \Delta E_{\text{scaled-ZORA}} = -\sum_{i} n_i\,\varepsilon_i\,\frac{\mathbf{C}_i^\dagger \mathbf{S}^{\text{ZORA}} \mathbf{C}_i}{1 + \mathbf{C}_i^\dagger \mathbf{S}^{\text{ZORA}} \mathbf{C}_i}$$
   - Store `mf.mo_energy_scaled` and `mf.e_scaled_zora_corr` on the SCF object so users can compare both unscaled ZORA and Scaled ZORA energies directly against ADF output (`Scaled ZORA Orbital Energies` / `NOTE: This scaled ZORA energy correction...`).

---

### 1.2 File-by-File Design for `gpu4pyscf/zora/`

Create the new package `gpu4pyscf/zora/`:
```text
gpu4pyscf/zora/
  __init__.py
  mapa.py          # Model Atomic Potential V_MAPA(r) & dV_MAPA/dr on GPU grids
  sfzora.py        # 1-component Scalar ZORA (SFZORAHelper, SFZORA_SCF mixin)
  zora.py          # 2-component Spin-Orbit ZORA (SpinOrbitalZORAHelper, ZORA_GSCF mixin)
  grad.py          # Analytical nuclear gradients for 1c Scalar ZORA & 2c Spin-Orbit ZORA
  tests/
    test_zora.py   # Value, round-trip, and finite-difference gradient tests
```

#### Step 1.2.1: `gpu4pyscf/zora/mapa.py` — GPU Model Atomic Potential
Support two selectable `model_potential` modes on `ZORAHelperBase`:
1. **`model_potential = 'mapa'` (Default — van Lenthe / ORCA / NWChem Gaussian-expansion model potential):**
   - For each element $Z \in [1, 103]$, $V_A^{\text{atom}}(r)$ is the electrostatic potential of the spherical neutral atom:
     $$V_A^{\text{atom}}(r) = -\frac{Z_A}{r} + V_A^{\text{elec}}(r)$$
   - Where $V_A^{\text{elec}}(r)$ is represented either by:
     - **Option A (Parameterized Gaussian density expansion, ORCA/NWChem style):** $\rho_A^{\text{atom}}(r) = \sum_k c_{A,k} \left(\frac{\alpha_{A,k}}{\pi}\right)^{3/2} e^{-\alpha_{A,k} r^2}$, whose electrostatic potential is analytical in terms of $\operatorname{erf}(\sqrt{\alpha_{A,k}}\,r)/r$:
       $$V_A^{\text{atom}}(r) = -\frac{Z_A}{r} + \sum_k q_{A,k} \frac{\operatorname{erf}\!\left(\sqrt{\alpha_{A,k}}\,r\right)}{r}, \qquad \sum_k q_{A,k} = Z_A$$
       Notice the huge advantage of this form on GPU:
       1. `cupyx.scipy.special.erf` is already used in `gpu4pyscf/solvent/pcm.py`.
       2. As $r \to \infty$, $\operatorname{erf}(\sqrt{\alpha_{A,k}}r) \to 1$, so $V_A^{\text{atom}}(r)$ decays exponentially as $-\sum_k q_{A,k} \frac{\operatorname{erfc}(\sqrt{\alpha_{A,k}}r)}{r}$ (strictly short-range!).
       3. As $r \to 0$, $\frac{\operatorname{erf}(\sqrt{\alpha}r)}{r} \to \frac{2\sqrt{\alpha}}{\sqrt{\pi}} \left(1 - \frac{\alpha r^2}{3} + \cdots\right)$, which is completely smooth, and its radial derivative $\frac{1}{r}\frac{dV_A^{\text{atom}}}{dr}$ is closed-form and vectorized in CuPy!
     - **Option B (On-the-fly spherical NR-LDA/PBE atomic density from PySCF's `scf.atom_hf` / `dft.numint`):** Fit or evaluate the spherical atomic density once per unique element in `mol` and cache by `(elem, basis_hash)`.
   - **Recommendation:** Provide the analytical $\operatorname{erfc}$ Gaussian-screened nuclear potential (Option A, using standard van Lenthe / Almlöf / SAD radial shells generated from spherical atomic densities and cached per element) as default `'mapa'`, plus `'point_nuc'` ($V_A^{\text{atom}}(r) = -Z_A/r$, bare nuclear ZORA) as an option for 1-electron ion tests ($\text{U}^{91+}$, $\text{Th}^{89+}$) where ZORA can be compared against exact analytical/CPU benchmarks without model-potential ambiguity.
2. **GPU Kernel / CuPy Vectorization (`eval_mapa(mol, coords, with_deriv=False)`):**
   - Given `coords` of shape `[ngrids, 3]` on GPU (processed in grid blocks inside `ni.block_loop` so memory stays $O(N_{\text{atm}} \times N_{\text{blk}})$ where $N_{\text{blk}} \sim 8192$):
     - Compute $\mathbf{r}_{Ag} = \mathbf{r}_g - \mathbf{R}_A$ (`[natm, nblk, 3]`) and $r_{Ag} = \|\mathbf{r}_{Ag}\|$.
     - Evaluate $V_A(r_{Ag}) = -\sum_k q_{A,k} \frac{\operatorname{erfc}(\sqrt{\alpha_{A,k}}\,r_{Ag})}{r_{Ag}}$ and sum over $A$ to get $V_{\text{MAPA}}(\mathbf{r}_g)$ (`[nblk]`).
     - Compute $\Delta\kappa(\mathbf{r}_g) = \frac{V_{\text{MAPA}}(\mathbf{r}_g)}{4c^2 - 2V_{\text{MAPA}}(\mathbf{r}_g)}$.
     - When `with_deriv=True` (needed in Phase 3.1 for nuclear gradients), also return $\frac{1}{r_{Ag}}\frac{dV_A}{dr_{Ag}}$ (`[natm, nblk]`) so the force on atom $A$ is a single `contract('ag,g,agx->ax', dv_dr_over_r, dkappa_dV_weight, r_Ag)`.

#### Step 1.2.2: `gpu4pyscf/zora/sfzora.py` — 1-Component Scalar ZORA
- Implement `SFZORAHelper(ZORAHelperBase)`:
  ```python
  def get_zora_corr(self, mol=None, grids=None, with_so=False, with_scaled=False):
      """Compute 1e ZORA correction matrices on the GPU Becke grid.
      Returns:
          dt_sf : cp.ndarray [nao, nao] (real, symmetric)
          w_so  : cp.ndarray [3, nao, nao] (real, antisymmetric) if with_so else None
          s_sf  : cp.ndarray [nao, nao] if with_scaled else None
      """
  ```
- **Grid Choice for ZORA (`get_zora_grids(mol)`):**
  - Because $\Delta\kappa(\mathbf{r})$ is peaked near the nucleus ($r \lesssim 1/Z$), standard DFT grids `(75, 302)` work well for valence differences, but ZORA benefits from radial grid treutler/gauss-chebyshev enrichment (`radi.treutler` or `atom_grid=(99, 302)` for $Z > 36$ when `zora_grids` is auto-built). If the parent `mf` is a `KohnShamDFT` instance with `mf.grids` already initialized, reuse `mf.grids` by default (matching how ADF integrates ZORA on its `BeckeGrid`), while allowing `mf.with_zora.grids` to be customized independently (essential when running ZORA with `RHF`/`UHF`/`GHF` where `mf.grids` does not exist on the base HF class).
- **Sorted-AO Integration Loop (Must follow `numint.py` / `numint2c.py` pattern):**
  - Build `ni = numint.NumInt()` and `opt = ni.gdftopt` (`_sorted_mol = opt._sorted_mol`).
  - Loop over grid blocks with `ao_deriv = 1`:
    ```python
    for ao, mask, weight, coords in ni.block_loop(_sorted_mol, grids, nao, ao_deriv=1, max_memory=max_memory):
        # ao has shape [4, nao_sub, nblk]: ao[0]=chi, ao[1]=dx, ao[2]=dy, ao[3]=dz
        dkappa = eval_mapa(_sorted_mol, coords, model=self.model_potential)  # [nblk]
        wv = weight * dkappa                                                  # [nblk]
        # Scalar ZORA: sum_{x=1..3} < d_x chi_mu | w * dkappa | d_x chi_nu >
        vtmp = _tau_dot(_sorted_mol, ao, ao, wv, mask, shls_slice, ao_loc)
        add_sparse(dt_sf_sorted, vtmp, mask)
    dt_sf = opt.unsort_orbitals(dt_sf_sorted, axis=[0, 1])
    ```
  - Then `get_hcore(mol)` returns `int1e_kin + int1e_nuc + dt_sf`.
- **Wire `sfzora(mf)` into `gpu4pyscf/scf/hf.py` and `gpu4pyscf/dft/rks.py`:**
  - Add `.sfzora()` (and `.zora()` alias on 1c `RHF`/`UHF`/`ROHF`/`RKS`/`UKS`/`ROKS`) returning `lib.set_class(SFZORA_SCF(mf), (SFZORA_SCF, mf.__class__))`.
  - Cache `_hcore_zora` on `SFZORAHelper` keyed by `mol.atom_coords()` hash so `get_hcore()` is only evaluated **once per geometry**, not every SCF cycle! (Reset cache in `reset(self, mol=None)`.)

#### Step 1.2.3: `gpu4pyscf/zora/zora.py` — 2-Component Spin-Orbit ZORA
- Implement `SpinOrbitalZORAHelper(ZORAHelperBase)`:
  - In the same `ni.block_loop(_sorted_mol, grids, nao, ao_deriv=1)` pass that computes `dt_sf`, compute the three cross-product components:
    $$\begin{aligned}
    W^x_{\mu\nu} &= \langle \partial_y \chi_\mu | w\Delta\kappa | \partial_z \chi_\nu \rangle - \langle \partial_z \chi_\mu | w\Delta\kappa | \partial_y \chi_\nu \rangle \\
    W^y_{\mu\nu} &= \langle \partial_z \chi_\mu | w\Delta\kappa | \partial_x \chi_\nu \rangle - \langle \partial_x \chi_\mu | w\Delta\kappa | \partial_z \chi_\nu \rangle \\
    W^z_{\mu\nu} &= \langle \partial_x \chi_\mu | w\Delta\kappa | \partial_y \chi_\nu \rangle - \langle \partial_y \chi_\mu | w\Delta\kappa | \partial_x \chi_\nu \rangle
    \end{aligned}$$
    Note that if we define $M_{ab} = \langle \partial_a \chi_\mu | w\Delta\kappa | \partial_b \chi_\nu \rangle$ via `_dot_ao_ao(_sorted_mol, ao[a], _scale_ao(ao[b], wv), ...)`, then by anti-symmetrizing:
    $$W^x = M_{yz} - M_{yz}^T, \qquad W^y = M_{zx} - M_{zx}^T, \qquad W^z = M_{xy} - M_{xy}^T$$
    Only **3 additional `_dot_ao_ao` calls** ($M_{yz}, M_{zx}, M_{xy}$) per grid block are required!
  - Unsort $W^x, W^y, W^z$ to original AO order, assemble the $2N_{\text{AO}} \times 2N_{\text{AO}}$ complex spin-orbital Hamiltonian:
    ```python
    h_sf = int1e_kin + int1e_nuc + dt_sf
    hcore = block_diag([h_sf, h_sf]).astype(cp.complex128)
    pauli = cp.asarray(lib.PauliMatrices)  # [3, 2, 2]
    h_so = cp.einsum('sxy,spq->xpyq', 1j * pauli, w_so).reshape(2 * nao, 2 * nao)
    hcore += h_so
    ```
  - Wire `.zora()` into `GHF` ([`gpu4pyscf/scf/ghf.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/scf/ghf.py)) and `GKS` ([`gpu4pyscf/dft/gks.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/dft/gks.py)), returning `ZORA_GSCF(mf)`.

---

## Phase 2: 2-Component `GHF` & `GKS` Analytical Nuclear Gradients

Spin-orbit geometry optimization (`geomeTRIC` / `ASE`) requires analytical nuclear gradients for 2-component `GHF` and `GKS` (both direct 4-center and density-fitted `DF-GHF` / `DF-GKS`).

### 2.1 Baseline Direct `GHF` Nuclear Gradient (`gpu4pyscf/grad/ghf.py`)

Follow the exact derivation in [`docs/ghf-gradient-design.md`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/docs/ghf-gradient-design.md):
- Given the converged complex spin-orbital density matrix $\mathbf{D}$ (`[2*nao, 2*nao]`, Hermitian $\mathbf{D}^\dagger = \mathbf{D}$):
  $$\mathbf{D} = \begin{pmatrix} \mathbf{D}_{\alpha\alpha} & \mathbf{D}_{\alpha\beta} \\ \mathbf{D}_{\beta\alpha} & \mathbf{D}_{\beta\beta} \end{pmatrix}, \qquad \mathbf{D}_{\text{tot}} = \operatorname{Re}(\mathbf{D}_{\alpha\alpha} + \mathbf{D}_{\beta\beta})$$
  Note that because $\mathbf{D}_{\alpha\alpha}$ and $\mathbf{D}_{\beta\beta}$ are Hermitian, their real parts are symmetric ($\operatorname{Re}\mathbf{D}_{\sigma\sigma}^T = \operatorname{Re}\mathbf{D}_{\sigma\sigma}$) and their imaginary parts are antisymmetric ($\operatorname{Im}\mathbf{D}_{\sigma\sigma}^T = -\operatorname{Im}\mathbf{D}_{\sigma\sigma}$). Similarly, $\mathbf{D}_{\beta\alpha} = \mathbf{D}_{\alpha\beta}^\dagger \implies \operatorname{Re}\mathbf{D}_{\beta\alpha} = (\operatorname{Re}\mathbf{D}_{\alpha\beta})^T$ and $\operatorname{Im}\mathbf{D}_{\beta\alpha} = -(\operatorname{Im}\mathbf{D}_{\alpha\beta})^T$.
- **1-Electron + Overlap Pulay Terms:**
  - `make_rdm1e(mo_energy, mo_coeff, mo_occ)`: $\mathbf{D}_E = (\mathbf{C}_{\text{occ}} \cdot \operatorname{diag}(\boldsymbol{\varepsilon}_{\text{occ}})) \mathbf{C}_{\text{occ}}^\dagger$ (`[2*nao, 2*nao]`).
  - Overlap Pulay force uses $\mathbf{D}_{E,\text{tot}} = \operatorname{Re}(\mathbf{D}_{E,\alpha\alpha} + \mathbf{D}_{E,\beta\beta})$ contracted with `get_ovlp(mol)` derivative (identical to RHF!).
  - Spin-free `hcore` force (`int1e_ipkin + int1e_ipnuc` + scalar ECP `get_grad_hcore` if `mol.has_ecp()`) contracts against $\mathbf{D}_{\text{tot}}$.
  - Spin-dependent `hcore` force (ZORA-SO or SO-ECP) contracts against the full complex $\mathbf{D}$ (see Phase 3).
- **2-Electron Direct JK Derivative (`jk_energy_per_atom`):**
  - From [`docs/ghf-gradient-design.md` §2.1](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/docs/ghf-gradient-design.md#L103-L104):
    $$E_{\text{2e}} = \tfrac{1}{2}\operatorname{Tr}[\mathbf{D}_{\text{tot}}\mathbf{J}(\mathbf{D}_{\text{tot}})] - \tfrac{1}{2}\operatorname{Tr}[\mathbf{D}_{\alpha\alpha}\mathbf{K}(\mathbf{D}_{\alpha\alpha})] - \tfrac{1}{2}\operatorname{Tr}[\mathbf{D}_{\beta\beta}\mathbf{K}(\mathbf{D}_{\beta\beta})] - \operatorname{Tr}[\mathbf{D}_{\alpha\beta}\mathbf{K}(\mathbf{D}_{\beta\alpha})]$$
  - Expanding each complex block $\mathbf{D}_{ss'} = \mathbf{A}_{ss'} + i\mathbf{B}_{ss'}$ against the real 4-center ERI exchange operator $(pr|qs)$:
    - Since $(pr|qs)$ is symmetric under $(p\leftrightarrow q, r\leftrightarrow s)$, for any pair of real matrices $(\mathbf{X}, \mathbf{Y})$, $\operatorname{Tr}[\mathbf{X}^T \mathbf{K}(\mathbf{Y})]$ is real.
    - Specifically, because $\mathbf{D}_{ss'}^\dagger = \mathbf{D}_{s's}$:
      $$\operatorname{Tr}[\mathbf{D}_{\alpha\alpha}\mathbf{K}(\mathbf{D}_{\alpha\alpha})] = \sum_{pqrs} (pr|qs)\left[ A_{\alpha\alpha,pq} A_{\alpha\alpha,qp} - B_{\alpha\alpha,pq} B_{\alpha\alpha,qp} \right] = \sum_{pqrs} (pr|qs)\left[ A_{\alpha\alpha,pq} A_{\alpha\alpha,pq} + B_{\alpha\alpha,pq} B_{\alpha\alpha,pq} \right]$$
      (using $A_{\alpha\alpha}^T = A_{\alpha\alpha}$ and $B_{\alpha\alpha}^T = -B_{\alpha\alpha}$!), and for the off-diagonal block $\mathbf{D}_{\beta\alpha} = \mathbf{D}_{\alpha\beta}^\dagger = \mathbf{A}_{\alpha\beta}^T - i\mathbf{B}_{\alpha\beta}^T$:
      $$\operatorname{Tr}[\mathbf{D}_{\alpha\beta}\mathbf{K}(\mathbf{D}_{\beta\alpha})] = \sum_{pqrs} (pr|qs)\left[ A_{\alpha\beta,pq} A_{\alpha\beta,pq} + B_{\alpha\beta,pq} B_{\alpha\beta,pq} \right]$$
    - **Crucial simplification:** Because $\mathbf{D}$ is Hermitian ($D_{s'q, sp} = D_{sp, s'q}^*$), the exact exchange energy is:
      $$E_K = -\frac{1}{2}\sum_{s,s'\in\{\alpha,\beta\}} \sum_{pqrs} (pr|qs) D_{sp, s'q} D_{s'q, sp} = -\frac{1}{2}\sum_{s,s'} \sum_{pqrs} (pr|qs) \left[ (\operatorname{Re} D_{sp, s'r})(\operatorname{Re} D_{sp, s's}) + (\operatorname{Im} D_{sp, s'r})(\operatorname{Im} D_{sp, s's}) \right]$$
      Wait—be careful with the indices on $(pr|qs)$! Let us write the index contraction explicitly so there is zero ambiguity:
      In `gpu4pyscf/scf/ghf.py:_get_jk` (lines 78–89):
      `vk[s, s'][p, q] = sum_{r,t} (pr|qt) * dm[s, s'][r, t]` (standard PySCF convention).
      Then in `hf.energy_elec`:
      `e_coul = 0.5 * einsum('ij,ji->', vhf, dm).real`
      For the exchange part:
      $$E_K = -\frac{1}{2} \operatorname{Re} \sum_{s,s'} \sum_{p,q} (\mathbf{K}(\mathbf{D}_{ss'}))_{pq} (\mathbf{D}_{s's})_{qp} = -\frac{1}{2} \operatorname{Re} \sum_{s,s'} \sum_{p,q,r,t} (pr|qt) D_{ss',rt} D_{s's,qp}$$
      Using $D_{s's,qp} = D_{ss',pq}^*$, let $D_{ss',pq} = A_{ss',pq} + i B_{ss',pq}$:
      $$\operatorname{Re}\!\left(D_{ss',rt} D_{ss',pq}^*\right) = A_{ss',rt} A_{ss',pq} + B_{ss',rt} B_{ss',pq}$$
      Therefore, for **every** spin block $(s, s') \in \{(\alpha,\alpha), (\beta,\beta), (\alpha,\beta), (\beta,\alpha)\}$, the exchange derivative is a **self-paired (`bra == ket`) contraction** of $A_{ss'}$ with $A_{ss'}$ (or $A_{ss'}^T$ depending on `RYS_per_atom_jk_ip1`'s transpose convention) and $B_{ss'}$ with $B_{ss'}$!
      - **Mandatory verification step in `grad/ghf.py`:** Before wiring into production, verify `RYS_per_atom_jk_ip1` / `_jk_energies_per_atom` normalization and transpose order on a 2-atom test case with complex non-symmetric $\mathbf{D}_{\alpha\beta}$ against explicit `mol.intor('int2e_ip1')` `einsum` on CPU!

### 2.2 Density-Fitted `DF-GHF` Nuclear Gradient (`gpu4pyscf/df/grad/ghf.py`)

For 50–210 atom actinide complexes, `mf.density_fit()` is used. Implement `gpu4pyscf/df/grad/ghf.py` mirroring [`gpu4pyscf/df/grad/uhf.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/df/grad/uhf.py):
- **Coulomb ($J$) DF gradient:** Calls `_j_energy_per_atom(int3c2e_opt, D_tot, hermi=1, auxbasis_response=True)` directly on $\mathbf{D}_{\text{tot}} = \operatorname{Re}(\mathbf{D}_{\alpha\alpha} + \mathbf{D}_{\beta\beta})$ — zero changes needed to `_j_energy_per_atom`!
- **Exchange ($K$) DF gradient:**
  - In `df/grad/rhf.py:_jk_energy_per_atom`, $K$ uses a low-rank factorization $\mathbf{D} = \mathbf{L}\mathbf{R}^T$ (`dm_factor_l`, `dm_factor_r` of shape `[nao, nocc]`).
  - For `GHF`, $\mathbf{D}_{ss'} = \mathbf{C}_{s,\text{occ}} \mathbf{C}_{s',\text{occ}}^\dagger$ where $\mathbf{C}_{s,\text{occ}} = \mathbf{C}_{s,\text{occ}}^R + i\mathbf{C}_{s,\text{occ}}^I$ has shape `[nao, nocc]`.
  - Expanding $\operatorname{Re}(\mathbf{C}_{s,\text{occ}} \mathbf{C}_{s',\text{occ}}^\dagger \otimes \mathbf{C}_{s',\text{occ}} \mathbf{C}_{s,\text{occ}}^\dagger)$ into real factors of width $2n_{\text{occ}}$:
    $$\mathbf{L}_s = \begin{bmatrix} \mathbf{C}_{\alpha,\text{occ}}^R & \mathbf{C}_{\alpha,\text{occ}}^I \end{bmatrix}, \qquad \mathbf{L}_\beta = \begin{bmatrix} \mathbf{C}_{\beta,\text{occ}}^R & \mathbf{C}_{\beta,\text{occ}}^I \end{bmatrix}$$
    allows `df/grad/ghf.py` to reuse the existing real `int3c2e_ip1` and `int2c2e_ip1_per_atom` CUDA kernels in `df/grad/rhf.py` without writing any new 3-center CUDA kernels!

### 2.3 Multi-Collinear `GKS` & `DF-GKS` Nuclear Gradients (`gpu4pyscf/grad/gks.py`, `gpu4pyscf/df/grad/gks.py`)

Implement `gpu4pyscf/grad/gks.py` (and `gpu4pyscf/df/grad/gks.py`) mirroring `grad/uks.py`:
- In [`gpu4pyscf/dft/numint2c.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/dft/numint2c.py), add `_gks_mcol_vxc_grad(ni, mol, grids, xc_code, dms, max_memory=2000)`:
  1. First pass over grid blocks (`ao_deriv = 0` for LDA, `1` for GGA/mGGA): evaluate `rho_tot` (`[4, ngrids]` for LDA, `[4, 4, ngrids]` for GGA, `[4, 5, ngrids]` for mGGA) and call `eval_xc(xc_code, rho_tot, deriv=1)` via `mcfun_gpu.eval_xc_eff` to obtain `exc` and `vxc` (`[4, ..., ngrids]` corresponding to $(v_\rho, v_{mx}, v_{my}, v_{mz})$).
  2. Second pass over grid blocks with `ao_deriv + 1` (`1` for LDA, `2` for GGA/mGGA):
     - Form the 4 spin-component gradient-weighted potentials $w_{\alpha\alpha} = w(v_\rho + v_{mz})$, $w_{\beta\beta} = w(v_\rho - v_{mz})$, $w_{\beta\alpha} = w(v_{mx} + i v_{my})$, $w_{\alpha\beta} = w(v_{mx} - i v_{my})$.
     - Contract against $\nabla_\mu \chi_\mu(\mathbf{r})$ and the 4 blocks of the density matrix ($\operatorname{Re}\mathbf{D}_{\alpha\alpha}, \operatorname{Re}\mathbf{D}_{\beta\beta}, \operatorname{Re}\mathbf{D}_{\alpha\beta}, \operatorname{Im}\mathbf{D}_{\alpha\beta}$) using `GDFT_make_dR_dao_w` / `_dot_ao_dm` and accumulate per-atom forces via AO-to-atom slices (`mol.aoslice_by_atom()`).
  3. Include `grid_response` (Becke weight derivative + quadrature point shift) when `ks_grad.grid_response = True`.
- Wire `GKS.nuc_grad_method` / `GKS.Gradients` in [`gpu4pyscf/dft/gks.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/dft/gks.py#L161) and `GHF.nuc_grad_method` / `GHF.Gradients` in [`gpu4pyscf/scf/ghf.py`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/scf/ghf.py).

---

## Phase 3: Spin-Orbit 1-Electron Analytical Nuclear Gradients

With `grad/ghf.py` and `grad/gks.py` in place, plug in the analytical nuclear derivatives of the two relativistic 1e Hamiltonians: **ZORA (Scalar & Spin-Orbit)** and **SO-ECP**.

### 3.1 Scalar & Spin-Orbit ZORA Analytical Nuclear Gradients (`gpu4pyscf/zora/grad.py`)

For a converged 1c (`RHF`/`UHF`/`RKS`/`UKS`) or 2c (`GHF`/`GKS`) ZORA wavefunction with density matrix $\mathbf{D}$:
- Define the spin-free real symmetric density $\mathbf{D}_{\text{sf}} = \mathbf{D}$ (for RHF/RKS), $\mathbf{D}_\alpha + \mathbf{D}_\beta$ (for UHF/UKS), or $\operatorname{Re}(\mathbf{D}_{\alpha\alpha} + \mathbf{D}_{\beta\beta})$ (for GHF/GKS).
- For 2c Spin-Orbit ZORA, also define the 3 real antisymmetric spin-cross densities $\mathbf{D}_{\text{SO}}^a$ ($a \in \{x,y,z\}$) such that:
  $$E_{\text{SO-ZORA}} = \operatorname{Re}\operatorname{Tr}\!\left[\mathbf{D}\,\mathbf{H}^{\text{SO-ZORA}}\right] = \sum_{a \in \{x,y,z\}} \sum_{\mu,\nu} D_{\text{SO},\mu\nu}^a\,W^a_{\mu\nu}$$
  Specifically, from $H^{\text{SO-ZORA}} = i(\sigma_x W^x + \sigma_y W^y + \sigma_z W^z)$ and $W^a_{\mu\nu} = -W^a_{\nu\mu}$:
  $$\begin{aligned}
  D_{\text{SO}}^x &= -\operatorname{Im}(\mathbf{D}_{\alpha\beta} + \mathbf{D}_{\beta\alpha}) = -\operatorname{Im}(\mathbf{D}_{\alpha\beta} - \mathbf{D}_{\alpha\beta}^T) \\
  D_{\text{SO}}^y &= -\operatorname{Re}(\mathbf{D}_{\alpha\beta} - \mathbf{D}_{\beta\alpha}) = -\operatorname{Re}(\mathbf{D}_{\alpha\beta} - \mathbf{D}_{\alpha\beta}^T) \\
  D_{\text{SO}}^z &= -\operatorname{Im}(\mathbf{D}_{\alpha\alpha} - \mathbf{D}_{\beta\beta})
  \end{aligned}$$
  *(Verify signs against `einsum('ij,ji->', D, H_so).real` in a 3-line unit test before writing the gradient loop!)*

Then the ZORA correction energy is a single grid functional:
$$\Delta E_{\text{ZORA}} = \int w_g\,\Delta\kappa(\mathbf{r}_g)\,\mathcal{E}_{\text{ZORA}}(\mathbf{r}_g)\,d\mathbf{r}$$
where the pointwise ZORA energy density on grid point $g$ is:
$$\mathcal{E}_{\text{ZORA}}(\mathbf{r}_g) = \underbrace{\sum_{\mu,\nu} D_{\text{sf},\mu\nu}\,\nabla\chi_\mu(\mathbf{r}_g)\cdot\nabla\chi_\nu(\mathbf{r}_g)}_{\mathcal{E}_{\text{sf}}(\mathbf{r}_g)} + \underbrace{\sum_{a\in\{x,y,z\}} \sum_{\mu,\nu} D_{\text{SO},\mu\nu}^a \left(\nabla\chi_\mu(\mathbf{r}_g) \times \nabla\chi_\nu(\mathbf{r}_g)\right)_a}_{\mathcal{E}_{\text{SO}}(\mathbf{r}_g)}$$

Differentiating $\Delta E_{\text{ZORA}}$ with respect to nuclear position $\mathbf{R}_A$ yields **three terms**, evaluated in a single `ni.block_loop(_sorted_mol, grids, nao, ao_deriv=2)` pass:

1. **Term 1 — AO Basis Derivative ($\mu \in \text{atom } A$, holding $w_g \Delta\kappa(\mathbf{r}_g)$ fixed):**
   - Since $\frac{\partial}{\partial \mathbf{R}_A}\nabla\chi_\mu(\mathbf{r}-\mathbf{R}_A) = -\nabla\nabla\chi_\mu(\mathbf{r}-\mathbf{R}_A)$, use the 6 second-derivative AO components `ao[4:10]` (`xx, xy, xz, yy, yz, zz`):
     - For Scalar ZORA:
       $$\mathbf{F}_{A,\text{AO}}^{\text{sf}} = -2 \sum_{\mu \in A} \sum_\nu D_{\text{sf},\mu\nu} \int w_g\,\Delta\kappa(\mathbf{r}_g) \left(\nabla\nabla\chi_\mu(\mathbf{r}_g)\right) \cdot \nabla\chi_\nu(\mathbf{r}_g)\,d\mathbf{r}$$
     - For Spin-Orbit ZORA:
       $$\mathbf{F}_{A,\text{AO}}^{\text{SO}} = -2 \sum_{a \in \{x,y,z\}} \sum_{\mu \in A} \sum_\nu D_{\text{SO},\mu\nu}^a \int w_g\,\Delta\kappa(\mathbf{r}_g) \left(\nabla(\nabla\chi_\mu(\mathbf{r}_g)) \times \nabla\chi_\nu(\mathbf{r}_g)\right)_a d\mathbf{r}$$
2. **Term 2 — Model Atomic Potential (`MAPA`) Derivative (holding AOs and grid weights fixed):**
   - Since $\frac{\partial \Delta\kappa(\mathbf{r}_g)}{\partial V_{\text{MAPA}}} = \frac{2c^2}{\left(2c^2 - V_{\text{MAPA}}(\mathbf{r}_g)\right)^2} = \frac{2\kappa(\mathbf{r}_g)^2}{c^2}$ and $\frac{\partial V_{\text{MAPA}}(\mathbf{r}_g)}{\partial \mathbf{R}_A} = -\frac{1}{r_{Ag}}\frac{dV_A^{\text{atom}}(r_{Ag})}{dr_{Ag}} (\mathbf{r}_g - \mathbf{R}_A)$:
     $$\mathbf{F}_{A,\text{MAPA}}^{\text{ZORA}} = -\sum_{g} w_g\,\mathcal{E}_{\text{ZORA}}(\mathbf{r}_g)\,\frac{2\kappa(\mathbf{r}_g)^2}{c^2}\,\frac{1}{r_{Ag}}\frac{dV_A^{\text{atom}}(r_{Ag})}{dr_{Ag}} (\mathbf{r}_g - \mathbf{R}_A)$$
   - Plus the **host-atom grid-translation term**: because grid points $g \in \text{atom } B$ move rigidly with nucleus $B$ ($\mathbf{r}_g = \mathbf{R}_B + \mathbf{u}_g$), differentiating $V_{\text{MAPA}}(\mathbf{r}_g)$ with respect to $\mathbf{R}_B$ adds the equal-and-opposite sum over $A \ne B$ onto host atom $B$ (guaranteeing exact translational invariance $\sum_A \mathbf{F}_A = \mathbf{0}$ even without Becke weight derivatives!).
3. **Term 3 — Becke Grid Weight Response (`if grad_obj.grid_response`):**
   - Contract $w_g\,\Delta\kappa(\mathbf{r}_g)\,\mathcal{E}_{\text{ZORA}}(\mathbf{r}_g)$ with `gen_grid` Becke weight derivatives, identical to `rks_grad.get_exc_full_response`.

---

### 3.2 Spin-Orbit ECP (`SO-ECP`) CUDA Nuclear Gradient Kernel (`gpu4pyscf/lib/ecp/ecp_so_ip.cu`)

For the fast small-core ECP + SO-ECP path (`crenbl` / `stuttgart-rsc` with SO blocks), implement the nuclear derivative of `get_ecp_so(mol)`:

1. **Mathematical Structure:**
   - Recall from [`gpu4pyscf/lib/ecp/ecp_so.cu`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/lib/ecp/ecp_so.cu) that `ECP_so_cart` computes:
     $$V^{\text{SO}}_{a,\mu\nu} = \langle \chi_\mu | l_a \Delta U^{\text{SO}}_l(r_C) | \chi_\nu \rangle, \qquad a \in \{x, y, z\}$$
     by applying `transform_omega_lop(omegaj_a, omegaj, omegaj_rows, LC, a)` to `omegaj` and running the exact same angular contraction as scalar `type2_cart`.
   - Differentiating the bra AO $\langle \nabla_\mu \chi_\mu | l_a \Delta U^{\text{SO}}_l(r_C) | \chi_\nu \rangle$ (`ip1`, 3 gradient directions $x, y, z \times 3$ SO components $l_x, l_y, l_z = 9$ components per ECP atom batch) uses the **exact same angular-momentum shift identity** as [`gpu4pyscf/lib/ecp/ecp_type2_ip.cu`](file:///global/homes/n/najoyner/PyECP/lbl_pyscf_v2/gpu4pyscf/lib/ecp/ecp_type2_ip.cu):
     - Shift bra angular momentum up to $L_I + 1$ with radial table `radi_1` ($\times (-2\alpha_i)$) $\to$ apply `_li_down` into the 3 gradient components $(g_x, g_y, g_z)$.
     - If $L_I > 0$, shift bra angular momentum down to $L_I - 1$ with radial table `radi_0` $\to$ apply `_li_up` into $(g_x, g_y, g_z)$.
     - Do this inside the `for (int a = 0; a < 3; a++)` loop over the 3 SO components (where `omegaj_a` is already transformed by `L^a`)!
2. **Files to Create / Update:**
   - **`gpu4pyscf/lib/ecp/ecp_so_ip.cu` *(New file)*:**
     - Implement `so_cart_ip1_general` (and templated `so_cart_ip1<LI, LJ, LC>` for `LI, LJ <= 2, 1 <= LC <= 3`), writing to `gctr` of layout `[n_ecp_batch, 3_grad, 3_so, nao, nao]`.
   - **`gpu4pyscf/lib/ecp/nr_ecp_driver.cu`:**
     - `#include "ecp_so_ip.cu"` and export `extern "C" int ECP_so_ip_cart(...)`.
   - **`gpu4pyscf/gto/ecp.py`:**
     - Add `loop_ecp_so_ip(mol, batch_atoms=None)` (reusing the Tier-1/Tier-2 cached SO task lists from `_get_ecp_cache(mol)`!) that yields `(ecp_atom_ids, buf_sph)` of shape `[len(batch), 3, 3, nao, nao]`.
     - Add `get_grad_hcore_so(mol, dm)`:
       - Extracts the 3 real antisymmetric spin-cross densities $D_{\text{SO}}^a$ ($a \in \{x,y,z\}$) from the $2N_{\text{AO}}\times 2N_{\text{AO}}$ GHF/GKS density matrix $\mathbf{D}$:
         ```python
         # Since get_soc_1e(mol) = einsum('sxy,spq->xpyq', -1j * 0.5 * Pauli, get_ecp_so(mol))
         ```
       - Contracts `buf_sph` (`[n_batch, 3_grad, 3_so, nao, nao]`) against $D_{\text{SO}}$ in a single pass, accumulating both the **AO-bra center forces** (`aoslice_by_atom`) and, by translational invariance ($\nabla_C V_C^{\text{SO}} = -\nabla_{\text{bra}} V_C^{\text{SO}} - \nabla_{\text{ket}} V_C^{\text{SO}}$), the **ECP-center forces** on `ecp_atom_ids`—mirroring `get_grad_hcore` in `gpu4pyscf/grad/rhf.py`!

---

## Phase 4: Implementation Sequence & Verification Gates

Execute and commit in the following strict sequence, running the verification gate on a Perlmutter A100 GPU node (`srun -n 1 --gpus-per-task=1`) after each step:

| Step | Deliverables | Verification Gate (Pass Criterion) |
| :--- | :--- | :--- |
| **Step 1**<br>*Phase 0 Fixes* | - `gpu4pyscf/solvent/pcm.py` ($f$-block VDW fallback to UFF radii + GHF/GKS `.PCM()` wiring)<br>- `benchmarks/inorganic_benchmark/systems_lanl.py` (full 30-element `F_BLOCK`) | `pytest gpu4pyscf/solvent/tests/` passes; `Gd`/`Cm`/`Am` PCM cavity builds with physical radii ($\neq 1.999999\text{ Å}$); `GHF(mol).PCM().kernel()` matches `RHF(mol).PCM().kernel()` to `< 1e-9 Ha` on closed-shell $\text{H}_2\text{O}$. |
| **Step 2**<br>*Phase 1: ZORA Energy (`gpu4pyscf/zora/`)* | - `gpu4pyscf/zora/mapa.py`<br>- `gpu4pyscf/zora/sfzora.py` (`.sfzora()` on RHF/UHF/RKS/UKS)<br>- `gpu4pyscf/zora/zora.py` (`.zora()` on GHF/GKS)<br>- `gpu4pyscf/zora/tests/test_zora.py` | 1. **1-electron bare-nucleus ZORA check:** On $\text{U}^{91+}$ (`point_nuc`), `sfzora` $1s/2s$ energies match analytical 1e ZORA formula.<br>2. **Hermiticity & Limit check:** As $c \to 10^4\,c$, `sfzora` and `zora` reproduce non-relativistic `RKS`/`UKS`/`GKS` to `< 1e-10 Ha`.<br>3. **Actinide Spin-Orbit Splitting:** On $\text{UO}_2^{2+}$ and $\text{Pu}^{3+}$ (`sarc-dkh2`), `GKS(mol, xc='pbe0').zora()` converges cleanly, preserves Kramer's degeneracy, and reproduces the $5f_{5/2}\text{--}5f_{7/2}$ spin-orbit splitting ($\sim 0.8\text{--}1.1\text{ eV}$). |
| **Step 3**<br>*Phase 2: `GHF` & `GKS` Gradients (No SOC)* | - `gpu4pyscf/grad/ghf.py` & `gpu4pyscf/df/grad/ghf.py`<br>- `gpu4pyscf/grad/gks.py` & `gpu4pyscf/df/grad/gks.py`<br>- `gpu4pyscf/dft/numint2c.py` (multi-collinear XC grad)<br>- `gpu4pyscf/grad/tests/test_ghf_gks_grad.py` | 1. **Collinear reduction:** Closed-shell `GHF`/`GKS` and `DF-GHF`/`DF-GKS` gradients match `RHF`/`RKS` gradients to `< 1e-9 Ha/Bohr`.<br>2. **Non-collinear complex DM check:** On a frustrated/non-collinear spin state with $\operatorname{Im}\mathbf{D}_{\alpha\beta} \ne 0$, analytic `GHF`, `DF-GHF`, `GKS` (LDA/GGA/mGGA/hybrid), and `DF-GKS` gradients match 5-point central finite differences ($\pm 10^{-4}\text{ Bohr}$) to `< 1e-6 Ha/Bohr`. |
| **Step 4**<br>*Phase 3.1: ZORA Gradients (1c & 2c)* | - `gpu4pyscf/zora/grad.py`<br>- Wire `.Gradients()` on `SFZORA_SCF` and `ZORA_GSCF`<br>- Add gradient tests to `gpu4pyscf/zora/tests/test_zora.py` | 1. **1c Scalar ZORA Gradient:** Analytic gradient of `UKS(mol, xc='pbe0').sfzora()` on $\text{UO}_2^{2+}$ and $\text{EuCl}_3$ matches 5-point central finite differences to `< 1e-6 Ha/Bohr` and translational invariance $\|\sum_A \mathbf{F}_A\| < 1e-10$.<br>2. **2c Spin-Orbit ZORA Gradient:** Analytic gradient of `GKS(mol, xc='pbe0').zora()` on $\text{PbO}$ and $\text{UO}_2^{2+}$ matches 5-point central finite differences to `< 1e-6 Ha/Bohr`. |
| **Step 5**<br>*Phase 3.2: SO-ECP CUDA Gradients* | - `gpu4pyscf/lib/ecp/ecp_so_ip.cu`<br>- `gpu4pyscf/lib/ecp/nr_ecp_driver.cu` (`ECP_so_ip_cart`)<br>- `gpu4pyscf/gto/ecp.py` (`loop_ecp_so_ip`, `get_grad_hcore_so`)<br>- `gpu4pyscf/gto/tests/test_ecp_so_grad.py` | 1. **Integral-level FD check:** `loop_ecp_so_ip` on $\text{PbO}$ and $\text{UO}_2^{2+}$ (`crenbl` SO-ECP, $s..g$ basis) matches 5-point finite difference of `get_ecp_so(mol)` to `< 1e-8 Ha/Bohr`.<br>2. **End-to-end SCF+SO-ECP Gradient & `geomeTRIC` Opt:** `GKS(mol, xc='pbe0', with_soc=True).density_fit().Gradients().kernel()` matches total-energy finite differences to `< 1e-6 Ha/Bohr` and completes a 5-step `geomeTRIC` optimization on $\text{UO}_2\text{Cl}_4^{2-}$. |
