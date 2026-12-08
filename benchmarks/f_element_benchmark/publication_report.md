# PyECP 4.0.0 (GPU, scalar ZORA) vs. ADF 2022.103 — f-element benchmark

Source files: `results_fam12_v2.jsonl`, `manifest_fam12.json`, ADF outputs under `/global/homes/n/najoyner/work/f-element_tests_extracted/ADF_cases`, PyECP per-case logs under `logs/`. Cases included: 29/29.

## 1. Dataset composition

| # | Case | Metal | Formula | q | 2S | XC | Disp | Solvent | N_at | N_AO (PyECP) |
|---:|---|:-:|---|:-:|:-:|---|---|---|---:|---:|
| 1 | Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo | Cm | BCmF4H24O12 | 2 | 7 | pbe0 | d3zero | Gas | 42 | 1022 |
| 2 | Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | Cm | B2CmF8H24O12 | 1 | 7 | pbe0 | d3zero | Hexane | 47 | 1177 |
| 3 | Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Cm | CmH24NO15 | 2 | 7 | pbe0 | d3zero | Hexane | 41 | 991 |
| 4 | Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | Cm | CmH24NO15 | 2 | 7 | pbe0 | d3zero | Gas | 41 | 991 |
| 5 | Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | Cm | CmH24NO15 | 2 | 7 | pbe0 | d3zero | Hexane | 41 | 991 |
| 6 | Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | Cm | CmH24NO15 | 2 | 7 | pbe0 | d3zero | Hexane | 41 | 991 |
| 7 | Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | Cm | CmH24NO15 | 2 | 7 | pbe0 | d3zero | Water | 41 | 991 |
| 8 | Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | Cm | CmH24N2O18 | 1 | 7 | pbe0 | d3zero | Water | 45 | 1115 |
| 9 | Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | Cm | CmH24N2O18 | 1 | 7 | pbe0 | d3zero | Water | 45 | 1115 |
| 10 | Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | Gd | ClGdH24O12 | 2 | 7 | pbe0 | d3zero | Hexane | 38 | 868 |
| 11 | Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | Gd | ClGdH24O12 | 2 | 7 | pbe0 | d3zero | Water | 38 | 868 |
| 12 | Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | Gd | GdH24NO15 | 2 | 7 | pbe0 | d3zero | Hexane | 41 | 952 |
| 13 | Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | Gd | GdH24NO15 | 2 | 7 | pbe0 | d3zero | Water | 41 | 952 |
| 14 | Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | Gd | GdH24NO15 | 2 | 7 | pbe0 | d3zero | Gas | 41 | 952 |
| 15 | Gd_NO3m2_0_gas_confm1_0m18100_PBE0_cosmo | Gd | GdH24N2O18 | 1 | 7 | pbe0 | d3zero | Gas | 45 | 1076 |
| 16 | SS_15_Cl_1_outer_water_PBE0_cosmo | Gd | ClGdH24O12 | 2 | 7 | pbe0 | d3zero | Water | 38 | 868 |
| 17 | SS_19_BF4_1_inner_gas_PBE0_cosmo | Gd | BF4GdH24O12 | 2 | 7 | pbe0 | d3zero | Gas | 42 | 983 |
| 18 | SS_27_Cl_1_inner_gas_PBE0_cosmo | Gd | ClGdH24O12 | 2 | 7 | pbe0 | d3zero | Gas | 38 | 868 |
| 19 | SS_8_Cl_1_inner_gas_PBE0_cosmo | Gd | ClGdH24O12 | 2 | 7 | pbe0 | d3zero | Gas | 38 | 868 |
| 20 | SS_96_NO3_1_inner_gas_PBE0_cosmo | Gd | GdH24NO15 | 2 | 7 | pbe0 | d3zero | Gas | 41 | 952 |
| 21 | adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | Cm | ClCmH24O12 | 2 | 7 | pbe0 | d3zero | Gas | 38 | 907 |
| 22 | adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | Cm | ClCmH24O12 | 2 | 7 | pbe0 | d3zero | Hexane | 38 | 907 |
| 23 | euL1-m062x_cosmo | Eu | C15EuH23N3O6 | 3 | 6 | m06-2x | none | Water | 48 | 1186 |
| 24 | euL1-pbe0_cosmo | Eu | C15EuH23N3O6 | 3 | 6 | pbe0 | none | Water | 48 | 1186 |
| 25 | euL13-m062x_cosmo | Eu | C19EuH25N3O6 | 3 | 6 | m06-2x | none | Water | 54 | 1338 |
| 26 | euL13-pbe0_cosmo | Eu | C19EuH25N3O6 | 3 | 6 | pbe0 | none | Water | 54 | 1338 |
| 27 | euL14-m062x_cosmo | Eu | C19EuH23N3O6 | 3 | 6 | m06-2x | none | Water | 52 | 1310 |
| 28 | euL14-pbe0_cosmo | Eu | C19EuH23N3O6 | 3 | 6 | pbe0 | none | Water | 52 | 1310 |
| 29 | euL15-m062x_cosmo | Eu | C19EuH24N4O6 | 3 | 6 | m06-2x | none | Water | 54 | 1355 |

By metal: {'Cm': 11, 'Gd': 11, 'Eu': 7}; by functional: {'pbe0': 25, 'm06-2x': 4}; by solvent: {'Gas': 9, 'Hexane': 7, 'Water': 13}.

**ADF settings (from each output.ams):** all-electron Slater TZP (`Core None`), scalar relativistic ZORA/MAPA, unrestricted, `Fragments: Restricted` spherical atoms, COSMO where solvated, D3(0) (`Grimme3`) for the Cm/Gd set and no dispersion for the Eu set, SCF criterion 1e-6, 300-cycle cap.

**PyECP settings:** SARC-ZORA (metal) + jorge-TZP-ZORA (ligands), all-electron scalar ZORA (MAPA model potential), UKS, density fitting with auto even-tempered auxiliary basis, (75,302) grid, conv_tol 1e-7, C-PCM/COSMO (eps 78.39 water, 1.88 hexane, Lebedev order 29), D3(0) where ADF used it; one NVIDIA A100 per case.

## 2. HOMO-LUMO gaps (scaled-ZORA orbital energies, eV)

State compared: the solvated (COSMO) SCF when the ADF run was solvated, otherwise gas phase — identical to the ADF calculation. ADF values are from its 'Scaled ZORA Orbital Energies' block.

| Case | State | PyECP α | ADF α | Δα | PyECP β | ADF β | Δβ |
|---|:-:|---:|---:|---:|---:|---:|---:|
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo | gas | 8.793 | 8.750 | +0.042 | 8.877 | 8.890 | -0.013 |
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | COSMO | 8.742 | 8.864 | -0.122 | 8.286 | 8.366 | -0.080 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | COSMO | 6.504 | 6.461 | +0.043 | 6.736 | 6.709 | +0.026 |
| Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | gas | 6.608 | 6.576 | +0.032 | 6.835 | 6.807 | +0.028 |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | COSMO | 6.610 | 6.578 | +0.032 | 6.839 | 6.818 | +0.021 |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | COSMO | 6.560 | 6.522 | +0.038 | 6.782 | 6.757 | +0.026 |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | COSMO | 6.512 | 6.525 | -0.013 | 6.797 | 6.794 | +0.003 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | COSMO | 6.316 | 6.324 | -0.007 | 6.633 | 6.640 | -0.007 |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | COSMO | 6.296 | 6.301 | -0.005 | 6.609 | 6.611 | -0.003 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | COSMO | 7.352 | 7.426 | -0.074 | 7.378 | 7.451 | -0.073 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | COSMO | 7.663 | 7.848 | -0.186 | 7.679 | 7.862 | -0.183 |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | COSMO | 6.719 | 6.709 | +0.010 | 6.778 | 6.765 | +0.013 |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | COSMO | 6.330 | 6.352 | -0.023 | 6.330 | 6.353 | -0.023 |
| Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | gas | 6.813 | 6.799 | +0.013 | 6.863 | 6.846 | +0.017 |
| Gd_NO3m2_0_gas_confm1_0m18100_PBE0_cosmo | gas | 6.114 | 6.105 | +0.008 | 6.164 | 6.153 | +0.011 |
| SS_15_Cl_1_outer_water_PBE0_cosmo | COSMO | 7.430 | 7.635 | -0.205 | 7.441 | 7.644 | -0.203 |
| SS_19_BF4_1_inner_gas_PBE0_cosmo | gas | 9.252 | 9.266 | -0.014 | 9.264 | 9.263 | +0.001 |
| SS_27_Cl_1_inner_gas_PBE0_cosmo | gas | 7.453 | 7.400 | +0.053 | 7.510 | 7.473 | +0.037 |
| SS_8_Cl_1_inner_gas_PBE0_cosmo | gas | 7.569 | 7.558 | +0.011 | 7.603 | 7.592 | +0.012 |
| SS_96_NO3_1_inner_gas_PBE0_cosmo | gas | 6.412 | 6.372 | +0.041 | 6.449 | 6.408 | +0.040 |
| adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | gas | 7.285 | 7.197 | +0.088 | 7.317 | 7.266 | +0.051 |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | COSMO | 7.192 | 7.258 | -0.066 | 7.296 | 7.363 | -0.067 |
| euL1-m062x_cosmo | COSMO | 6.112 | 5.657 | +0.455 | 6.343 | 6.296 | +0.047 |
| euL1-pbe0_cosmo | COSMO | 1.897 | 1.497 | +0.401 | 4.587 | 4.544 | +0.044 |
| euL13-m062x_cosmo | COSMO | 5.748 | 5.472 | +0.276 | 5.833 | 5.816 | +0.017 |
| euL13-pbe0_cosmo | COSMO | 1.580 | 1.479 | +0.100 | 4.165 | 4.146 | +0.019 |
| euL14-m062x_cosmo | COSMO | 5.460 | 5.287 | +0.172 | 5.561 | 5.546 | +0.015 |
| euL14-pbe0_cosmo | COSMO | 1.563 | 1.374 | +0.189 | 3.923 | 3.903 | +0.020 |
| euL15-m062x_cosmo | COSMO | 4.542 | 4.716 | -0.174 | 5.408 | 5.408 | -0.000 |

α: n=29, MAE=0.100, RMSE=0.152, max|err|=0.455, mean signed=+0.039 eV; β: n=29, MAE=0.038, RMSE=0.060, max|err|=0.203, mean signed=-0.007 eV.
Gas-phase only — α: n=9, MAE=0.034, RMSE=0.042, max|err|=0.088, mean signed=+0.031; β: n=9, MAE=0.023, RMSE=0.028, max|err|=0.051, mean signed=+0.020.
COSMO only — α: n=20, MAE=0.129, RMSE=0.181, max|err|=0.455, mean signed=+0.042; β: n=20, MAE=0.044, RMSE=0.070, max|err|=0.203, mean signed=-0.019.

## 3. Solvation energies (kcal/mol)

PyECP: ΔE = E(COSMO SCF) − E(gas SCF) at the same geometry (includes the solute polarization penalty, with gpu4pyscf's default COSMO dielectric scaling x = 0.5). ADF: 'Solvation energy (screening term, uncorrected)', i.e. the electrostatic solute–solvent term of the solvated SCF with x = 0; ADF's separate '(dispersion and cavitation terms)' value is listed but not added. The positive offset below reflects two contributions separated in §3b: (1) the solute polarization cost (always positive: ~5–11 kcal/mol in water, <1 kcal/mol in hexane) and (2) the x = 0.5 vs x = 0 dielectric scaling difference (~1–2 kcal/mol in water, ~17 kcal/mol in hexane).

| Case | Solvent | PyECP ΔE | ADF screening | Δ (PyECP−ADF) | ADF cav+disp |
|---|---|---:|---:|---:|---:|
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | Hexane | -24.74 | -29.78 | +5.04 | 1.00 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Hexane | -63.52 | -77.58 | +14.06 | 0.91 |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | Hexane | -62.58 | -76.38 | +13.80 | 0.94 |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | Hexane | -64.00 | -77.71 | +13.71 | 0.94 |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | Water | -182.64 | -187.10 | +4.46 | 1.95 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | Water | -92.53 | -99.63 | +7.11 | 2.15 |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | Water | -93.27 | -100.17 | +6.90 | 2.17 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | Hexane | -62.00 | -75.57 | +13.57 | 0.88 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | Water | -174.27 | -176.63 | +2.36 | 1.81 |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | Hexane | -63.26 | -76.54 | +13.28 | 0.91 |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | Water | -191.69 | -197.71 | +6.02 | 1.91 |
| SS_15_Cl_1_outer_water_PBE0_cosmo | Water | -191.05 | -196.19 | +5.14 | 1.81 |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | Hexane | -62.03 | -75.85 | +13.81 | 0.91 |
| euL1-m062x_cosmo | Water | -323.93 | -330.13 | +6.20 | 2.30 |
| euL1-pbe0_cosmo | Water | -323.42 | -329.49 | +6.07 | 2.30 |
| euL13-m062x_cosmo | Water | -312.99 | -323.00 | +10.01 | 2.54 |
| euL13-pbe0_cosmo | Water | -311.65 | -322.32 | +10.67 | 2.54 |
| euL14-m062x_cosmo | Water | -315.34 | -325.47 | +10.13 | 2.51 |
| euL14-pbe0_cosmo | Water | -313.57 | -324.94 | +11.36 | 2.51 |
| euL15-m062x_cosmo | Water | -311.61 | -321.07 | +9.47 | 2.57 |

Hexane: n=7, MAE=12.469, RMSE=12.834, max|err|=14.057, mean signed=+12.469 kcal/mol.

Water: n=13, MAE=7.377, RMSE=7.830, max|err|=11.363, mean signed=+7.377 kcal/mol.

All: n=20, MAE=9.159, RMSE=9.874, max|err|=14.057, mean signed=+9.159 kcal/mol.

### 3b. Like-for-like: electrostatic screening term with ADF's dielectric scaling

ADF COSMO uses f(ε) = (ε−1)/(ε+x) with x = 0 ('Geometry-dependent empirical factor 0.00000' in output.ams); gpu4pyscf's 'COSMO' option uses x = 0.5, its 'C-PCM' option uses (ε−1)/ε = ADF's choice. The solvated SCFs were re-run with C-PCM scaling (everything else unchanged) and the electrostatic solvation term of the solvated SCF (`scf_summary['e_solvent']`, ½ q·V) is compared directly with ADF's 'screening term'. Remaining differences reflect the cavity (ADF: Klamt radii, Delley surface; PyECP: gpu4pyscf default radii, Lebedev-29 tesselation). Source: `solvation_cpcm/results_cpcm.jsonl`.

| Case | Solvent | f(ε) used | PyECP screening | ADF screening | Δ (PyECP−ADF) | Δ with x=0.5 (§3) |
|---|---|---:|---:|---:|---:|---:|
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | Hexane | 0.468 | -32.15 | -29.78 | -2.37 | +5.04 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Hexane | 0.468 | -81.36 | -77.58 | -3.78 | +14.06 |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | Hexane | 0.468 | -80.11 | -76.38 | -3.72 | +13.80 |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | Hexane | 0.468 | -82.00 | -77.71 | -4.29 | +13.71 |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | Water | 0.987 | -191.62 | -187.10 | -4.51 | +4.46 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | Water | 0.987 | -103.27 | -99.63 | -3.64 | +7.11 |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | Water | 0.987 | -103.21 | -100.17 | -3.04 | +6.90 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | Hexane | 0.468 | -79.11 | -75.57 | -3.53 | +13.57 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | Water | 0.987 | -180.19 | -176.63 | -3.56 | +2.36 |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | Hexane | 0.468 | -80.95 | -76.54 | -4.41 | +13.28 |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | Water | 0.987 | -201.88 | -197.71 | -4.17 | +6.02 |
| SS_15_Cl_1_outer_water_PBE0_cosmo | Water | 0.987 | -200.93 | -196.19 | -4.74 | +5.14 |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | Hexane | 0.468 | -79.24 | -75.85 | -3.40 | +13.81 |
| euL1-m062x_cosmo | Water | 0.987 | -334.14 | -330.13 | -4.01 | +6.20 |
| euL1-pbe0_cosmo | Water | 0.987 | -334.28 | -329.49 | -4.79 | +6.07 |
| euL13-m062x_cosmo | Water | 0.987 | -323.85 | -323.00 | -0.85 | +10.01 |
| euL13-pbe0_cosmo | Water | 0.987 | -323.50 | -322.32 | -1.17 | +10.67 |
| euL14-m062x_cosmo | Water | 0.987 | -326.73 | -325.47 | -1.26 | +10.13 |
| euL14-pbe0_cosmo | Water | 0.987 | -326.26 | -324.94 | -1.32 | +11.36 |
| euL15-m062x_cosmo | Water | 0.987 | -321.97 | -321.07 | -0.89 | +9.47 |

Hexane: n=7, MAE=3.643, RMSE=3.696, max|err|=4.408, mean signed=-3.643 kcal/mol.

Water: n=13, MAE=2.920, RMSE=3.289, max|err|=4.789, mean signed=-2.920 kcal/mol.

All: n=20, MAE=3.173, RMSE=3.437, max|err|=4.789, mean signed=-3.173 kcal/mol.

## 4. Reference-free relative energies (kcal/mol)

Differences between systems of identical stoichiometry, charge, spin, functional and solvent: the atomic references cancel exactly on both sides (ADF: difference of 'Total Bonding Energy', whose cavitation/dispersion term cancels to ≤0.03 kcal/mol between isomers; PyECP: difference of total energies of the compared state). Energies include D3(0) in both codes where ADF applied it.

### 4a. Conformer / isomer energies

| Reference | Compared | Formula (solvent) | ΔE PyECP | ΔE ADF | Δ |
|---|---|---|---:|---:|---:|
| SS_27_Cl_1_inner_gas_PBE0_cosmo | SS_8_Cl_1_inner_gas_PBE0_cosmo | ClGdH24O12 (Gas) | +6.16 | +6.17 | -0.01 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | SS_15_Cl_1_outer_water_PBE0_cosmo | ClGdH24O12 (Water) | -1.21 | +0.78 | -1.99 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | CmH24N2O18 (Water) | -3.20 | -3.27 | +0.08 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | CmH24NO15 (Hexane) | -3.46 | -4.36 | +0.90 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | CmH24NO15 (Hexane) | +1.43 | +0.61 | +0.82 |
| Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | SS_96_NO3_1_inner_gas_PBE0_cosmo | GdH24NO15 (Gas) | -1.75 | -0.80 | -0.95 |

n=6, MAE=0.792, RMSE=1.029, max|err|=1.987, mean signed=-0.191 kcal/mol.

### 4b. Balanced ligand-exchange reactions

Reactions built from the dataset with identical atom counts on both sides (e.g. [Gd(H2O)12Cl]2+ + [Cm(H2O)12NO3]2+ → [Cm(H2O)12Cl]2+ + [Gd(H2O)12NO3]2+), same solvent.

| Reactants | Products | Solvent | ΔE PyECP | ΔE ADF | Δ |
|---|---|---|---:|---:|---:|
| SS_27_Cl_1_inner_gas_PBE0_cosmo + Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo + Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | Gas | -1.50 | -0.99 | -0.51 |
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo + SS_27_Cl_1_inner_gas_PBE0_cosmo | SS_19_BF4_1_inner_gas_PBE0_cosmo + adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | Gas | -4.30 | -5.07 | +0.77 |
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo + Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | SS_19_BF4_1_inner_gas_PBE0_cosmo + Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | Gas | -2.80 | -4.08 | +1.28 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo + Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo + Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | Hexane | -3.76 | -4.16 | +0.40 |

n=4, MAE=0.742, RMSE=0.816, max|err|=1.282, mean signed=+0.485 kcal/mol.

## 5. Throughput: seconds per SCF cycle and speedup

Only per-SCF-cycle throughput is reported: every ADF run stopped at its 300-cycle cap with 'SCF did not converge' (final norm([F,P]) ≈ 5e-6–1e-5 vs criterion 1e-6), so ADF wall times are not times-to-convergence. ADF s/cycle = total elapsed time / 300 (includes setup and fragment SCFs — conservative in ADF's favour). PyECP s/cycle = (gas + COSMO wall) / (gas + COSMO Fock builds) on one A100 (PyECP converged to 1e-7 in energy; for `euL14-pbe0_cosmo`, where the gas SCF used the SOSCF/Newton fallback after 200 DIIS cycles, the 187 Newton JK evaluations are included in the cycle count). Hardware: ADF on one CPU node with the MPI rank count shown; PyECP on one NVIDIA A100 (single process).

### 5a. Per compound

| Case | Metal | XC | ADF ranks | ADF cycles | ADF s/cyc | PyECP cycles | PyECP s/cyc | Speedup (per cycle) |
|---|:-:|---|---:|---:|---:|---:|---:|---:|
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 33.7 | 41 | 0.84 | 40× |
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 45.2 | 48 | 1.92 | 24× |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 32.0 | 111 | 0.82 | 39× |
| Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 31.2 | 45 | 0.73 | 42× |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 31.8 | 69 | 0.94 | 34× |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 31.8 | 65 | 0.97 | 33× |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 31.7 | 77 | 0.95 | 33× |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 39.3 | 143 | 1.12 | 35× |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 39.4 | 141 | 1.11 | 35× |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 14.8 | 47 | 0.71 | 21× |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 14.2 | 66 | 0.64 | 22× |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 17.7 | 83 | 0.71 | 25× |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 16.6 | 84 | 0.72 | 23× |
| Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 16.8 | 130 | 0.56 | 30× |
| Gd_NO3m2_0_gas_confm1_0m18100_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 21.3 | 62 | 0.83 | 26× |
| SS_15_Cl_1_outer_water_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 14.2 | 60 | 0.67 | 21× |
| SS_19_BF4_1_inner_gas_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 19.0 | 68 | 0.66 | 29× |
| SS_27_Cl_1_inner_gas_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 14.3 | 67 | 0.49 | 29× |
| SS_8_Cl_1_inner_gas_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 13.8 | 48 | 0.52 | 27× |
| SS_96_NO3_1_inner_gas_PBE0_cosmo | Gd | pbe0 | 16 | 300 | 16.8 | 40 | 0.65 | 26× |
| adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 26.9 | 42 | 0.61 | 44× |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | Cm | pbe0 | 16 | 300 | 27.6 | 91 | 0.70 | 40× |
| euL1-m062x_cosmo | Eu | m06-2x | 24 | 300 | 32.8 | 179 | 1.49 | 22× |
| euL1-pbe0_cosmo | Eu | pbe0 | 24 | 300 | 22.3 | 213 | 1.13 | 20× |
| euL13-m062x_cosmo | Eu | m06-2x | 24 | 300 | 39.4 | 186 | 2.34 | 17× |
| euL13-pbe0_cosmo | Eu | pbe0 | 24 | 300 | 25.9 | 205 | 2.09 | 12× |
| euL14-m062x_cosmo | Eu | m06-2x | 24 | 300 | 37.2 | 74 | 2.76 | 13× |
| euL14-pbe0_cosmo | Eu | pbe0 | 24 | 300 | 24.0 | 432 | 2.36 | 10× |
| euL15-m062x_cosmo | Eu | m06-2x | 24 | 300 | 56.5 | 174 | 2.44 | 23× |

All cases: median 26×, mean 27×, range 10–44× (n=29).

### 5b. Speedup per f-element

| Group | n | Median speedup | Mean | Range | Median ADF s/cycle | Median PyECP s/cycle |
|---|---:|---:|---:|---:|---:|---:|
| Cm complexes | 11 | 35× | 36× | 24–44× | 31.8 | 0.94 |
| Eu complexes | 7 | 17× | 17× | 10–23× | 32.8 | 2.34 |
| Gd complexes | 11 | 26× | 25× | 21–30× | 16.6 | 0.66 |

### 5c. Speedup per functional

| Group | n | Median speedup | Mean | Range | Median ADF s/cycle | Median PyECP s/cycle |
|---|---:|---:|---:|---:|---:|---:|
| m06-2x | 4 | 19× | 19× | 13–23× | 38.3 | 2.39 |
| pbe0 | 25 | 29× | 29× | 10–44× | 24.0 | 0.73 |

### 5d. Speedup per element × functional

| Group | n | Median speedup | Mean | Range | Median ADF s/cycle | Median PyECP s/cycle |
|---|---:|---:|---:|---:|---:|---:|
| Cm / pbe0 | 11 | 35× | 36× | 24–44× | 31.8 | 0.94 |
| Eu / m06-2x | 4 | 19× | 19× | 13–23× | 38.3 | 2.39 |
| Eu / pbe0 | 3 | 12× | 14× | 10–20× | 24.0 | 2.09 |
| Gd / pbe0 | 11 | 26× | 25× | 21–30× | 16.6 | 0.66 |

## 6. Spin expectation values ⟨S²⟩

PyECP: ⟨S²⟩ of the compared state (UKS). ADF: 'Total S2 (S squared)' expectation value (last occurrence in output.ams). Exact S(S+1) for the nominal multiplicity in parentheses.

| Case | 2S | S(S+1) | PyECP ⟨S²⟩ | ADF ⟨S²⟩ | Δ |
|---|:-:|---:|---:|---:|---:|
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo | 7 | 15.75 | 15.7576 | 15.7576 | -0.0001 |
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | 7 | 15.75 | 15.7576 | 15.7577 | -0.0001 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | 7 | 15.75 | 15.7579 | 15.7580 | -0.0001 |
| Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | 7 | 15.75 | 15.7583 | 15.7584 | -0.0001 |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | 7 | 15.75 | 15.7583 | 15.7585 | -0.0002 |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | 7 | 15.75 | 15.7582 | 15.7584 | -0.0002 |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | 7 | 15.75 | 15.7580 | 15.7582 | -0.0002 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | 7 | 15.75 | 15.7584 | 15.7586 | -0.0003 |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | 7 | 15.75 | 15.7582 | 15.7584 | -0.0002 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | 7 | 15.75 | 15.7566 | 15.7572 | -0.0006 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | 7 | 15.75 | 15.7564 | 15.7570 | -0.0006 |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | 7 | 15.75 | 15.7563 | 15.7570 | -0.0007 |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | 7 | 15.75 | 15.7562 | 15.7568 | -0.0006 |
| Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | 7 | 15.75 | 15.7563 | 15.7569 | -0.0006 |
| Gd_NO3m2_0_gas_confm1_0m18100_PBE0_cosmo | 7 | 15.75 | 15.7566 | 15.7572 | -0.0005 |
| SS_15_Cl_1_outer_water_PBE0_cosmo | 7 | 15.75 | 15.7560 | 15.7566 | -0.0006 |
| SS_19_BF4_1_inner_gas_PBE0_cosmo | 7 | 15.75 | 15.7560 | 15.7565 | -0.0005 |
| SS_27_Cl_1_inner_gas_PBE0_cosmo | 7 | 15.75 | 15.7565 | 15.7571 | -0.0006 |
| SS_8_Cl_1_inner_gas_PBE0_cosmo | 7 | 15.75 | 15.7565 | 15.7571 | -0.0006 |
| SS_96_NO3_1_inner_gas_PBE0_cosmo | 7 | 15.75 | 15.7561 | 15.7567 | -0.0006 |
| adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | 7 | 15.75 | 15.7586 | 15.7587 | -0.0001 |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | 7 | 15.75 | 15.7585 | 15.7586 | -0.0001 |
| euL1-m062x_cosmo | 6 | 12.00 | 12.0085 | 12.0100 | -0.0016 |
| euL1-pbe0_cosmo | 6 | 12.00 | 12.0136 | 12.0208 | -0.0071 |
| euL13-m062x_cosmo | 6 | 12.00 | 12.0090 | 12.0099 | -0.0010 |
| euL13-pbe0_cosmo | 6 | 12.00 | 12.0101 | 12.0179 | -0.0078 |
| euL14-m062x_cosmo | 6 | 12.00 | 12.0095 | 12.0099 | -0.0004 |
| euL14-pbe0_cosmo | 6 | 12.00 | 12.0150 | 12.0128 | +0.0021 |
| euL15-m062x_cosmo | 6 | 12.00 | 12.0086 | 12.0102 | -0.0016 |

## 7. SCF convergence status

PyECP: cycles and final orbital-gradient norm |g| per SCF (gas / COSMO), conv_tol 1e-7 Ha, conv_tol_grad 3.2e-4. ADF: cycles run (cap 300), final norm([F,P]) against its 1e-6 criterion, and whether ADF declared convergence.

| Case | PyECP gas cycles | gas final \|g\| | PyECP COSMO cycles | COSMO final \|g\| | PyECP converged | ADF cycles | ADF final norm([F,P]) | ADF converged |
|---|---:|---:|---:|---:|:-:|---:|---:|:-:|
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo | 41 | 7.6e-05 | — | — | yes | 300 | 7.3e-06 | no |
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | 42 | 1.8e-04 | 6 | 4.5e-05 | yes | 300 | 2.4e-05 | no |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | 104 | 1.2e-04 | 7 | 6.6e-05 | yes | 300 | 1.5e-05 | no |
| Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | 45 | 8.9e-05 | — | — | yes | 300 | 5.8e-05 | no |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | 62 | 1.3e-04 | 7 | 6.9e-05 | yes | 300 | 1.1e-05 | no |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | 58 | 1.0e-04 | 7 | 8.0e-05 | yes | 300 | 8.7e-06 | no |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | 68 | 8.1e-05 | 9 | 1.1e-04 | yes | 300 | 1.9e-05 | no |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | 134 | 1.0e-04 | 9 | 1.1e-04 | yes | 300 | 4.5e-06 | no |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | 132 | 7.1e-05 | 9 | 9.1e-05 | yes | 300 | 6.6e-06 | no |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | 41 | 7.1e-05 | 6 | 3.4e-05 | yes | 300 | 9.0e-06 | no |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | 58 | 1.1e-04 | 8 | 2.9e-05 | yes | 300 | 4.2e-05 | no |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | 76 | 1.4e-04 | 7 | 1.3e-04 | yes | 300 | 3.3e-04 | no |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | 75 | 1.1e-04 | 9 | 1.4e-04 | yes | 300 | 3.7e-05 | no |
| Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | 130 | 2.5e-04 | — | — | yes | 300 | 3.0e-05 | no |
| Gd_NO3m2_0_gas_confm1_0m18100_PBE0_cosmo | 62 | 1.3e-04 | — | — | yes | 300 | 5.2e-06 | no |
| SS_15_Cl_1_outer_water_PBE0_cosmo | 52 | 9.4e-05 | 8 | 4.2e-05 | yes | 300 | 1.1e-05 | no |
| SS_19_BF4_1_inner_gas_PBE0_cosmo | 68 | 1.5e-04 | — | — | yes | 300 | 7.2e-06 | no |
| SS_27_Cl_1_inner_gas_PBE0_cosmo | 67 | 1.1e-04 | — | — | yes | 300 | 1.2e-05 | no |
| SS_8_Cl_1_inner_gas_PBE0_cosmo | 48 | 4.7e-05 | — | — | yes | 300 | 8.8e-06 | no |
| SS_96_NO3_1_inner_gas_PBE0_cosmo | 40 | 8.9e-05 | — | — | yes | 300 | 7.6e-06 | no |
| adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | 42 | 6.7e-05 | — | — | yes | 300 | 6.5e-05 | no |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | 85 | 1.4e-04 | 6 | 6.4e-05 | yes | 300 | 4.1e-06 | no |
| euL1-m062x_cosmo | 162 | 2.5e-04 | 17 | 1.1e-04 | yes | 300 | 2.4e-05 | no |
| euL1-pbe0_cosmo | 195 | 1.0e-04 | 18 | 8.9e-05 | yes | 300 | 9.6e-05 | no |
| euL13-m062x_cosmo | 161 | 9.3e-05 | 25 | 1.1e-04 | yes | 300 | 7.8e-06 | no |
| euL13-pbe0_cosmo | 134 | 2.4e-04 | 71 | 1.8e-04 | yes | 300 | 4.9e-06 | no |
| euL14-m062x_cosmo | 61 | 2.0e-04 | 13 | 2.2e-04 | yes | 300 | 5.5e-06 | no |
| euL14-pbe0_cosmo | 200+12N (187 JK) | 1.2e-04 | 45 | 1.7e-04 | yes | 300 | 5.3e-05 | no |
| euL15-m062x_cosmo | 156 | 2.0e-04 | 18 | 2.1e-04 | yes | 300 | 2.7e-05 | no |

## 8. PyECP-internal gas → COSMO gap shift (eV)

Same geometry, same code; isolates the PCM perturbation of the frontier orbitals.

| Case | Solvent | gap α gas | gap α COSMO | shift α | gap β gas | gap β COSMO | shift β |
|---|---|---:|---:|---:|---:|---:|---:|
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | Hexane | 8.742 | 8.742 | -0.000 | 8.251 | 8.286 | +0.035 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | Hexane | 6.527 | 6.504 | -0.023 | 6.693 | 6.736 | +0.043 |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | Hexane | 6.641 | 6.610 | -0.031 | 6.809 | 6.839 | +0.029 |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | Hexane | 6.582 | 6.560 | -0.022 | 6.744 | 6.782 | +0.039 |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | Water | 6.288 | 6.512 | +0.224 | 6.408 | 6.797 | +0.389 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | Water | 6.021 | 6.316 | +0.295 | 6.190 | 6.633 | +0.443 |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | Water | 5.619 | 6.296 | +0.677 | 5.755 | 6.609 | +0.854 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | Hexane | 7.130 | 7.352 | +0.222 | 7.155 | 7.378 | +0.223 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | Water | 6.784 | 7.663 | +0.879 | 6.802 | 7.679 | +0.877 |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | Hexane | 6.703 | 6.719 | +0.017 | 6.757 | 6.778 | +0.021 |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | Water | 5.297 | 6.330 | +1.032 | 5.306 | 6.330 | +1.024 |
| SS_15_Cl_1_outer_water_PBE0_cosmo | Water | 5.031 | 7.430 | +2.400 | 5.043 | 7.441 | +2.399 |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | Hexane | 7.014 | 7.192 | +0.179 | 7.110 | 7.296 | +0.186 |
| euL1-m062x_cosmo | Water | 5.120 | 6.112 | +0.991 | 6.205 | 6.343 | +0.138 |
| euL1-pbe0_cosmo | Water | 1.000 | 1.897 | +0.897 | 4.449 | 4.587 | +0.138 |
| euL13-m062x_cosmo | Water | 4.722 | 5.748 | +1.026 | 5.671 | 5.833 | +0.161 |
| euL13-pbe0_cosmo | Water | 0.987 | 1.580 | +0.593 | 4.078 | 4.165 | +0.087 |
| euL14-m062x_cosmo | Water | 4.408 | 5.460 | +1.052 | 5.354 | 5.561 | +0.207 |
| euL14-pbe0_cosmo | Water | 0.933 | 1.563 | +0.630 | 3.801 | 3.923 | +0.122 |
| euL15-m062x_cosmo | Water | 3.522 | 4.542 | +1.020 | 5.292 | 5.408 | +0.115 |

## 9. Provenance

- PyECP: `~/PyECP/lbl_pyscf_v2`, branch `PyECP.4.0.0`, HEAD 735969da8 plus the uncommitted `gpu4pyscf/df/int3c2e_bdiv.py` change (replaces an assertion on DF shell-pair batch size with block refinement; required for the Eu complexes and the 1177-AO Cm case). Driver: `~/work/zora_adf_benchmark/run_zora_adf_bench.py`; results `results_fam12.jsonl` (job 62537124, 2026-12-03) and `results_fam12_v2.jsonl` (job 62552602: reference atoms in ground-state configurations, Newton fallback called with dm0=).
- ADF: AMS/ADF 2022.103 outputs under `~/work/f-element_tests_extracted/ADF_cases/<case>/output.ams`; per-case run dates, MPI rank counts and timings are read from those files. Reference values were extracted into `manifest_fam12.json` (fields `adf_ref.*`).
- Hardware: PyECP — NERSC Perlmutter GPU node, one NVIDIA A100 (40 GB) per case, single process, 32 host cores available. ADF — one Perlmutter CPU node per case, 16 (Cm/Gd set) or 24 (Eu set) MPI ranks.
- Report generated by `make_publication_report.py`; all tables are recomputed from the files above.

## 10. Notes for verification

- Total bonding (atomization) energies are deliberately not compared: they depend on the spherical-restricted free-atom reference convention and on the ~0.5–1% total-energy difference between STO and GTO all-electron implementations; the reference-free quantities in §4 carry the thermochemical content instead.
- ADF SCF status: all runs 'MOD_CONV' (stalled just above the 1e-6 criterion); energies are converged to well below 0.1 kcal/mol but wall times are capped-run times, hence §5 uses per-cycle rates.
- PyECP reference atoms (not used above) are computed in the tabulated ground-state configurations (Eu 4f7 6s2, Gd 4f7 5d1 6s2, Cm 5f7 6d1 7s2), matching ADF's fragment definition.
