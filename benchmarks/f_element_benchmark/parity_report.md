# PyECP 4.0.0 ZORA vs. ADF Parity Report (Families 1+2)

Cases in results file: **29** / 29 expected.

## SCF Convergence
- Gas-phase: 29/29 converged (100.0%)
- COSMO: 20/20 converged (100.0%)
- Total GPU wall time (this results file): 4363.5 s (72.7 min)

## Property Statistics (PyECP vs. ADF)
| Property | N | MAE | RMSE | R^2 | Max Error |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Total Bonding Energy (kcal/mol) | 29 | 76.38 | 78.62 | 1.000 | 115.45 |
| HOMO-LUMO Gap alpha (eV) | 29 | 0.100 | 0.152 | 0.996 | 0.455 |
| HOMO-LUMO Gap beta (eV) | 29 | 0.038 | 0.060 | 0.998 | 0.203 |
| COSMO dG_solv (kcal/mol) | 20 | 9.16 | 9.87 | 0.999 | 14.06 |

## ZORA vs. COSMO Diagnostic
Gap accuracy split by ADF's reported state: gas-only cases have no PCM involved at all (isolates ZORA + basis + XC); COSMO-state cases have the PCM-perturbed Fock matrix (ZORA + COSMO combined). A gap_a/gap_b column is per spin channel.

| State | N | Gap-a MAE (eV) | Gap-a R^2 | Gap-b MAE (eV) | Gap-b R^2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Gas (no PCM) | 9 | 0.034 | 0.999 | 0.023 | 1.000 |
| COSMO | 20 | 0.129 | 0.995 | 0.044 | 0.998 |

Correlation between |gap error| (a+b) and |dG_solv error| across the 20 solvated cases with both available: **r = -0.43**.
- If gas-only gap MAE is small and COSMO-state gap MAE is much larger: implicates the PCM implementation (cavity radii, dielectric handling), not ZORA.
- If gas-only gap MAE is already large: implicates ZORA/basis/XC itself, independent of COSMO.
- A strong positive correlation above points at a shared root cause in the self-consistent PCM electrostatics (it perturbs both the energy and the orbital energies together); a weak correlation with COSMO gaps still accurate suggests the dG_solv error sits in the solvation *energy* bookkeeping specifically (e.g. cavitation/dispersion terms), not the SCF-level electrostatic potential.

(parity_plots.png written.)

## Per-Case Table (see parity_table.csv for full precision)
| Case | Fam | Solvent | State | Conv | dE_bond (kcal/mol) | dGap_a (eV) | dGap_b (eV) | ddG_solv (kcal/mol) | PyECP gas->cosmo shift_a (eV) |
| :--- | :-: | :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: |
| Cm_BF4m0_1_gas_confm1_1m26651_PBE0_cosmo | 1 | Gas | gas | Y | -77.84 | 0.042 | -0.013 | -- | -- |
| Cm_BF4m2_0_hexane_confm4_0m35200_PBE0_cosmo | 1 | Hexane | cosmo | Y | -77.70 | -0.122 | -0.080 | 5.04 | -0.000 |
| Cm_NO3m0_1_hexane_confm0_37_PBE0_cosmo | 1 | Hexane | cosmo | Y | -67.57 | 0.043 | 0.026 | 14.06 | -0.023 |
| Cm_NO3m1_0_gas_confm1_19m10419_PBE0_cosmo | 1 | Gas | gas | Y | -78.79 | 0.032 | 0.028 | -- | -- |
| Cm_NO3m1_0_hexane_confm0_2m9852_PBE0_cosmo | 1 | Hexane | cosmo | Y | -66.67 | 0.032 | 0.021 | 13.80 | -0.031 |
| Cm_NO3m1_0_hexane_confm0_37m9887_PBE0_cosmo | 1 | Hexane | cosmo | Y | -66.75 | 0.038 | 0.026 | 13.71 | -0.022 |
| Cm_NO3m1_0_water_confm0_3m9903_PBE0_cosmo | 1 | Water | cosmo | Y | -81.98 | -0.013 | 0.003 | 4.46 | 0.224 |
| Cm_NO3m2_0_water_confm0_2m14302_PBE0_cosmo | 1 | Water | cosmo | Y | -88.79 | -0.007 | -0.007 | 7.11 | 0.295 |
| Cm_NO3m2_0_water_confm0_49m18399_PBE0_cosmo | 1 | Water | cosmo | Y | -88.72 | -0.005 | -0.003 | 6.90 | 0.677 |
| Gd_Cl_1_0_hexane_conf_0_25_7521_PBE0_cosmo | 1 | Hexane | cosmo | Y | -43.75 | -0.074 | -0.073 | 13.57 | 0.222 |
| Gd_Clm0_1_water_confm1_21m271_PBE0_cosmo | 1 | Water | cosmo | Y | -58.68 | -0.186 | -0.183 | 2.36 | 0.879 |
| Gd_NO3_1_0_hexane_conf_1_39_9048_PBE0_cosmo | 1 | Hexane | cosmo | Y | -53.68 | 0.010 | 0.013 | 13.28 | 0.017 |
| Gd_NO3m0_1_water_confm1_43m9593_PBE0_cosmo | 1 | Water | cosmo | Y | -69.42 | -0.023 | -0.023 | 6.02 | 1.032 |
| Gd_NO3m1_0_gas_confm1_1m10751_PBE0_cosmo | 1 | Gas | gas | Y | -66.70 | 0.013 | 0.017 | -- | -- |
| Gd_NO3m2_0_gas_confm1_0m18100_PBE0_cosmo | 1 | Gas | gas | Y | -74.13 | 0.008 | 0.011 | -- | -- |
| SS_15_Cl_1_outer_water_PBE0_cosmo | 1 | Water | cosmo | Y | -60.66 | -0.205 | -0.203 | 5.14 | 2.400 |
| SS_19_BF4_1_inner_gas_PBE0_cosmo | 1 | Gas | gas | Y | -64.46 | -0.014 | 0.001 | -- | -- |
| SS_27_Cl_1_inner_gas_PBE0_cosmo | 1 | Gas | gas | Y | -56.53 | 0.053 | 0.037 | -- | -- |
| SS_8_Cl_1_inner_gas_PBE0_cosmo | 1 | Gas | gas | Y | -56.54 | 0.011 | 0.012 | -- | -- |
| SS_96_NO3_1_inner_gas_PBE0_cosmo | 1 | Gas | gas | Y | -67.65 | 0.041 | 0.040 | -- | -- |
| adf_Cm_Clm1_0_gas_confm1_30m880_PBE0_cosmo | 1 | Gas | gas | Y | -69.14 | 0.088 | 0.051 | -- | -- |
| adf_Cm_Clm1_0_hexane_confm1_20m1320_PBE0_cosmo | 1 | Hexane | cosmo | Y | -57.24 | -0.066 | -0.067 | 13.81 | 0.179 |
| euL1-m062x_cosmo | 2 | Water | cosmo | Y | -102.83 | 0.455 | 0.047 | 6.20 | 0.991 |
| euL1-pbe0_cosmo | 2 | Water | cosmo | Y | -87.29 | 0.401 | 0.044 | 6.07 | 0.897 |
| euL13-m062x_cosmo | 2 | Water | cosmo | Y | -115.45 | 0.276 | 0.017 | 10.01 | 1.026 |
| euL13-pbe0_cosmo | 2 | Water | cosmo | Y | -94.39 | 0.100 | 0.019 | 10.67 | 0.593 |
| euL14-m062x_cosmo | 2 | Water | cosmo | Y | -113.57 | 0.172 | 0.015 | 10.13 | 1.052 |
| euL14-pbe0_cosmo | 2 | Water | cosmo | Y | -94.52 | 0.189 | 0.020 | 11.36 | 0.630 |
| euL15-m062x_cosmo | 2 | Water | cosmo | Y | -113.46 | -0.174 | -0.000 | 9.47 | 1.020 |
