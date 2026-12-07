# Benchmark Suites

This directory contains the two primary heavy-element DFT benchmark suites for **PyM**:

1. **[Transition-Metal Benchmark (`transition_metal_benchmark/`)](transition_metal_benchmark/README.md)**
   - **Systems:** 112 realistic transition-metal coordination complexes (`Sc`, `Cr`, `Mn`, `Fe`, `Y`, `Mo`, `Ru`, `Rh`, `Pd`, `La`, `W`, `Pt`) from the Microsoft Accelerated-DFT dataset (18 to 143 atoms, 367 to 2767 AOs).
   - **Level of Theory:** `def2-TZVP` orbital basis + `def2-ECP` on 4d/5d metals (`SVWN`, `PBE`, `TPSS`, `B3LYP`, `PBE0`, `M06-2X`), direct SCF, grid `(75, 302)`, `conv_tol = 1e-9`.
   - **Quick Dry Run:**
     ```bash
     python benchmarks/transition_metal_benchmark/run_bench.py --dry-run
     ```

2. **LANL $f$-Element Benchmark (`f_element_benchmark/`)**
   - **Systems:** 39 experimental lanthanide (`Ce`–`Er`) and actinide (`Th`, `U`, `Np`, `Pu`, `Am`, `Cm`) coordination complexes (16 to 211 atoms, 570 to 3747 AOs, 33 open-shell up to $2S = 7$).
   - **Level of Theory:** Stuttgart–Köln small-core relativistic ECP and valence basis (`stuttgart-rsc`) on the $f$-block metal + `def2-TZVP` on all ligand atoms (`PBE`, `B3LYP`, `PBE0`), density fitting (`make_auxbasis`), grid `(75, 302)`.
   - **Quick Dry Run:**
     ```bash
     python benchmarks/f_element_benchmark/run_bench.py --dry-run
     ```
