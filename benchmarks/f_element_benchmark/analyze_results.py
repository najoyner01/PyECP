#!/usr/bin/env python3
"""Parity report & diagnostic plots for the PyM all-electron Scalar ZORA vs. ADF
f-element benchmark (29 Cm, Gd, and Eu complexes).

Reads results_fam12_v2.jsonl (atom + case records from run_zora_adf_bench.py),
builds the per-case comparison against ADF (the solvated/COSMO state when
entry["eps"] is set, the gas state otherwise), and writes:

  parity_report.md   - MAE/RMSE/R^2/MaxErr per property, SCF convergence
                       rate, GPU wall-time summary, and a per-case table.
  parity_table.csv   - the flat per-case comparison table.
  parity_plots.png   - 3-panel parity figure (Bonding Energy, HOMO-LUMO gap
                       alpha/beta, COSMO dG_solv).
"""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HA_TO_KCAL = 627.5094740631


def load_records(path: Path):
    atoms, cases = {}, {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r["kind"] == "atom":
            atoms[(r["element"], r["xc"])] = r
        elif r["kind"] == "case":
            cases[r["case"]] = r
    return atoms, cases


def sum_atom_ref(manifest_atoms, atoms, xc):
    """Sum of spherical spin-restricted neutral-atom energies for a case's
    stoichiometry (manifest_atoms: list of [element, x, y, z]). Returns
    (sum_ha, missing_elements)."""
    from collections import Counter

    counts = Counter(a[0] for a in manifest_atoms)
    total = 0.0
    missing = []
    for el, n in counts.items():
        rec = atoms.get((el, xc))
        if rec is None or not rec.get("converged", False):
            missing.append(el)
            continue
        total += n * rec["e_no_entropy_ha"]
    return total, missing


def fit_stats(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0:
        return dict(n=0, mae=float("nan"), rmse=float("nan"), r2=float("nan"), maxerr=float("nan"))
    diff = y - x
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    maxerr = float(np.max(np.abs(diff)))
    if len(x) > 1 and np.std(x) > 0:
        r = np.corrcoef(x, y)[0, 1]
        r2 = float(r ** 2)
    else:
        r2 = float("nan")
    return dict(n=len(x), mae=mae, rmse=rmse, r2=r2, maxerr=maxerr)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(HERE / "results_fam12_v2.jsonl"))
    ap.add_argument("--manifest", default=str(HERE / "manifest_fam12.json"))
    ap.add_argument("--outdir", default=str(HERE))
    args = ap.parse_args()

    results_path = Path(args.results)
    outdir = Path(args.outdir)
    atoms, cases = load_records(results_path)
    manifest_atoms = {c["case"]: c["atoms"] for c in json.loads(Path(args.manifest).read_text())["cases"]}

    rows = []
    n_gas_conv = n_gas_tot = 0
    n_cosmo_conv = n_cosmo_tot = 0
    wall_total = 0.0

    for name, rec in cases.items():
        adf = rec["adf_ref"]
        gas = rec.get("gas")
        cosmo = rec.get("cosmo")
        state = cosmo if cosmo is not None else gas
        if gas is not None:
            n_gas_tot += 1
            n_gas_conv += int(gas["converged"])
            wall_total += gas["wall_s"]
        if cosmo is not None:
            n_cosmo_tot += 1
            n_cosmo_conv += int(cosmo["converged"])
            wall_total += cosmo["wall_s"]

        atoms_list = manifest_atoms.get(name)
        if atoms_list is None:
            sum_atoms, missing = 0.0, ["<case not found in manifest>"]
        else:
            sum_atoms, missing = sum_atom_ref(atoms_list, atoms, rec["xc"])
        row = {
            "case": name,
            "family": rec["family"],
            "n_atoms": rec["n_atoms"],
            "nao": rec["nao"],
            "solvent": rec["solvent"],
            "state_used": "cosmo" if cosmo is not None else "gas",
            "converged": state["converged"] if state else False,
            "used_newton": state.get("used_newton") if state else None,
            "missing_atom_refs": ",".join(missing) if missing else "",
        }

        if state is not None and not missing:
            e_bond_pyecp = state["e_tot_ha"] - sum_atoms
            row["e_bond_pyecp_ha"] = e_bond_pyecp
            row["e_bond_adf_ha"] = adf["e_bond_ha"]
            row["e_bond_diff_kcal"] = (e_bond_pyecp - adf["e_bond_ha"]) * HA_TO_KCAL
            row["gap_a_pyecp_ev"] = state["gap_a_ev"]
            row["gap_a_adf_ev"] = adf["gap_a_ev"]
            row["gap_a_diff_ev"] = state["gap_a_ev"] - adf["gap_a_ev"]
            row["gap_b_pyecp_ev"] = state["gap_b_ev"]
            row["gap_b_adf_ev"] = adf["gap_b_ev"]
            row["gap_b_diff_ev"] = state["gap_b_ev"] - adf["gap_b_ev"]
        else:
            row["e_bond_pyecp_ha"] = row["e_bond_adf_ha"] = row["e_bond_diff_kcal"] = None
            row["gap_a_pyecp_ev"] = row["gap_a_adf_ev"] = row["gap_a_diff_ev"] = None
            row["gap_b_pyecp_ev"] = row["gap_b_adf_ev"] = row["gap_b_diff_ev"] = None

        if gas is not None and cosmo is not None:
            row["gap_a_shift_pyecp_ev"] = cosmo["gap_a_ev"] - gas["gap_a_ev"]
            row["gap_b_shift_pyecp_ev"] = cosmo["gap_b_ev"] - gas["gap_b_ev"]
        else:
            row["gap_a_shift_pyecp_ev"] = row["gap_b_shift_pyecp_ev"] = None

        if cosmo is not None and adf.get("solv_scr_kcal") is not None:
            row["dg_solv_pyecp_kcal"] = cosmo["dg_solv_kcal"]
            row["dg_solv_adf_kcal"] = adf["solv_scr_kcal"]
            row["dg_solv_diff_kcal"] = cosmo["dg_solv_kcal"] - adf["solv_scr_kcal"]
        else:
            row["dg_solv_pyecp_kcal"] = row["dg_solv_adf_kcal"] = row["dg_solv_diff_kcal"] = None

        rows.append(row)

    import csv

    fieldnames = list(rows[0].keys()) if rows else []
    csv_path = outdir / "parity_table.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    bond_rows = [r for r in rows if r["e_bond_adf_ha"] is not None]
    gap_a_rows = [r for r in rows if r["gap_a_adf_ev"] is not None]
    gap_b_rows = [r for r in rows if r["gap_b_adf_ev"] is not None]
    solv_rows = [r for r in rows if r["dg_solv_adf_kcal"] is not None]

    bond_stats = fit_stats([r["e_bond_adf_ha"] * HA_TO_KCAL for r in bond_rows],
                           [r["e_bond_pyecp_ha"] * HA_TO_KCAL for r in bond_rows])
    gap_a_stats = fit_stats([r["gap_a_adf_ev"] for r in gap_a_rows], [r["gap_a_pyecp_ev"] for r in gap_a_rows])
    gap_b_stats = fit_stats([r["gap_b_adf_ev"] for r in gap_b_rows], [r["gap_b_pyecp_ev"] for r in gap_b_rows])
    solv_stats = fit_stats([r["dg_solv_adf_kcal"] for r in solv_rows], [r["dg_solv_pyecp_kcal"] for r in solv_rows])

    gas_state_gap_rows = [r for r in gap_a_rows if r["state_used"] == "gas"]
    cosmo_state_gap_rows = [r for r in gap_a_rows if r["state_used"] == "cosmo"]
    gas_gap_a_stats = fit_stats([r["gap_a_adf_ev"] for r in gas_state_gap_rows],
                               [r["gap_a_pyecp_ev"] for r in gas_state_gap_rows])
    cosmo_gap_a_stats = fit_stats([r["gap_a_adf_ev"] for r in cosmo_state_gap_rows],
                                  [r["gap_a_pyecp_ev"] for r in cosmo_state_gap_rows])
    gas_state_gap_b_rows = [r for r in gap_b_rows if r["state_used"] == "gas"]
    cosmo_state_gap_b_rows = [r for r in gap_b_rows if r["state_used"] == "cosmo"]
    gas_gap_b_stats = fit_stats([r["gap_b_adf_ev"] for r in gas_state_gap_b_rows],
                               [r["gap_b_pyecp_ev"] for r in gas_state_gap_b_rows])
    cosmo_gap_b_stats = fit_stats([r["gap_b_adf_ev"] for r in cosmo_state_gap_b_rows],
                                  [r["gap_b_pyecp_ev"] for r in cosmo_state_gap_b_rows])

    paired = [r for r in rows if r["dg_solv_diff_kcal"] is not None and r["gap_a_diff_ev"] is not None]
    if len(paired) > 2:
        gap_err = np.array([abs(r["gap_a_diff_ev"]) + abs(r["gap_b_diff_ev"]) for r in paired])
        solv_err = np.array([abs(r["dg_solv_diff_kcal"]) for r in paired])
        gap_solv_corr = float(np.corrcoef(gap_err, solv_err)[0, 1]) if np.std(gap_err) > 0 and np.std(solv_err) > 0 else float("nan")
    else:
        gap_solv_corr = float("nan")

    missing_cases = [r["case"] for r in rows if r["missing_atom_refs"]]
    gas_rate = n_gas_conv / n_gas_tot if n_gas_tot else float("nan")
    cosmo_rate = n_cosmo_conv / n_cosmo_tot if n_cosmo_tot else float("nan")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        def parity_panel(ax, xs, ys, label, unit):
            if xs:
                ax.scatter(xs, ys, s=30, alpha=0.75)
                lo = min(min(xs), min(ys))
                hi = max(max(xs), max(ys))
                pad = 0.05 * (hi - lo + 1e-9)
                ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
            ax.set_xlabel(f"ADF {label} ({unit})")
            ax.set_ylabel(f"PyM {label} ({unit})")
            ax.set_title(label)

        parity_panel(axes[0],
                     [r["e_bond_adf_ha"] * HA_TO_KCAL for r in bond_rows],
                     [r["e_bond_pyecp_ha"] * HA_TO_KCAL for r in bond_rows],
                     "Bonding Energy", "kcal/mol")
        parity_panel(axes[1],
                     [r["gap_a_adf_ev"] for r in gap_a_rows] + [r["gap_b_adf_ev"] for r in gap_b_rows],
                     [r["gap_a_pyecp_ev"] for r in gap_a_rows] + [r["gap_b_pyecp_ev"] for r in gap_b_rows],
                     "HOMO-LUMO Gap (a+b)", "eV")
        parity_panel(axes[2],
                     [r["dg_solv_adf_kcal"] for r in solv_rows],
                     [r["dg_solv_pyecp_kcal"] for r in solv_rows],
                     "COSMO dG_solv", "kcal/mol")

        fig.tight_layout()
        fig.savefig(outdir / "parity_plots.png", dpi=150)
        plot_note = "parity_plots.png written."
    except Exception as e:
        plot_note = f"Plotting skipped ({type(e).__name__}: {e})."

    lines = []
    lines.append("# PyM Scalar ZORA vs. ADF Parity Report (Families 1+2)\n")
    lines.append(f"Cases in results file: **{len(rows)}** / 29 expected.")
    if missing_cases:
        lines.append(f"\n**WARNING -- missing atomic reference(s) for {len(missing_cases)} case(s)** "
                      f"(bonding-energy comparison skipped for these): {', '.join(missing_cases)}")
    lines.append("")
    lines.append("## SCF Convergence")
    lines.append(f"- Gas-phase: {n_gas_conv}/{n_gas_tot} converged ({gas_rate:.1%})")
    lines.append(f"- COSMO: {n_cosmo_conv}/{n_cosmo_tot} converged ({cosmo_rate:.1%})")
    lines.append(f"- Total GPU wall time (this results file): {wall_total:.1f} s ({wall_total/60:.1f} min)")
    lines.append("")
    lines.append("## Property Statistics (PyM vs. ADF)")
    lines.append("| Property | N | MAE | RMSE | R^2 | Max Error |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(f"| Total Bonding Energy (kcal/mol) | {bond_stats['n']} | {bond_stats['mae']:.2f} | "
                  f"{bond_stats['rmse']:.2f} | {bond_stats['r2']:.3f} | {bond_stats['maxerr']:.2f} |")
    lines.append(f"| HOMO-LUMO Gap alpha (eV) | {gap_a_stats['n']} | {gap_a_stats['mae']:.3f} | "
                  f"{gap_a_stats['rmse']:.3f} | {gap_a_stats['r2']:.3f} | {gap_a_stats['maxerr']:.3f} |")
    lines.append(f"| HOMO-LUMO Gap beta (eV) | {gap_b_stats['n']} | {gap_b_stats['mae']:.3f} | "
                  f"{gap_b_stats['rmse']:.3f} | {gap_b_stats['r2']:.3f} | {gap_b_stats['maxerr']:.3f} |")
    lines.append(f"| COSMO dG_solv (kcal/mol) | {solv_stats['n']} | {solv_stats['mae']:.2f} | "
                  f"{solv_stats['rmse']:.2f} | {solv_stats['r2']:.3f} | {solv_stats['maxerr']:.2f} |")
    lines.append("")
    lines.append("## ZORA vs. COSMO Diagnostic")
    lines.append("| State | N | Gap-a MAE (eV) | Gap-a R^2 | Gap-b MAE (eV) | Gap-b R^2 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: |")
    lines.append(f"| Gas (no PCM) | {gas_gap_a_stats['n']} | {gas_gap_a_stats['mae']:.3f} | {gas_gap_a_stats['r2']:.3f} | "
                  f"{gas_gap_b_stats['mae']:.3f} | {gas_gap_b_stats['r2']:.3f} |")
    lines.append(f"| COSMO | {cosmo_gap_a_stats['n']} | {cosmo_gap_a_stats['mae']:.3f} | {cosmo_gap_a_stats['r2']:.3f} | "
                  f"{cosmo_gap_b_stats['mae']:.3f} | {cosmo_gap_b_stats['r2']:.3f} |")
    lines.append("")
    lines.append(f"({plot_note})")
    lines.append("")
    lines.append("## Per-Case Table (see parity_table.csv for full precision)")
    lines.append("| Case | Fam | Solvent | State | Conv | dE_bond (kcal/mol) | dGap_a (eV) | dGap_b (eV) | "
                  "ddG_solv (kcal/mol) | gas->cosmo shift_a (eV) |")
    lines.append("| :--- | :-: | :--- | :-: | :-: | ---: | ---: | ---: | ---: | ---: |")
    for r in sorted(rows, key=lambda r: r["case"]):
        def fmt(v, p=2):
            return f"{v:.{p}f}" if v is not None else "--"
        lines.append(
            f"| {r['case']} | {r['family']} | {r['solvent']} | {r['state_used']} | "
            f"{'Y' if r['converged'] else 'N'} | {fmt(r['e_bond_diff_kcal'])} | "
            f"{fmt(r['gap_a_diff_ev'], 3)} | {fmt(r['gap_b_diff_ev'], 3)} | {fmt(r['dg_solv_diff_kcal'])} | "
            f"{fmt(r['gap_a_shift_pyecp_ev'], 3)} |"
        )

    (outdir / "parity_report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {outdir/'parity_report.md'}, {csv_path}, and plots ({plot_note})")


if __name__ == "__main__":
    main()
