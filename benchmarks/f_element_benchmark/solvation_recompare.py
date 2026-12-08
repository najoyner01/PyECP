#!/usr/bin/env python3
"""Re-run the solvated SCFs with ADF's COSMO dielectric scaling (C-PCM, x=0) and
record the electrostatic solvation (screening) term for like-for-like comparison
against ADF's 'Solvation energy (screening term)'.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pyscf import gto  # noqa: E402
import run_zora_adf_bench as B  # noqa: E402

HA_TO_KCAL = 627.5094740631


def main():
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "manifest_fam12.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results_cpcm.jsonl"
    log_dir = HERE / "logs"
    log_dir.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["case"])
    cases = [c for c in json.loads(manifest.read_text())["cases"] if c["eps"] is not None]
    print(f"{len(cases)} solvated cases, {len(done)} already done", flush=True)
    for entry in cases:
        name = entry["case"]
        if name in done:
            continue
        t0 = time.time()
        try:
            mol = gto.M(atom=[(a[0], a[1:4]) for a in entry["atoms"]],
                        basis=B.load_zora_basis([a[0] for a in entry["atoms"]]),
                        charge=entry["charge"], spin=entry["spin"], verbose=4,
                        output=str(log_dir / f"{name}_cpcm.log"))
            mf = B.make_mf(mol, xc=entry["xc"], disp=entry["disp"], eps=entry["eps"])
            mf.with_solvent.method = "C-PCM"      # f(eps) = (eps-1)/eps == ADF COSMO x=0
            e_sol, mf, used_newton = B.run_scf_with_fallback(mf)
            e_solvent = mf.scf_summary.get("e_solvent")
            if hasattr(e_solvent, "get"):
                e_solvent = float(e_solvent.get())
            rec = {
                "case": name, "solvent": entry["solvent"], "eps": entry["eps"], "xc": entry["xc"],
                "pcm_method": "C-PCM", "f_eps": (entry["eps"] - 1.0) / entry["eps"],
                "converged": bool(mf.converged), "used_newton": used_newton,
                "e_tot_ha": e_sol,
                "e_solvent_ha": None if e_solvent is None else float(e_solvent),
                "e_solvent_kcal": None if e_solvent is None else float(e_solvent) * HA_TO_KCAL,
                "adf_screening_kcal": entry["adf_ref"]["solv_scr_kcal"],
                "wall_s": round(time.time() - t0, 1),
            }
            print(f"[CPCM] {name} conv={rec['converged']} E={e_sol:.6f} "
                  f"E_solvent={rec['e_solvent_kcal']:.2f} kcal/mol (ADF screening {rec['adf_screening_kcal']:.2f}) "
                  f"({rec['wall_s']}s)", flush=True)
        except Exception as ex:
            rec = {"case": name, "error": f"{type(ex).__name__}: {ex}", "wall_s": round(time.time() - t0, 1)}
            print(f"[CPCM FAIL] {name}: {rec['error']}", flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")
        B.free_gpu()


if __name__ == "__main__":
    main()
