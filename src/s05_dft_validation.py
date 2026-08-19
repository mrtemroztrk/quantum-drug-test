"""Is GFN2-xTB good enough, or does the study need real DFT?

The standard reviewer objection to a semiempirical descriptor set is that the
level of theory is too low to be meaningful.  Rather than argue, we answer it
with data: a stratified subset of molecules is recomputed at B3LYP/6-31G* on
the same GFN2-xTB geometry, and we report how well the cheap descriptors track
the expensive ones.  If the rank correlation is high the semiempirical
descriptors are a valid stand-in for the full set; if it is low, the whole
frontier-orbital family is unreliable at any scale we could afford - and that
is itself a finding worth reporting.
"""
from __future__ import annotations

import sys, time, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from rdkit import Chem
from config import (PROCESSED, RESULTS, DFT_FUNCTIONAL, DFT_BASIS, DFT_SUBSET_N,
                    HARTREE_TO_EV, RANDOM_SEED)
from descriptors import standardize, embed_conformers, _xtb_singlepoint

MAX_HEAVY = 30          # keeps a single B3LYP/6-31G* point inside a few minutes
DEBYE_PER_AU = 2.541746473


def dft_point(molh, cid) -> dict | None:
    from pyscf import gto, dft as pdft
    conf = molh.GetConformer(cid)
    atoms = [(a.GetSymbol(), tuple(conf.GetAtomPosition(a.GetIdx())))
             for a in molh.GetAtoms()]
    mol = gto.M(atom=atoms, basis=DFT_BASIS, charge=Chem.GetFormalCharge(molh),
                spin=0, verbose=0, max_memory=3000)
    mf = pdft.RKS(mol).density_fit()          # RI-J: same energetics, far cheaper
    mf.xc = DFT_FUNCTIONAL
    mf.conv_tol = 1e-7
    mf.max_cycle = 120
    mf.kernel()
    if not mf.converged:
        return None
    occ = mf.mo_occ > 0
    homo = mf.mo_energy[occ].max() * HARTREE_TO_EV
    lumo = mf.mo_energy[~occ].min() * HARTREE_TO_EV
    dip = np.linalg.norm(mf.dip_moment(unit="Debye", verbose=0))
    return {"dft_e_homo": homo, "dft_e_lumo": lumo, "dft_gap": lumo - homo,
            "dft_dipole": float(dip)}


def main(limit: int = DFT_SUBSET_N, time_budget_s: float = 5400) -> None:
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    desc = desc[desc["qm_gap"].notna()].copy()
    desc["n_heavy"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in desc.smiles_std]
    pool = desc[desc.n_heavy <= MAX_HEAVY]
    # stratify by size so the subset is not all tiny molecules
    rng = np.random.default_rng(RANDOM_SEED)
    pool = pool.assign(bin=pd.qcut(pool.n_heavy, 4, labels=False, duplicates="drop"))
    take = min(limit, len(pool))
    sub = (pool.groupby("bin", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), max(1, take // 4)),
                                         random_state=RANDOM_SEED),
                      include_groups=False)
               .reset_index(drop=True))
    print(f"DFT validation subset: {len(sub)} molecules "
          f"(<= {MAX_HEAVY} heavy atoms), {DFT_FUNCTIONAL}/{DFT_BASIS} + RI-J")

    rows, t0 = [], time.time()
    for i, r in sub.iterrows():
        if time.time() - t0 > time_budget_s:
            print(f"  time budget reached after {len(rows)} molecules")
            break
        mol = standardize(r.smiles_std)
        molh, cids = embed_conformers(mol, max_confs=4)
        if molh is None:
            continue
        numbers = np.array([a.GetAtomicNum() for a in molh.GetAtoms()])
        energies = []
        for cid in cids:
            try:
                res = _xtb_singlepoint(numbers, molh.GetConformer(cid).GetPositions(),
                                       Chem.GetFormalCharge(molh))
                energies.append((res["energy"], cid) if res else (np.inf, cid))
            except Exception:                                # noqa: BLE001
                energies.append((np.inf, cid))
        best_cid = min(energies)[1]
        try:
            d = dft_point(molh, best_cid)
        except Exception as exc:                             # noqa: BLE001
            print(f"  dft fail {r.DRUG_NAME}: {type(exc).__name__}", flush=True)
            continue
        if d is None:
            continue
        rows.append({"DRUG_NAME": r.DRUG_NAME, "n_heavy": int(r.n_heavy),
                     "qm_e_homo": r.qm_e_homo, "qm_e_lumo": r.qm_e_lumo,
                     "qm_gap": r.qm_gap, "qm_dipole": r.qm_dipole, **d})
        if len(rows) % 5 == 0:
            print(f"  {len(rows)} done ({time.time()-t0:.0f}s)", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "s05_xtb_vs_dft.csv", index=False)
    print(f"\nconverged for {len(out)} molecules\n")
    print(f"{'property':10s} {'Pearson r':>10s} {'Spearman':>10s} {'MAE':>8s} {'bias':>8s}")
    summary = []
    for a, b, unit in [("qm_e_homo", "dft_e_homo", "eV"), ("qm_e_lumo", "dft_e_lumo", "eV"),
                       ("qm_gap", "dft_gap", "eV"), ("qm_dipole", "dft_dipole", "D")]:
        m = out[[a, b]].dropna()
        if len(m) < 5:
            continue
        rp = stats.pearsonr(m[a], m[b])[0]
        rs = stats.spearmanr(m[a], m[b])[0]
        mae = float(np.abs(m[a] - m[b]).mean())
        bias = float((m[a] - m[b]).mean())
        print(f"{a.replace('qm_',''):10s} {rp:10.3f} {rs:10.3f} {mae:8.2f} {bias:+8.2f}  {unit}")
        summary.append(dict(property=a, pearson=rp, spearman=rs, mae=mae, bias=bias,
                            unit=unit, n=len(m)))
    pd.DataFrame(summary).to_csv(RESULTS / "s05_xtb_dft_agreement.csv", index=False)
    print("\nInterpretation: absolute agreement is not expected - GFN2-xTB eigenvalues")
    print("live on a contracted scale. What matters for a QSAR descriptor is the RANK")
    print("correlation, i.e. whether the cheap method orders molecules the same way.")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else DFT_SUBSET_N)
