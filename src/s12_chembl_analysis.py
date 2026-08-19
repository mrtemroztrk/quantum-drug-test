"""Tier 2: repeat the descriptor comparison on an independent ChEMBL set.

The GDSC analysis has 376 compounds and a selectivity endpoint. This one has
6,280 compounds from 906 publications and the *raw potency* endpoint the
literature actually uses. Two questions:

  Q1  Is raw pancreatic potency predictable from structure at scale, under
      honest scaffold splits? (Expected: yes - general cytotoxicity is
      learnable, which is the whole problem.)
  Q2  Do quantum or ionization descriptors add anything over classical ones
      on this much larger, chemically more diverse set, where the GDSC
      analysis might simply have been underpowered?
"""
from __future__ import annotations

import sys, json, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from rdkit import Chem
from config import PROCESSED, RESULTS, RANDOM_SEED, N_OUTER_FOLDS
from descriptors import (standardize, classical_descriptors, quantum_descriptors,
                         ionization_descriptors, ecfp4)
from s06_benchmark import (make_model, scaffold_groups, run_cv, nadeau_bengio)

DESC_CACHE = PROCESSED / "chembl_descriptors.parquet"
MAX_COMPOUNDS = 6500


def one(rec):
    mol = standardize(rec["smiles"])
    if mol is None or mol.GetNumHeavyAtoms() > 60:
        return None
    row = {"molecule_chembl_id": rec["molecule_chembl_id"],
           "smiles_std": Chem.MolToSmiles(mol),
           "inchikey14": Chem.MolToInchiKey(mol)[:14],
           "pchembl_pdac_mean": rec["pchembl_pdac_mean"]}
    try:
        row.update(classical_descriptors(mol))
        row.update(ionization_descriptors(mol))
    except Exception:                                        # noqa: BLE001
        return None
    try:
        q = quantum_descriptors(mol, max_confs=5)
        if q:
            row.update(q)
    except Exception:                                        # noqa: BLE001
        pass
    row.update({f"fp_{i}": int(v) for i, v in enumerate(ecfp4(mol))})
    return row


def build_descriptors(n_jobs: int = 4) -> pd.DataFrame:
    if DESC_CACHE.exists():
        print(f"using cached {DESC_CACHE.name}")
        return pd.read_parquet(DESC_CACHE)
    pot = pd.read_csv(PROCESSED / "chembl_pdac_potency.csv").head(MAX_COMPOUNDS)
    print(f"computing descriptors for {len(pot)} ChEMBL compounds "
          f"on {n_jobs} workers (this takes a while) ...", flush=True)
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, verbose=5, batch_size=8)(
        delayed(one)(r) for r in pot.to_dict("records"))
    df = pd.DataFrame([r for r in rows if r]).drop_duplicates("inchikey14")
    print(f"  {len(df)} succeeded in {time.time()-t0:.0f}s")
    df.to_parquet(DESC_CACHE)
    return df


def main() -> None:
    df = build_descriptors().reset_index(drop=True)
    qm = [c for c in df.columns if c.startswith(("qm_", "qmsd_"))]
    df = df[df[qm].notna().all(axis=1)] if qm else df
    df = df.reset_index(drop=True)
    y = df.pchembl_pdac_mean.to_numpy(float)
    groups = scaffold_groups(df.smiles_std)
    print(f"\nmodelling set: {len(df)} compounds, "
          f"{len(np.unique(groups))} Bemis-Murcko scaffolds")
    print(f"  pChEMBL sd = {y.std():.3f}")

    cls = [c for c in df.columns if c.startswith("cls_")]
    fp = [c for c in df.columns if c.startswith("fp_")]
    ion = [c for c in df.columns if c.startswith("ion_")]
    fsets = {"ECFP4": fp, "CLASSICAL": cls, "CLASSICAL+ECFP4": cls + fp,
             "QM": qm, "ION": ion,
             "CLASSICAL+QM": cls + qm, "CLASSICAL+ION": cls + ion,
             "CLASSICAL+ECFP4+QM+ION": cls + fp + qm + ion}

    print("\n" + "=" * 78)
    print("Q1/Q2  raw pancreatic potency, scaffold-grouped CV, n = "
          f"{len(df)}")
    print("=" * 78)
    store, rows = {}, []
    for name, cols in fsets.items():
        f, _ = run_cv(df[cols], y, groups, "lgbm", N_OUTER_FOLDS, 2, RANDOM_SEED)
        store[name] = f
        rows.append(dict(features=name, n_features=len(cols),
                         r2=f.r2.mean(), r2_sd=f.r2.std(),
                         spearman=f.spearman.mean()))
        print(f"  {name:24s} R2={f.r2.mean():+.3f}+-{f.r2.std():.3f}  "
              f"rho={f.spearman.mean():+.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "s12_chembl_benchmark.csv", index=False)

    print("\n" + "=" * 78)
    print("HEAD-TO-HEAD vs CLASSICAL+ECFP4 (Nadeau-Bengio corrected)")
    print("=" * 78)
    base = store["CLASSICAL+ECFP4"]
    comp = []
    for name, f in store.items():
        if name == "CLASSICAL+ECFP4":
            continue
        t, p = nadeau_bengio(f.r2.to_numpy(), base.r2.to_numpy(),
                             base.n_train.mean(), base.n_test.mean())
        d = f.r2.mean() - base.r2.mean()
        verdict = ("better" if (p < 0.05 and d > 0) else
                   "worse" if (p < 0.05 and d < 0) else "no difference")
        comp.append(dict(features=name, delta_r2=d, t=t, p_corrected=p, verdict=verdict))
        print(f"  {name:24s} dR2={d:+.3f}  t={t:6.2f}  p={p:.4f}  {verdict}")
    pd.DataFrame(comp).to_csv(RESULTS / "s12_chembl_headtohead.csv", index=False)

    # the ion-trapping test, repeated on raw potency in a different chemical space
    print("\n" + "=" * 78)
    print("H1 on the ChEMBL set (raw potency, so the sign prediction is reversed:")
    print("higher pChEMBL = MORE potent, so ion trapping predicts a NEGATIVE rho)")
    print("=" * 78)
    r, p2 = stats.spearmanr(df.ion_delta_charge, y, nan_policy="omit")
    p1 = p2 / 2 if r < 0 else 1 - p2 / 2
    print(f"  ion_delta_charge vs pChEMBL: rho = {r:+.4f}, one-sided p = {p1:.4g}")
    for c in ["ion_pka_basic", "ion_charge_pH65", "qm_gap", "qm_electrophilicity"]:
        if c in df.columns:
            rr, pp = stats.spearmanr(df[c], y, nan_policy="omit")
            print(f"  {c:22s} rho = {rr:+.4f}  (p = {pp:.3g})")

    summary = dict(n=int(len(df)), n_scaffolds=int(len(np.unique(groups))),
                   best=res.sort_values("r2", ascending=False).iloc[0].to_dict(),
                   h1_rho=float(r), h1_p_one_sided=float(p1))
    (RESULTS / "s12_chembl_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {RESULTS/'s12_chembl_summary.json'}")


if __name__ == "__main__":
    main()
