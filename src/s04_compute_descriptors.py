"""Compute all three descriptor families for every resolved GDSC compound."""
from __future__ import annotations

import sys, time, warnings
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from rdkit import Chem
from config import PROCESSED, RANDOM_SEED
from descriptors import (standardize, classical_descriptors, quantum_descriptors,
                         ionization_descriptors, ecfp4)


def one(rec: dict) -> dict | None:
    mol = standardize(rec["smiles"])
    if mol is None:
        return None
    row = {"DRUG_NAME": rec["DRUG_NAME"],
           "smiles_std": Chem.MolToSmiles(mol),
           "inchikey14": Chem.MolToInchiKey(mol)[:14]}
    try:
        row.update(classical_descriptors(mol))
    except Exception:                                        # noqa: BLE001
        return None
    try:
        row.update(ionization_descriptors(mol))
    except Exception as exc:                                 # noqa: BLE001
        print(f"  ion fail {rec['DRUG_NAME']}: {exc}", file=sys.stderr)
    q = None
    try:
        q = quantum_descriptors(mol)
    except Exception as exc:                                 # noqa: BLE001
        print(f"  qm fail {rec['DRUG_NAME']}: {exc}", file=sys.stderr)
    if q:
        row.update(q)
    fp = ecfp4(mol)
    row.update({f"fp_{i}": int(v) for i, v in enumerate(fp)})
    return row


def main() -> None:
    struct = pd.read_csv(PROCESSED / "gdsc_structures.csv")
    print(f"computing descriptors for {len(struct)} compounds on 4 workers ...")
    t0 = time.time()
    recs = struct.to_dict("records")
    rows = Parallel(n_jobs=4, verbose=5, batch_size=4)(delayed(one)(r) for r in recs)
    rows = [r for r in rows if r]
    df = pd.DataFrame(rows)

    # one structure can appear under two GDSC names; keep the first
    n_before = len(df)
    df = df.drop_duplicates("inchikey14", keep="first")
    print(f"\n{len(df)}/{len(struct)} succeeded ({n_before - len(df)} duplicate structures dropped) "
          f"in {time.time()-t0:.0f}s")

    qm_cols = [c for c in df.columns if c.startswith(("qm_", "qmsd_"))]
    ion_cols = [c for c in df.columns if c.startswith("ion_")]
    cls_cols = [c for c in df.columns if c.startswith("cls_")]
    fp_cols = [c for c in df.columns if c.startswith("fp_")]
    print(f"  classical={len(cls_cols)}  quantum={len(qm_cols)}  "
          f"ionization={len(ion_cols)}  ecfp4={len(fp_cols)}")
    print(f"  QM completeness: {df[qm_cols].notna().all(axis=1).mean()*100:.1f}%")

    df.to_parquet(PROCESSED / "descriptors.parquet")
    df[["DRUG_NAME", "smiles_std", "inchikey14"] + cls_cols + qm_cols + ion_cols].to_csv(
        PROCESSED / "descriptors_nofp.csv", index=False)
    print(f"  wrote {PROCESSED/'descriptors.parquet'}")


if __name__ == "__main__":
    main()
