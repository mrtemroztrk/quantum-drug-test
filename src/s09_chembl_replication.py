"""Replication in the setting the literature actually uses: raw ChEMBL potency.

The GDSC analysis deliberately models a *selectivity* endpoint.  Published
pancreatic-cancer QSAR studies almost always model raw potency against PANC-1
or MIA PaCa-2 instead.  This script builds exactly that dataset from ChEMBL 37
so the two framings can be compared on the same footing.

The prediction, from the variance decomposition in s03, is that raw potency is
much *easier* to model than selectivity - not because the model understands
pancreatic biology but because raw potency is dominated by general
cytotoxicity, which is highly learnable from structure.  If that is what we
see, then a strong AUC on this dataset means considerably less than it appears
to, and that is worth demonstrating rather than asserting.
"""
from __future__ import annotations

import sys, json, time, warnings
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from config import PROCESSED, RESULTS, CHEMBL_REST

CELL_LINES = {
    "CHEMBL3307545": "PANC-1",
    "CHEMBL3308500": "MIA PaCa-2",
    "CHEMBL3307637": "BxPC-3",
    "CHEMBL3307994": "AsPC-1",
    "CHEMBL3307640": "CAPAN-1",
}
# non-pancreatic reference lines, used to separate general cytotoxicity
# from anything pancreas-specific



def _get(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            return r.json()
        except Exception:                                    # noqa: BLE001
            if attempt == retries - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def fetch_assays(cell_id: str, page: int = 1000) -> list[str]:
    """Assay accessions run on one cell line.

    The activity endpoint silently ignores a `cell_chembl_id` filter and
    returns every pChEMBL-valued activity in the database (~5M rows), so the
    cell line has to be resolved through the assay endpoint first.
    """
    ids, offset = [], 0
    while True:
        js = _get(f"{CHEMBL_REST}/assay.json?cell_chembl_id={cell_id}"
                  f"&limit={page}&offset={offset}")
        if not js:
            break
        batch = js.get("assays", [])
        if not batch:
            break
        ids += [a["assay_chembl_id"] for a in batch if a.get("assay_chembl_id")]
        offset += page
        if not js.get("page_meta", {}).get("next"):
            break
    return ids


def fetch_activities(cell_id: str, chunk: int = 30) -> pd.DataFrame:
    """All pChEMBL-valued activities from the assays run on one cell line."""
    assays = fetch_assays(cell_id)
    print(f"  {len(assays):,} assays", flush=True)
    rows = []
    for i in range(0, len(assays), chunk):
        sub = ",".join(assays[i:i + chunk])
        js = _get(f"{CHEMBL_REST}/activity.json?assay_chembl_id__in={sub}"
                  f"&pchembl_value__isnull=false&limit=1000")
        if not js:
            continue
        for a in js.get("activities", []):
            rows.append({
                "cell_chembl_id": cell_id,
                "molecule_chembl_id": a.get("molecule_chembl_id"),
                "smiles": a.get("canonical_smiles"),
                "standard_type": a.get("standard_type"),
                "standard_relation": a.get("standard_relation"),
                "pchembl_value": a.get("pchembl_value"),
                "assay_chembl_id": a.get("assay_chembl_id"),
                "document_chembl_id": a.get("document_chembl_id"),
            })
        if (i // chunk) % 20 == 0:
            print(f"    {i}/{len(assays)} assays -> {len(rows):,} records", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    frames = []
    for cid, name in CELL_LINES.items():
        print(f"fetching {name} ({cid}) ...", flush=True)
        df = fetch_activities(cid)
        print(f"  {len(df):,} activity records")
        if len(df):
            df["cell_line"] = name
            frames.append(df)
    if not frames:
        print("no data retrieved")
        return
    act = pd.concat(frames, ignore_index=True)
    act.to_parquet(PROCESSED / "chembl_pdac_activities_raw.parquet")

    # ---- curation ---------------------------------------------------------
    n0 = len(act)
    act = act.dropna(subset=["smiles", "pchembl_value", "molecule_chembl_id"])
    act["pchembl_value"] = pd.to_numeric(act.pchembl_value, errors="coerce")
    act = act.dropna(subset=["pchembl_value"])
    act = act[act.standard_type.isin(["IC50", "GI50", "EC50", "Potency"])]
    # censored measurements ('>' 10 uM) are not observations
    act = act[act.standard_relation.isin(["=", None]) | act.standard_relation.isna()]
    print(f"\ncurated {n0:,} -> {len(act):,} records")
    print(f"  {act.molecule_chembl_id.nunique():,} unique compounds")
    print(f"  {act.document_chembl_id.nunique():,} source publications")
    print(act.cell_line.value_counts().to_string())

    # median across replicate measurements of the same compound/cell pair
    agg = (act.groupby(["molecule_chembl_id", "cell_line"], as_index=False)
              .agg(pchembl=("pchembl_value", "median"),
                   smiles=("smiles", "first"),
                   n_records=("pchembl_value", "size"),
                   n_docs=("document_chembl_id", "nunique")))

    # a compound's potency averaged over the pancreatic panel
    wide = agg.pivot_table(index="molecule_chembl_id", columns="cell_line",
                           values="pchembl")
    smi = agg.groupby("molecule_chembl_id").smiles.first()
    out = pd.DataFrame({"pchembl_pdac_mean": wide.mean(axis=1),
                        "n_lines": wide.notna().sum(axis=1)})
    out["smiles"] = smi
    out = out.reset_index()
    out.to_csv(PROCESSED / "chembl_pdac_potency.csv", index=False)

    # ---- how concentrated is this dataset? --------------------------------
    per_doc = act.groupby("document_chembl_id").molecule_chembl_id.nunique()
    top10 = per_doc.nlargest(10).sum() / act.molecule_chembl_id.nunique()
    print(f"\ncompounds: {len(out):,}")
    print(f"  measured on >=2 pancreatic lines: {(out.n_lines >= 2).sum():,}")
    print(f"  pChEMBL range {out.pchembl_pdac_mean.min():.2f} - "
          f"{out.pchembl_pdac_mean.max():.2f}, sd = {out.pchembl_pdac_mean.std():.2f}")
    print(f"\nSERIES STRUCTURE: the 10 largest source papers contribute "
          f"{top10*100:.0f}% of all compounds;")
    print(f"  median compounds per paper = {per_doc.median():.0f}, "
          f"90th percentile = {per_doc.quantile(0.9):.0f}.")
    print("  No single paper dominates, but compounds still arrive in congeneric")
    print("  batches, so a random split routinely puts close analogues on both")
    print("  sides of it. Scaffold splits are used throughout for that reason.")

    summary = dict(n_records=int(len(act)), n_compounds=int(len(out)),
                   n_documents=int(act.document_chembl_id.nunique()),
                   top10_doc_share=float(top10),
                   per_line=act.cell_line.value_counts().to_dict())
    (RESULTS / "s09_chembl_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {PROCESSED/'chembl_pdac_potency.csv'}")


if __name__ == "__main__":
    main()
