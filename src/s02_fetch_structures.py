"""Resolve GDSC drug names to structures via PubChem PUG-REST.

GDSC ships compound names and synonyms but no structures, so every structure
used downstream is resolved here and cached.  Resolution is attempted against
the primary name first, then each synonym, and every hit is recorded with the
string that resolved it so the mapping stays auditable.
"""
from __future__ import annotations

import json, time, sys
import pandas as pd
import requests

from config import RAW, PROCESSED, PUBCHEM_REST

CACHE = PROCESSED / "pubchem_cache.json"
SLEEP = 0.22          # PubChem asks for <= 5 requests/second


def _get(url: str, retries: int = 3):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.json()
        except Exception:                                    # noqa: BLE001
            if attempt == retries - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def resolve(name: str):
    """name -> dict(cid, smiles, inchikey) or None."""
    safe = requests.utils.quote(name, safe="")
    js = _get(f"{PUBCHEM_REST}/compound/name/{safe}/property/"
              f"ConnectivitySMILES,InChIKey,MolecularFormula/JSON")
    if js is None:
        js = _get(f"{PUBCHEM_REST}/compound/name/{safe}/property/"
                  f"CanonicalSMILES,InChIKey,MolecularFormula/JSON")
    if not js:
        return None
    try:
        p = js["PropertyTable"]["Properties"][0]
    except (KeyError, IndexError):
        return None
    smi = p.get("ConnectivitySMILES") or p.get("CanonicalSMILES") or p.get("SMILES")
    if not smi:
        return None
    return {"cid": p.get("CID"), "smiles": smi,
            "inchikey": p.get("InChIKey"), "formula": p.get("MolecularFormula")}


def main() -> None:
    comp = pd.read_csv(RAW / "screened_compounds_rel_8.5.csv")
    sel = pd.read_csv(PROCESSED / "pdac_selectivity_consensus.csv")
    wanted = sorted(set(sel.DRUG_NAME))
    print(f"resolving {len(wanted)} GDSC drug names")

    syn = {}
    for _, row in comp.iterrows():
        names = [row.DRUG_NAME]
        if isinstance(row.SYNONYMS, str):
            names += [s.strip() for s in row.SYNONYMS.split(",") if s.strip()]
        syn.setdefault(row.DRUG_NAME, [])
        for n in names:
            if n not in syn[row.DRUG_NAME]:
                syn[row.DRUG_NAME].append(n)

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rows, misses = [], []
    for i, drug in enumerate(wanted, 1):
        if drug in cache:
            hit = cache[drug]
        else:
            hit = None
            for cand in syn.get(drug, [drug]):
                hit = resolve(cand)
                time.sleep(SLEEP)
                if hit:
                    hit["resolved_from"] = cand
                    break
            cache[drug] = hit
            if i % 25 == 0:
                CACHE.write_text(json.dumps(cache))
                print(f"  {i}/{len(wanted)}  hits={sum(v is not None for v in cache.values())}",
                      flush=True)
        if hit:
            rows.append({"DRUG_NAME": drug, **hit})
        else:
            misses.append(drug)

    CACHE.write_text(json.dumps(cache))
    out = pd.DataFrame(rows)
    out.to_csv(PROCESSED / "gdsc_structures.csv", index=False)
    print(f"\nresolved {len(out)}/{len(wanted)} "
          f"({len(out)/len(wanted)*100:.1f}%); {len(misses)} unresolved")
    print("unresolved sample:", misses[:25])


if __name__ == "__main__":
    main()
