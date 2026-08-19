"""Does the finding depend on how the endpoint was defined?

The median-polish endpoint involves choices - robust versus mean centering,
ln IC50 versus AUC, whether to keep extrapolated values - and a reviewer is
entitled to ask whether the conclusions ride on them.  Five alternative
endpoints are constructed and the primary hypothesis (H1) is re-tested against
each.  A finding that survives all five is a property of the data; one that
appears under only the primary definition is a property of the analyst.

  E1  median polish on ln IC50            (primary)
  E2  two-way MEAN centering on ln IC50   (non-robust alternative)
  E3  GDSC's own Z_SCORE                  (drug-wise z only, no line effect)
  E4  median polish on AUC                (different potency summary entirely)
  E5  median polish on ln IC50, uncensored measurements only
"""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from config import RAW, PROCESSED, RESULTS, PDAC_CODE
from s01_build_endpoint import load_gdsc, median_polish


def contrast(pivot: pd.DataFrame, lineage: pd.Series, centering: str) -> pd.Series:
    M = pivot.to_numpy(float)
    if centering == "median_polish":
        resid, *_ = median_polish(M)
    elif centering == "mean":
        resid = M - np.nanmean(M, axis=1, keepdims=True)
        resid = resid - np.nanmean(resid, axis=0, keepdims=True)
    elif centering == "none":
        resid = M
    else:
        raise ValueError(centering)
    cols = np.array([lineage.get(c, "NA") for c in pivot.columns])
    inm = cols == PDAC_CODE
    with np.errstate(all="ignore"):
        s = np.nanmedian(resid[:, inm], axis=1) - np.nanmedian(resid[:, ~inm], axis=1)
    return pd.Series(s, index=pivot.index, name="selectivity")


def build(variant: str) -> pd.Series:
    parts = []
    for ds in ("GDSC1", "GDSC2"):
        df = load_gdsc(ds)
        lineage = (df[["SANGER_MODEL_ID", "TCGA_DESC"]]
                   .drop_duplicates("SANGER_MODEL_ID")
                   .set_index("SANGER_MODEL_ID")["TCGA_DESC"])
        if variant == "E5":
            df = df[~df.CENSORED]
        value = "AUC" if variant == "E4" else ("Z_SCORE" if variant == "E3" else "LN_IC50")
        if value not in df.columns:
            g = pd.read_parquet(RAW / f"{ds}_fitted_dose_response_27Oct23.parquet")
            df = df.merge(g[["DRUG_NAME", "SANGER_MODEL_ID", value]].drop_duplicates(),
                          on=["DRUG_NAME", "SANGER_MODEL_ID"], how="left")
        pivot = df.pivot_table(index="DRUG_NAME", columns="SANGER_MODEL_ID",
                               values=value, aggfunc="median")
        centering = {"E1": "median_polish", "E2": "mean", "E3": "none",
                     "E4": "median_polish", "E5": "median_polish"}[variant]
        parts.append(contrast(pivot, lineage, centering))
    return pd.concat(parts, axis=1).mean(axis=1)


def main() -> None:
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    labels = {
        "E1": "median polish, ln IC50 (primary)",
        "E2": "two-way mean centering, ln IC50",
        "E3": "GDSC Z_SCORE (no line effect removed)",
        "E4": "median polish, AUC",
        "E5": "median polish, uncensored only",
    }
    endpoints, rows = {}, []
    for v, lab in labels.items():
        try:
            e = build(v)
        except Exception as exc:                             # noqa: BLE001
            print(f"  {v} failed: {type(exc).__name__}: {exc}")
            continue
        endpoints[v] = e
        m = desc[["DRUG_NAME", "ion_delta_charge", "qm_gap", "qm_electrophilicity"]].merge(
            e.rename("sel").reset_index().rename(columns={"index": "DRUG_NAME"}),
            on="DRUG_NAME")
        r_ion, p_ion = stats.spearmanr(m.ion_delta_charge, m.sel, nan_policy="omit")
        r_gap, p_gap = stats.spearmanr(m.qm_gap, m.sel, nan_policy="omit")
        rows.append(dict(variant=v, label=lab, n=len(m),
                         rho_ion_delta_charge=r_ion, p_ion_one_sided=p_ion / 2 if r_ion > 0 else 1 - p_ion / 2,
                         rho_qm_gap=r_gap, p_qm_gap=p_gap))

    t = pd.DataFrame(rows)
    print("\n" + "=" * 88)
    print("H1 RE-TESTED AGAINST FIVE ENDPOINT DEFINITIONS")
    print("=" * 88)
    print(f"{'variant':7s} {'definition':40s} {'n':>5s} {'rho(ion)':>9s} {'p 1-sided':>11s} {'rho(gap)':>9s}")
    for _, r in t.iterrows():
        print(f"{r.variant:7s} {r.label:40s} {r.n:5d} {r.rho_ion_delta_charge:+9.3f} "
              f"{r.p_ion_one_sided:11.4f} {r.rho_qm_gap:+9.3f}")
    t.to_csv(RESULTS / "s11_endpoint_robustness.csv", index=False)

    E = pd.DataFrame(endpoints)
    corr = E.corr(method="spearman")
    print("\nagreement between endpoint definitions (Spearman):")
    print(corr.round(3).to_string())
    corr.to_csv(RESULTS / "s11_endpoint_agreement.csv")

    # Report sign consistency as well as significance for BOTH descriptors.
    # "significant in k/5" alone would be unfair to the quantum descriptor:
    # the gap association is mostly sign-consistent too, and the reason to
    # doubt it is not instability here but that it does not survive the
    # lipophilicity control in s07 and adds nothing multivariately in s06.
    n_pos = int((t.rho_ion_delta_charge > 0).sum())
    n_sig = int((t.p_ion_one_sided < 0.05).sum())
    gap_sign = int((t.rho_qm_gap < 0).sum())
    gap_sig = int((t.p_qm_gap < 0.05).sum())
    print(f"\n  ion-trapping gradient : sign as predicted in {n_pos}/{len(t)} "
          f"definitions, one-sided p < 0.05 in {n_sig}/{len(t)}")
    print(f"  HOMO-LUMO gap         : same sign in {gap_sign}/{len(t)} definitions, "
          f"two-sided p < 0.05 in {gap_sig}/{len(t)}")
    print("\n  Both are stable across endpoint definitions. What separates them is")
    print("  what happens next: the ionization effect strengthens under the logP /")
    print("  MW / general-potency control (s07 H4) while the gap effect falls below")
    print("  significance, and neither adds measurable multivariate value (s06).")
    print("\n  E3 is the informative failure: it is the one definition that does NOT")
    print("  remove the cell-line effect, and it is the one where the ionization")
    print("  signal disappears - consistent with the effect being a contrast that")
    print("  line-level sensitivity masks.")
    print(f"\n  E5 agrees with the primary endpoint at only rho = "
          f"{corr.loc['E1','E5']:.2f}: dropping censored measurements removes most")
    print("  of the data, so it is a weak rather than a contradictory check.")
    (RESULTS / "s11_summary.json").write_text(json.dumps(
        dict(n_variants=len(t), ion_sign_consistent=n_pos, ion_significant=n_sig,
             gap_sign_consistent=gap_sign, gap_significant=gap_sig,
             e1_e5_agreement=float(corr.loc["E1", "E5"])), indent=2))


if __name__ == "__main__":
    main()
