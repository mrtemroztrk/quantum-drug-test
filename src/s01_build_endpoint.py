"""Build the PDAC-selectivity endpoint from GDSC dose-response data.

The scientific problem this script exists to solve
-------------------------------------------------
Raw potency (LN_IC50) against a pancreatic cell line is dominated by two
nuisance effects that have nothing to do with pancreatic biology:

  1. *General compound cytotoxicity*  - a microtubule poison is potent on
     every line in the panel, so "active on MIA-PaCa-2" mostly means
     "active on anything".
  2. *General cell-line sensitivity*  - some lines are intrinsically fragile
     (fast doubling, low efflux) and score low IC50 for most compounds.

Any model trained on raw potency therefore learns "is this a cytotoxin?",
not "is this pancreas-selective?".  We remove both nuisance effects with a
NaN-tolerant **median polish** of the drug x cell-line matrix

        ln IC50[d, c] = mu + alpha[d] + beta[c] + residual[d, c]

and define the endpoint on the residuals:

        SELECTIVITY[d] = median(residual[d, PDAC]) - median(residual[d, other])

Negative values mean the compound is *more* potent on PDAC lines than its own
general potency and those lines' general sensitivity would predict.

GDSC1 and GDSC2 use different assay chemistries and are processed completely
independently, which lets s03 test whether the endpoint replicates across two
technically independent screens.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import (RAW, PROCESSED, RESULTS, PDAC_CODE, MIN_PDAC_LINES,
                    MIN_OTHER_LINES, MIN_LINES_PER_LINEAGE, RANDOM_SEED)

RMSE_MAX = 0.3          # GDSC's own recommended curve-quality cutoff


# --------------------------------------------------------------------- loading
def load_gdsc(dataset: str) -> pd.DataFrame:
    """Load one GDSC release and apply curve-quality QC."""
    src = {"GDSC1": "GDSC1_fitted_dose_response_27Oct23.xlsx",
           "GDSC2": "GDSC2_fitted_dose_response_27Oct23.xlsx"}[dataset]
    cache = RAW / src.replace(".xlsx", ".parquet")
    df = pd.read_parquet(cache) if cache.exists() else pd.read_excel(RAW / src)
    if not cache.exists():
        df.to_parquet(cache)

    n0 = len(df)
    df = df[df["WEBRELEASE"] == "Y"]
    df = df.dropna(subset=["LN_IC50", "SANGER_MODEL_ID", "DRUG_NAME", "TCGA_DESC"])
    df = df[df["RMSE"] <= RMSE_MAX]
    # An IC50 extrapolated above the top tested concentration is not an
    # observation, it is an extrapolation. Keep it but flag it so the
    # censoring-sensitivity analysis in s03 can drop it.
    df = df.assign(CENSORED=df["LN_IC50"] > np.log(df["MAX_CONC"]))
    df = df[df["TCGA_DESC"] != "UNCLASSIFIED"]
    print(f"  {dataset}: {n0:,} -> {len(df):,} rows after QC "
          f"({df.CENSORED.mean()*100:.1f}% censored), "
          f"{df.DRUG_NAME.nunique()} drugs x {df.SANGER_MODEL_ID.nunique()} lines")
    return df


# -------------------------------------------------------------- median polish
def median_polish(mat: np.ndarray, max_iter: int = 50, tol: float = 1e-6):
    """NaN-tolerant Tukey median polish.

    Returns (residual, row_effect, col_effect, grand). Robust to the heavy
    outliers and the ~50% missingness of a real drug-screening matrix, where an
    ordinary two-way mean fit would be dragged around by a handful of
    hypersensitive lines.
    """
    resid = mat.astype(float).copy()
    nr, nc = resid.shape
    row_eff = np.zeros(nr)
    col_eff = np.zeros(nc)
    grand = 0.0

    with np.errstate(all="ignore"):
        for _ in range(max_iter):
            rmed = np.nanmedian(resid, axis=1)
            rmed = np.nan_to_num(rmed)
            resid -= rmed[:, None]
            row_eff += rmed
            delta_c = np.nanmedian(col_eff) if nc else 0.0

            cmed = np.nanmedian(resid, axis=0)
            cmed = np.nan_to_num(cmed)
            resid -= cmed[None, :]
            col_eff += cmed
            delta_r = np.nanmedian(row_eff) if nr else 0.0

            # re-centre effects into the grand term so the fit is identifiable
            row_eff -= delta_r
            col_eff -= delta_c
            grand += delta_r + delta_c

            if abs(delta_r) + abs(delta_c) < tol and np.abs(rmed).max() < tol \
                    and np.abs(cmed).max() < tol:
                break
    return resid, row_eff, col_eff, grand


def build_residual_matrix(df: pd.DataFrame):
    """Pivot to drug x cell-line and remove additive drug / cell-line effects."""
    pivot = df.pivot_table(index="DRUG_NAME", columns="SANGER_MODEL_ID",
                           values="LN_IC50", aggfunc="median")
    resid, row_eff, col_eff, grand = median_polish(pivot.to_numpy())
    resid_df = pd.DataFrame(resid, index=pivot.index, columns=pivot.columns)
    effects = pd.DataFrame({"DRUG_NAME": pivot.index, "drug_effect": row_eff})
    line_eff = pd.DataFrame({"SANGER_MODEL_ID": pivot.columns, "line_effect": col_eff})
    return pivot, resid_df, effects, line_eff, grand


# ------------------------------------------------------------- selectivity
def lineage_contrast(resid_df: pd.DataFrame, line_lineage: pd.Series,
                     lineage: str, min_in: int, min_out: int,
                     rng: np.random.Generator, n_perm: int = 2000) -> pd.DataFrame:
    """Contrast residual potency inside vs outside one lineage, per drug."""
    in_cols = [c for c in resid_df.columns if line_lineage.get(c) == lineage]
    out_cols = [c for c in resid_df.columns if line_lineage.get(c) not in (lineage, None)]
    if len(in_cols) < min_in:
        return pd.DataFrame()

    A = resid_df[in_cols].to_numpy()
    B = resid_df[out_cols].to_numpy()
    n_in = np.sum(~np.isnan(A), axis=1)
    n_out = np.sum(~np.isnan(B), axis=1)

    with np.errstate(all="ignore"):
        med_in = np.nanmedian(A, axis=1)
        med_out = np.nanmedian(B, axis=1)
        mean_in = np.nanmean(A, axis=1)
        mean_out = np.nanmean(B, axis=1)
        sd_in = np.nanstd(A, axis=1, ddof=1)
        sd_out = np.nanstd(B, axis=1, ddof=1)

    selectivity = med_in - med_out
    # Welch t on the means, and Cohen's d on the pooled SD
    se = np.sqrt(sd_in**2 / np.maximum(n_in, 1) + sd_out**2 / np.maximum(n_out, 1))
    tstat = np.divide(mean_in - mean_out, se, out=np.full_like(se, np.nan), where=se > 0)
    pooled = np.sqrt(((n_in - 1) * sd_in**2 + (n_out - 1) * sd_out**2)
                     / np.maximum(n_in + n_out - 2, 1))
    cohen_d = np.divide(mean_in - mean_out, pooled,
                        out=np.full_like(pooled, np.nan), where=pooled > 0)

    # Permutation null: shuffle the lineage label across cell lines. This is the
    # honest null because it preserves each drug's residual distribution exactly.
    all_cols = in_cols + out_cols
    M = resid_df[all_cols].to_numpy()
    k = len(in_cols)
    null = np.empty((n_perm, M.shape[0]), dtype=float)
    for i in range(n_perm):
        idx = rng.permutation(M.shape[1])
        with np.errstate(all="ignore"):
            null[i] = (np.nanmedian(M[:, idx[:k]], axis=1)
                       - np.nanmedian(M[:, idx[k:]], axis=1))
    p_perm = (np.sum(np.abs(null) >= np.abs(selectivity)[None, :], axis=0) + 1) / (n_perm + 1)

    out = pd.DataFrame({
        "DRUG_NAME": resid_df.index,
        "lineage": lineage,
        "n_in": n_in, "n_out": n_out,
        "selectivity": selectivity,
        "t_welch": tstat,
        "cohen_d": cohen_d,
        "p_perm": p_perm,
        "null_sd": null.std(axis=0),
    })
    return out[(out.n_in >= min_in) & (out.n_out >= min_out)].copy()


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    n = pv.size
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


# -------------------------------------------------------------------- driver
def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)
    all_sel, all_resid, all_meta, lineage_tables = {}, {}, {}, []

    for dataset in ("GDSC1", "GDSC2"):
        print(f"\n=== {dataset} ===")
        df = load_gdsc(dataset)
        line_lineage = (df[["SANGER_MODEL_ID", "TCGA_DESC"]]
                        .drop_duplicates("SANGER_MODEL_ID")
                        .set_index("SANGER_MODEL_ID")["TCGA_DESC"])
        pivot, resid_df, drug_eff, line_eff, grand = build_residual_matrix(df)
        print(f"  matrix {pivot.shape}, density {np.isfinite(pivot.to_numpy()).mean()*100:.1f}%, "
              f"grand={grand:.3f}")

        sel = lineage_contrast(resid_df, line_lineage, PDAC_CODE,
                               MIN_PDAC_LINES, MIN_OTHER_LINES, rng)
        sel["q_perm"] = bh_fdr(sel["p_perm"].to_numpy())
        sel["dataset"] = dataset
        sel = sel.merge(drug_eff, on="DRUG_NAME", how="left")
        print(f"  PDAC selectivity estimated for {len(sel)} drugs; "
              f"{(sel.q_perm < 0.1).sum()} at FDR<0.10")
        all_sel[dataset] = sel
        all_resid[dataset] = resid_df
        all_meta[dataset] = dict(n_lines=pivot.shape[1], n_drugs=pivot.shape[0],
                                 grand=grand)

        # every lineage, so s03 can ask whether pancreas is unusual at all
        counts = line_lineage.value_counts()
        for lin in counts[counts >= MIN_LINES_PER_LINEAGE].index:
            t = lineage_contrast(resid_df, line_lineage, lin,
                                 MIN_LINES_PER_LINEAGE, MIN_OTHER_LINES,
                                 rng, n_perm=500)
            if len(t):
                t["dataset"] = dataset
                lineage_tables.append(t)

        resid_df.to_parquet(PROCESSED / f"residuals_{dataset}.parquet")
        drug_eff.to_csv(PROCESSED / f"drug_effects_{dataset}.csv", index=False)
        line_eff.to_csv(PROCESSED / f"line_effects_{dataset}.csv", index=False)
        df[["DRUG_NAME", "SANGER_MODEL_ID", "CELL_LINE_NAME", "TCGA_DESC",
            "LN_IC50", "AUC", "RMSE", "CENSORED"]].to_parquet(
            PROCESSED / f"qc_longform_{dataset}.parquet")

    sel_all = pd.concat(all_sel.values(), ignore_index=True)
    sel_all.to_csv(PROCESSED / "pdac_selectivity_by_dataset.csv", index=False)
    pd.concat(lineage_tables, ignore_index=True).to_csv(
        PROCESSED / "lineage_selectivity_all.csv", index=False)

    # consensus endpoint: inverse-variance weighted mean of the two screens
    w = sel_all.assign(wt=1.0 / np.maximum(sel_all.null_sd, 1e-6) ** 2)
    cons = (w.groupby("DRUG_NAME")
              .apply(lambda g: pd.Series({
                  "selectivity": np.average(g.selectivity, weights=g.wt),
                  "n_datasets": g.dataset.nunique(),
                  "min_p_perm": g.p_perm.min(),
                  "mean_cohen_d": g.cohen_d.mean(),
                  "drug_effect": g.drug_effect.mean(),
              }), include_groups=False)
              .reset_index())
    cons["q_perm"] = bh_fdr(cons["min_p_perm"].to_numpy())
    cons.to_csv(PROCESSED / "pdac_selectivity_consensus.csv", index=False)

    print(f"\nConsensus endpoint: {len(cons)} drugs "
          f"({(cons.n_datasets == 2).sum()} measured in both screens)")
    print("Most PDAC-selective (negative = potent on PDAC beyond expectation):")
    print(cons.nsmallest(12, "selectivity")[
        ["DRUG_NAME", "selectivity", "mean_cohen_d", "q_perm", "n_datasets"]
    ].to_string(index=False))
    print("\nMost PDAC-resistant:")
    print(cons.nlargest(8, "selectivity")[
        ["DRUG_NAME", "selectivity", "mean_cohen_d", "q_perm", "n_datasets"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
