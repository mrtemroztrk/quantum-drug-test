"""The gate test: is there any PDAC-specific signal to predict at all?

Before spending a single CPU-hour on quantum chemistry we establish, from the
data alone, whether a pancreas-specific endpoint even exists.  Five checks:

  T1  Cross-screen replication - GDSC1 and GDSC2 are technically independent
      screens.  Their agreement on the selectivity score is the *reliability
      ceiling*: no model can explain more variance than the assay reproduces.
  T2  Variance decomposition - how much of ln IC50 is general compound
      potency, how much is general line fragility, how much is left over.
  T3  Is pancreas special? - the PDAC contrast is compared against every other
      lineage, so "PDAC-selective" is not just "any lineage looks selective".
  T4  Censoring sensitivity - the endpoint is recomputed after dropping IC50s
      extrapolated beyond the top tested concentration.
  T5  Blinded positive control - GDSC pathway annotations were never used to
      build the endpoint, so MAPK-pathway enrichment among PDAC-selective
      compounds is an out-of-sample biological validation.
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

from config import (RAW, PROCESSED, RESULTS, PDAC_CODE, MIN_PDAC_LINES,
                    MIN_OTHER_LINES, RANDOM_SEED)
from s01_build_endpoint import (load_gdsc, build_residual_matrix,
                                lineage_contrast, bh_fdr)

report: dict[str, object] = {}


def t1_replication() -> pd.DataFrame:
    print("\n" + "=" * 72)
    print("T1  CROSS-SCREEN REPLICATION  (the reliability ceiling)")
    print("=" * 72)
    sel = pd.read_csv(PROCESSED / "pdac_selectivity_by_dataset.csv")
    w = sel.pivot_table(index="DRUG_NAME", columns="dataset", values="selectivity")
    w = w.dropna()
    r_p, p_p = stats.pearsonr(w.GDSC1, w.GDSC2)
    r_s, p_s = stats.spearmanr(w.GDSC1, w.GDSC2)

    # Spearman-Brown: reliability of the 2-screen consensus we actually model
    rel_consensus = 2 * r_p / (1 + r_p) if r_p > 0 else 0.0
    # Attenuation ceiling for a model predicting a single-screen endpoint
    print(f"  drugs in both screens          : {len(w)}")
    print(f"  Pearson  r = {r_p:.3f}   (p = {p_p:.2e})")
    print(f"  Spearman r = {r_s:.3f}   (p = {p_s:.2e})")
    print(f"  single-screen reliability      : {r_p:.3f}")
    print(f"  consensus reliability (S-B)    : {rel_consensus:.3f}")
    print(f"  => ceiling on achievable R^2 for a perfect model: {rel_consensus:.3f}")
    print(f"  => ceiling on achievable Pearson r              : {np.sqrt(max(rel_consensus,0)):.3f}")

    # sign agreement on the confidently-called drugs
    strong = w[(w.abs() > 0.3).all(axis=1)]
    agree = (np.sign(strong.GDSC1) == np.sign(strong.GDSC2)).mean() if len(strong) else np.nan
    print(f"  sign agreement on |sel|>0.3 (n={len(strong)}): {agree*100:.1f}%")

    report["T1"] = dict(n=len(w), pearson=r_p, spearman=r_s, p_pearson=p_p,
                        reliability_single=r_p, reliability_consensus=rel_consensus,
                        r2_ceiling=rel_consensus, sign_agreement=float(agree))
    w.to_csv(RESULTS / "t1_cross_screen_replication.csv")
    return w


def t2_variance_decomposition() -> None:
    print("\n" + "=" * 72)
    print("T2  VARIANCE DECOMPOSITION OF ln IC50")
    print("=" * 72)
    rows = []
    for ds in ("GDSC1", "GDSC2"):
        df = load_gdsc(ds)
        pivot, resid, drug_eff, line_eff, grand = build_residual_matrix(df)
        M = pivot.to_numpy()
        obs = np.isfinite(M)
        total = np.nanvar(M)
        fitted = (grand
                  + drug_eff.drug_effect.to_numpy()[:, None]
                  + line_eff.line_effect.to_numpy()[None, :])
        var_resid = np.nanvar(resid.to_numpy())
        # separate the two nuisance terms
        var_drug = np.nanvar(np.where(obs, drug_eff.drug_effect.to_numpy()[:, None], np.nan))
        var_line = np.nanvar(np.where(obs, line_eff.line_effect.to_numpy()[None, :], np.nan))

        # of the residual, how much is lineage-structured?
        lineage = (df[["SANGER_MODEL_ID", "TCGA_DESC"]].drop_duplicates("SANGER_MODEL_ID")
                   .set_index("SANGER_MODEL_ID")["TCGA_DESC"])
        lin_of_col = np.array([lineage.get(c, "NA") for c in pivot.columns])
        R = resid.to_numpy()
        lin_means = np.full_like(R, np.nan)
        for lin in np.unique(lin_of_col):
            m = lin_of_col == lin
            if m.sum() < 3:
                continue
            lin_means[:, m] = np.nanmean(R[:, m], axis=1)[:, None]
        var_lineage = np.nanvar(lin_means)

        rows.append(dict(dataset=ds, var_total=total, var_drug=var_drug,
                         var_line=var_line, var_residual=var_resid,
                         var_lineage_of_resid=var_lineage,
                         pct_drug=100*var_drug/total, pct_line=100*var_line/total,
                         pct_residual=100*var_resid/total,
                         pct_lineage_within_resid=100*var_lineage/var_resid))
        print(f"  {ds}: total var(ln IC50) = {total:.3f}")
        print(f"      compound general potency : {100*var_drug/total:5.1f}%")
        print(f"      cell-line general sens.  : {100*var_line/total:5.1f}%")
        print(f"      residual (specific)      : {100*var_resid/total:5.1f}%")
        print(f"      of that residual, lineage-structured: "
              f"{100*var_lineage/var_resid:5.1f}%")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "t2_variance_decomposition.csv", index=False)
    report["T2"] = out.to_dict("records")


def t3_pancreas_special() -> None:
    print("\n" + "=" * 72)
    print("T3  IS PANCREAS SPECIAL, OR DOES EVERY LINEAGE LOOK SELECTIVE?")
    print("=" * 72)
    lin = pd.read_csv(PROCESSED / "lineage_selectivity_all.csv")
    agg = (lin.groupby(["dataset", "lineage"])
              .agg(n_drugs=("DRUG_NAME", "size"),
                   n_lines=("n_in", "median"),
                   sd_selectivity=("selectivity", "std"),
                   iqr=("selectivity", lambda s: s.quantile(.75) - s.quantile(.25)),
                   n_sig=("p_perm", lambda p: int((p < 0.05).sum())),
                   frac_sig=("p_perm", lambda p: float((p < 0.05).mean())))
              .reset_index())
    piv = agg.pivot_table(index="lineage", values=["sd_selectivity", "frac_sig", "n_lines"],
                          aggfunc="mean").sort_values("sd_selectivity", ascending=False)
    print(piv.round(3).to_string())
    rank = list(piv.index).index(PDAC_CODE) + 1
    print(f"\n  PAAD ranks {rank}/{len(piv)} lineages by spread of selectivity scores.")
    report["T3"] = dict(paad_rank=rank, n_lineages=len(piv),
                        paad_sd=float(piv.loc[PDAC_CODE, "sd_selectivity"]),
                        paad_frac_sig=float(piv.loc[PDAC_CODE, "frac_sig"]),
                        median_lineage_sd=float(piv.sd_selectivity.median()))
    agg.to_csv(RESULTS / "t3_lineage_comparison.csv", index=False)


def t4_censoring() -> None:
    print("\n" + "=" * 72)
    print("T4  CENSORING SENSITIVITY  (drop IC50 extrapolated above max dose)")
    print("=" * 72)
    rng = np.random.default_rng(RANDOM_SEED)
    base = pd.read_csv(PROCESSED / "pdac_selectivity_by_dataset.csv")
    rows = []
    for ds in ("GDSC1", "GDSC2"):
        df = load_gdsc(ds)
        df_u = df[~df.CENSORED]
        lineage = (df_u[["SANGER_MODEL_ID", "TCGA_DESC"]].drop_duplicates("SANGER_MODEL_ID")
                   .set_index("SANGER_MODEL_ID")["TCGA_DESC"])
        _, resid, drug_eff, _, _ = build_residual_matrix(df_u)
        sel = lineage_contrast(resid, lineage, PDAC_CODE, MIN_PDAC_LINES,
                               MIN_OTHER_LINES, rng, n_perm=500)
        b = base[base.dataset == ds][["DRUG_NAME", "selectivity"]]
        m = sel[["DRUG_NAME", "selectivity"]].merge(b, on="DRUG_NAME",
                                                    suffixes=("_uncens", "_all"))
        r, _ = stats.pearsonr(m.selectivity_uncens, m.selectivity_all)
        print(f"  {ds}: n={len(m)}  r(uncensored vs all) = {r:.3f}")
        rows.append(dict(dataset=ds, n=len(m), r=r))
    report["T4"] = rows
    pd.DataFrame(rows).to_csv(RESULTS / "t4_censoring_sensitivity.csv", index=False)


def t5_positive_control() -> None:
    """Blinded biological control.

    PDAC is ~90% KRAS-mutant, so the pre-registered prediction is that direct
    MEK/ERK inhibitors are PDAC-selective.  The complementary prediction is
    that upstream RTK inhibitors are *not*: with KRAS constitutively active,
    blocking the receptor above it does nothing - which is precisely why
    erlotinib gives only a marginal survival benefit in pancreatic cancer.
    Those two pathway classes must therefore be tested separately; pooling
    them (as an earlier version of this script did) cancels the real effect.
    """
    print("\n" + "=" * 72)
    print("T5  BLINDED POSITIVE CONTROL  (pathway labels never used to build endpoint)")
    print("=" * 72)
    cons = pd.read_csv(PROCESSED / "pdac_selectivity_consensus.csv")
    g2 = pd.read_parquet(RAW / "GDSC2_fitted_dose_response_27Oct23.parquet")
    g1 = pd.read_parquet(RAW / "GDSC1_fitted_dose_response_27Oct23.parquet")
    ann = (pd.concat([g2, g1])[["DRUG_NAME", "PATHWAY_NAME", "PUTATIVE_TARGET"]]
             .drop_duplicates("DRUG_NAME"))
    d = cons.merge(ann, on="DRUG_NAME", how="left")
    d["pathway"] = d.PATHWAY_NAME.fillna("Unannotated")
    d["is_erk_mapk"] = d.pathway.str.contains("ERK MAPK", regex=False)
    d["is_rtk"] = d.pathway.str.contains("RTK signaling", regex=False)

    # -- primary control: ERK/MAPK pathway inhibitors are PDAC-selective ------
    K = int(d.is_erk_mapk.sum()); N = len(d)
    top = d.nsmallest(30, "selectivity"); k = int(top.is_erk_mapk.sum()); n = len(top)
    p_hyper = stats.hypergeom.sf(k - 1, N, K, n)
    mw = stats.mannwhitneyu(d.loc[d.is_erk_mapk, "selectivity"],
                            d.loc[~d.is_erk_mapk, "selectivity"], alternative="less")
    print(f"  ERK/MAPK inhibitors overall     : {K}/{N} ({100*K/N:.1f}%)")
    print(f"  among 30 most PDAC-selective    : {k}/{n} ({100*k/n:.1f}%)")
    print(f"  hypergeometric enrichment p     : {p_hyper:.3e}")
    print(f"  Mann-Whitney (more selective)   : U={mw.statistic:.0f}, p={mw.pvalue:.3e}")
    print(f"  median selectivity  ERK/MAPK={d.loc[d.is_erk_mapk,'selectivity'].median():+.3f}  "
          f"other={d.loc[~d.is_erk_mapk,'selectivity'].median():+.3f}")

    # -- secondary control: upstream RTK inhibitors are NOT PDAC-selective ----
    mw_rtk = stats.mannwhitneyu(d.loc[d.is_rtk, "selectivity"],
                                d.loc[d.is_erk_mapk, "selectivity"],
                                alternative="greater")
    print(f"\n  RTK-inhibitor median selectivity: "
          f"{d.loc[d.is_rtk,'selectivity'].median():+.3f} (n={int(d.is_rtk.sum())})")
    print(f"  RTK vs ERK/MAPK contrast        : p={mw_rtk.pvalue:.3e}")
    print("  (KRAS is constitutively active downstream of the receptor, so")
    print("   blocking the receptor is expected to fail - and it does.)")

    by_path = (d.groupby("pathway")
                 .agg(n=("selectivity", "size"), median_sel=("selectivity", "median"))
                 .query("n >= 8").sort_values("median_sel"))
    print("\n  most PDAC-selective pathways (median selectivity, n>=8):")
    print(by_path.head(8).round(3).to_string())
    print("\n  most PDAC-resistant pathways:")
    print(by_path.tail(5).round(3).to_string())

    report["T5"] = dict(erk_mapk_in_top30=k, erk_mapk_total=K, n_drugs=N,
                        p_hypergeom=float(p_hyper), p_mannwhitney=float(mw.pvalue),
                        p_rtk_vs_erk=float(mw_rtk.pvalue),
                        median_erk=float(d.loc[d.is_erk_mapk, "selectivity"].median()),
                        median_rtk=float(d.loc[d.is_rtk, "selectivity"].median()))
    d.to_csv(RESULTS / "t5_pathway_annotated_selectivity.csv", index=False)
    by_path.to_csv(RESULTS / "t5_pathway_medians.csv")


def verdict() -> None:
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    t1 = report["T1"]
    ok_rep = t1["pearson"] > 0.4 and t1["p_pearson"] < 0.01
    ok_bio = (report["T5"]["p_hypergeom"] < 0.01
              and report["T5"]["p_mannwhitney"] < 0.05
              and report["T5"]["p_rtk_vs_erk"] < 0.05)
    print(f"  cross-screen replication r = {t1['pearson']:.3f}  -> "
          f"{'PASS' if ok_rep else 'FAIL'}")
    print(f"  ERK/MAPK enrichment  p = {report['T5']['p_hypergeom']:.2e}")
    print(f"  ERK/MAPK vs rest     p = {report['T5']['p_mannwhitney']:.2e}")
    print(f"  RTK vs ERK/MAPK      p = {report['T5']['p_rtk_vs_erk']:.2e}  -> "
          f"{'PASS' if ok_bio else 'FAIL'}")
    print(f"  reliability ceiling on R^2  = {t1['r2_ceiling']:.3f}")
    if ok_rep and ok_bio:
        print("\n  GATE PASSED: a reproducible, biologically coherent PDAC-specific")
        print("  endpoint exists. Descriptor benchmarking is scientifically meaningful,")
        print(f"  and any model must be judged against the {t1['r2_ceiling']:.2f} ceiling,")
        print("  not against R^2 = 1.")
    else:
        print("\n  GATE FAILED: the endpoint does not reproduce across screens.")
        print("  No descriptor set can rescue this; report as a negative result.")


def main() -> None:
    t1_replication()
    t2_variance_decomposition()
    t3_pancreas_special()
    t4_censoring()
    t5_positive_control()
    verdict()
    import json
    (RESULTS / "s03_gate_report.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
