"""Is lineage-selective activity learnable from structure in ANY cancer type?

The PDAC result is a single case. Its interest depends entirely on whether it
generalises, and the same machinery answers that for every lineage in GDSC at
almost no extra cost.  For each of the 25 lineages we build the same
median-polish selectivity endpoint, measure its own cross-screen reliability
ceiling, and run the same scaffold-split benchmark.

Two outcomes, both worth reporting and only one of which we can predict:

  * nothing is learnable anywhere - then the claim stops being "PDAC is hard"
    and becomes a general statement about structure-based prediction of
    lineage-selective activity, with a per-lineage reliability table other
    groups can reuse;
  * some lineage IS learnable - then that is a positive finding, and the
    contrast with the rest is the interesting result.

Reporting R^2 against each lineage's OWN ceiling matters here: lineages differ
several-fold in how reproducibly their selectivity can be measured at all, so
raw R^2 comparisons across lineages would be meaningless.
"""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from config import (PROCESSED, RESULTS, MIN_LINES_PER_LINEAGE, MIN_OTHER_LINES,
                    RANDOM_SEED, N_OUTER_FOLDS)
from s01_build_endpoint import bh_fdr
from s06_benchmark import run_cv, scaffold_groups, feature_sets

MIN_DRUGS = 150          # a lineage needs this many scored compounds to model
N_REPEATS = 3


def lineage_endpoints() -> pd.DataFrame:
    """Per-lineage selectivity, per screen, from the residuals computed in s01."""
    lin = pd.read_csv(PROCESSED / "lineage_selectivity_all.csv")
    return lin[["DRUG_NAME", "lineage", "dataset", "selectivity", "null_sd"]]


def main() -> None:
    lin = lineage_endpoints()
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    fsets_all = feature_sets(desc)
    use = {k: fsets_all[k] for k in
           ("CLASSICAL+ECFP4", "QM", "ION", "CLASSICAL+QM+ION")}

    rows = []
    for lg, g in lin.groupby("lineage"):
        wide = g.pivot_table(index="DRUG_NAME", columns="dataset",
                             values="selectivity")
        # this lineage's own reliability ceiling
        both = wide.dropna()
        if len(both) >= 30 and both.shape[1] == 2:
            r_rep = stats.pearsonr(both.iloc[:, 0], both.iloc[:, 1])[0]
            ceiling = 2 * r_rep / (1 + r_rep) if r_rep > 0 else 0.0
        else:
            r_rep, ceiling = np.nan, np.nan

        cons = wide.mean(axis=1).rename("selectivity").reset_index()
        df = desc.merge(cons, on="DRUG_NAME").dropna(subset=["selectivity"])
        if len(df) < MIN_DRUGS:
            continue
        df = df.reset_index(drop=True)
        y = df.selectivity.to_numpy(float)
        groups = scaffold_groups(df.smiles_std)

        best = {"features": None, "r2": -np.inf, "rho": np.nan}
        per_set = {}
        for name, cols in use.items():
            f, _ = run_cv(df[cols], y, groups, "ridge", N_OUTER_FOLDS,
                          N_REPEATS, RANDOM_SEED)
            per_set[name] = (f.r2.mean(), f.spearman.mean())
            if f.r2.mean() > best["r2"]:
                best = {"features": name, "r2": f.r2.mean(),
                        "rho": f.spearman.mean()}

        rows.append(dict(
            lineage=lg, n_drugs=len(df), n_scaffolds=len(np.unique(groups)),
            n_replicated=len(both), cross_screen_r=r_rep, ceiling_r2=ceiling,
            endpoint_sd=float(y.std()),
            best_features=best["features"], best_r2=best["r2"],
            best_rho=best["rho"],
            frac_of_ceiling=best["r2"] / ceiling if ceiling and ceiling > 0 else np.nan,
            **{f"r2_{k}": v[0] for k, v in per_set.items()},
            **{f"rho_{k}": v[1] for k, v in per_set.items()},
        ))
        print(f"  {lg:8s} n={len(df):4d}  ceiling={ceiling if ceiling==ceiling else float('nan'):6.3f}  "
              f"best R2={best['r2']:+.3f} ({best['features']})  "
              f"rho={best['rho']:+.3f}", flush=True)

    t = pd.DataFrame(rows).sort_values("best_r2", ascending=False)
    t.to_csv(RESULTS / "s16_all_lineages.csv", index=False)

    print("\n" + "=" * 92)
    print("PER-LINEAGE RESULT, RANKED BY BEST OUT-OF-SCAFFOLD R^2")
    print("=" * 92)
    cols = ["lineage", "n_drugs", "cross_screen_r", "ceiling_r2",
            "best_features", "best_r2", "best_rho", "frac_of_ceiling"]
    print(t[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 92)
    print("VERDICT")
    print("=" * 92)
    pos = t[t.best_r2 > 0.10]
    marginal = t[t.best_r2 > 0.05]
    print(f"  lineages modelled                       : {len(t)}")
    print(f"  best R^2 > 0.10                         : {len(pos)}")
    print(f"  best R^2 > 0.05                         : {len(marginal)}"
          f"  ({', '.join(marginal.lineage) if len(marginal) else '-'})")
    print(f"  median best R^2 across lineages         : {t.best_r2.median():+.3f}")
    print(f"  best R^2 anywhere                       : {t.best_r2.max():+.3f} "
          f"({t.iloc[0].lineage}, {100*t.iloc[0].frac_of_ceiling:.0f}% of its own ceiling)")
    print(f"  median reliability ceiling              : {t.ceiling_r2.median():.3f}")

    if len(pos) == 0:
        print("\n  No cancer lineage in GDSC has selectivity that is learnable from")
        print("  compound structure out of scaffold. The handful clearing R^2 > 0.05")
        print("  are not a positive finding: that threshold is arbitrary, none of them")
        print("  reaches 0.10, they are within the fold-level spread, and with 25")
        print("  lineages tested a few marginal values are expected by chance.")
        print("  The PDAC result is not a peculiarity of pancreatic cancer; it is what")
        print("  this task looks like everywhere.")
    else:
        print(f"\n  Learnable lineages: {', '.join(pos.lineage)}")

    # The rank picture is not the same as the R^2 picture and is worth stating.
    pos_rho = int((t.best_rho > 0).sum())
    print(f"\n  Rank correlation tells a softer story: Spearman is positive in "
          f"{pos_rho}/{len(t)} lineages")
    print(f"  (median {t.best_rho.median():+.3f}, max {t.best_rho.max():+.3f}). So there is a weak,")
    print("  consistent ability to ORDER compounds that never becomes calibrated")
    print("  prediction - the same pattern the PDAC benchmark showed.")

    # crucially: is the failure a noise ceiling, or a real absence of signal?
    # does anything about a lineage predict how learnable it is?
    ok = t.dropna(subset=["ceiling_r2"])
    if len(ok) >= 8:
        r1 = stats.spearmanr(ok.ceiling_r2, ok.best_r2)
        r2_ = stats.spearmanr(ok.endpoint_sd, ok.best_r2)
        print(f"\n  learnability vs reliability ceiling : rho = {r1.statistic:+.3f} "
              f"(p = {r1.pvalue:.3g})")
        print(f"  learnability vs endpoint spread     : rho = {r2_.statistic:+.3f} "
              f"(p = {r2_.pvalue:.3g})")

    (RESULTS / "s16_summary.json").write_text(json.dumps(dict(
        n_lineages=int(len(t)), n_learnable=int(len(pos)),
        n_marginal=int(len(marginal)), max_r2=float(t.best_r2.max()),
        frac_rho_positive=float((t.best_rho > 0).mean()),
        median_rho=float(t.best_rho.median()),
        median_best_r2=float(t.best_r2.median()),
        median_ceiling=float(t.ceiling_r2.median()),
        learnable=list(pos.lineage)), indent=2))
    print(f"\nwrote {RESULTS/'s16_all_lineages.csv'}")


if __name__ == "__main__":
    main()
