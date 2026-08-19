"""What the standard study design would have reported, and why it is an illusion.

The published template for this kind of study is: take potency against a
pancreatic cell line, featurise, split randomly, report R^2 or AUC.  Arguing
that this template is confounded is less convincing than running it and showing
the number it produces, so that is what this script does.

A 2 x 2 design crosses the two choices that matter:

    endpoint : raw pancreatic potency        vs  cytotoxicity-corrected selectivity
    split    : random                        vs  Bemis-Murcko scaffold-grouped

and then applies the test that settles the question.  A model trained on raw
pancreatic potency is asked to predict potency on the *non-pancreatic* lines it
never saw.  If it does that just as well, it never learned anything pancreatic;
it learned which compounds are cytotoxic.  That is a direct measurement of the
confound, not an argument about it.
"""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score

from config import PROCESSED, RESULTS, RANDOM_SEED, PDAC_CODE, N_OUTER_FOLDS
from s06_benchmark import make_model, scaffold_groups, feature_sets


def build_endpoints() -> pd.DataFrame:
    """Raw pancreatic potency and non-pancreatic potency, per compound."""
    frames = []
    for ds in ("GDSC1", "GDSC2"):
        q = pd.read_parquet(PROCESSED / f"qc_longform_{ds}.parquet")
        q["dataset"] = ds
        frames.append(q)
    lf = pd.concat(frames, ignore_index=True)
    pdac = (lf[lf.TCGA_DESC == PDAC_CODE].groupby("DRUG_NAME")
              .LN_IC50.median().rename("potency_pdac"))
    other = (lf[lf.TCGA_DESC != PDAC_CODE].groupby("DRUG_NAME")
               .LN_IC50.median().rename("potency_other"))
    return pd.concat([pdac, other], axis=1).reset_index()


def cv_score(X, y, groups, kind, split, seed=RANDOM_SEED):
    """One repeat of 10-fold CV under the requested split; returns R^2 and OOF."""
    n = len(y)
    oof = np.full(n, np.nan)
    if split == "scaffold":
        rng = np.random.default_rng(seed)
        uniq = np.unique(groups)
        remap = dict(zip(uniq, rng.permutation(len(uniq))))
        g = np.array([remap[v] for v in groups])
        splitter = GroupKFold(n_splits=N_OUTER_FOLDS).split(X, y, groups=g)
    else:
        splitter = KFold(n_splits=N_OUTER_FOLDS, shuffle=True,
                         random_state=seed).split(X)
    scores = []
    for tr, te in splitter:
        m = make_model(kind, seed)
        m.fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])
        oof[te] = p
        scores.append(r2_score(y[te], p))
    return float(np.mean(scores)), oof


def main() -> None:
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    sel = pd.read_csv(PROCESSED / "pdac_selectivity_consensus.csv")
    ends = build_endpoints()
    df = desc.merge(sel, on="DRUG_NAME").merge(ends, on="DRUG_NAME").dropna(
        subset=["potency_pdac", "potency_other", "selectivity"]).reset_index(drop=True)
    groups = scaffold_groups(df.smiles_std)
    fsets = feature_sets(df)
    X = df[fsets["CLASSICAL+ECFP4"]]
    print(f"n = {len(df)} compounds, {len(np.unique(groups))} scaffolds\n")

    # ---------------------------------------------------------------- 2 x 2
    print("=" * 78)
    print("THE 2x2: endpoint choice and split choice, same features and learner")
    print("=" * 78)
    rows = []
    for ep, label in [("potency_pdac", "raw pancreatic potency  (the usual design)"),
                      ("selectivity", "corrected PDAC selectivity")]:
        y = df[ep].to_numpy(float)
        for split in ("random", "scaffold"):
            for kind in ("ridge", "lgbm"):
                r2, _ = cv_score(X, y, groups, kind, split)
                rows.append(dict(endpoint=ep, endpoint_label=label, split=split,
                                 model=kind, r2=r2))
    t = pd.DataFrame(rows)
    piv = t.pivot_table(index=["endpoint_label", "model"], columns="split", values="r2")
    print(piv.round(3).to_string())
    t.to_csv(RESULTS / "s10_naive_2x2.csv", index=False)

    best_naive = t[(t.endpoint == "potency_pdac") & (t.split == "random")].r2.max()
    best_honest = t[(t.endpoint == "selectivity") & (t.split == "scaffold")].r2.max()
    print(f"\n  best number the standard design would report : R^2 = {best_naive:+.3f}")
    print(f"  best number the corrected design reports     : R^2 = {best_honest:+.3f}")

    # ----------------------------------------------- the decisive transfer test
    print("\n" + "=" * 78)
    print("TRANSFER TEST: does a 'pancreatic' model know anything pancreatic?")
    print("=" * 78)
    y_pdac = df.potency_pdac.to_numpy(float)
    r2_self, oof = cv_score(X, y_pdac, groups, "lgbm", "scaffold")
    ok = np.isfinite(oof)
    r_pdac = stats.pearsonr(oof[ok], df.potency_pdac.to_numpy()[ok])[0]
    r_other = stats.pearsonr(oof[ok], df.potency_other.to_numpy()[ok])[0]
    r_sel = stats.pearsonr(oof[ok], df.selectivity.to_numpy()[ok])[0]
    print("  A model trained ONLY on pancreatic potency, evaluated out-of-fold:")
    print(f"    correlation with pancreatic potency      r = {r_pdac:+.3f}")
    print(f"    correlation with NON-pancreatic potency  r = {r_other:+.3f}")
    print(f"    correlation with PDAC selectivity        r = {r_sel:+.3f}")
    print(f"\n  The two potency correlations are {'indistinguishable' if abs(r_pdac-r_other) < 0.05 else 'different'}"
          f" (difference {abs(r_pdac-r_other):.3f}).")
    if abs(r_sel) < 0.15:
        print("  The model predicts general cytotoxicity, not pancreatic specificity:")
        print("  it transfers to lineages it was never trained on and carries almost")
        print("  no information about what makes a compound pancreas-selective.")

    # how correlated are the two endpoints in the first place?
    r_ep = stats.pearsonr(df.potency_pdac, df.potency_other)[0]
    print(f"\n  For reference, pancreatic and non-pancreatic potency correlate at "
          f"r = {r_ep:.3f}")
    print("  across compounds - which is the confound, stated in one number.")

    summary = dict(n=int(len(df)), best_naive_r2=float(best_naive),
                   best_honest_r2=float(best_honest),
                   transfer_r_pdac=float(r_pdac), transfer_r_other=float(r_other),
                   transfer_r_selectivity=float(r_sel),
                   endpoint_correlation=float(r_ep))
    (RESULTS / "s10_naive_design.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {RESULTS/'s10_naive_design.json'}")


if __name__ == "__main__":
    main()
