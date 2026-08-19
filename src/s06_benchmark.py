"""Do quantum or ionization descriptors add anything over a classical baseline?

Design decisions that matter more than the model choice
------------------------------------------------------
*Scaffold splits.*  ChEMBL-style bioactivity sets are full of congeneric
series.  With a random split a model can memorise a scaffold and score an
impressive R^2 while having learned nothing transferable, so every split here
groups by Bemis-Murcko scaffold: no scaffold ever appears in both train and
test.

*A strong baseline.*  The comparison is against RDKit 2D descriptors *and*
ECFP4, tuned the same way as everything else.  Beating a deliberately weak
baseline would prove nothing.

*Corrected statistics.*  Repeated k-fold CV scores are not independent - the
training sets overlap heavily - so an ordinary paired t-test across folds is
wildly anti-conservative.  We use the Nadeau-Bengio corrected resampled
t-test, which inflates the variance estimate by the train/test size ratio.

*A ceiling, not perfection.*  s03 measured the cross-screen reliability of the
endpoint (R^2 ceiling ~0.67).  A model scoring R^2 = 0.3 has captured ~45% of
the attainable signal, not 30% of the truth; scores are reported both ways.

*A negative control.*  The whole pipeline is re-run on permuted labels.  If
that does not collapse to R^2 ~ 0, the evaluation leaks and nothing else in
this file can be believed.
"""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, roc_auc_score
import lightgbm as lgb
from joblib import Parallel, delayed

from config import PROCESSED, RESULTS, RANDOM_SEED, N_OUTER_FOLDS, N_REPEATS


# ------------------------------------------------------------------- features
def feature_sets(df: pd.DataFrame) -> dict[str, list[str]]:
    cls = [c for c in df.columns if c.startswith("cls_")]
    fp = [c for c in df.columns if c.startswith("fp_")]
    qm = [c for c in df.columns if c.startswith(("qm_", "qmsd_"))]
    ion = [c for c in df.columns if c.startswith("ion_")]
    return {
        "ECFP4":            fp,
        "CLASSICAL":        cls,
        "CLASSICAL+ECFP4":  cls + fp,
        "QM":               qm,
        "ION":              ion,
        "QM+ION":           qm + ion,
        "CLASSICAL+QM":     cls + qm,
        "CLASSICAL+ION":    cls + ion,
        "CLASSICAL+QM+ION": cls + qm + ion,
        "ALL":              cls + fp + qm + ion,
    }


def scaffold_groups(smiles: pd.Series) -> np.ndarray:
    """Bemis-Murcko scaffold id per molecule; unparsable ones get their own."""
    out, index = [], {}
    for i, smi in enumerate(smiles):
        try:
            scf = MurckoScaffold.MurckoScaffoldSmiles(smiles=smi, includeChirality=False)
        except Exception:                                    # noqa: BLE001
            scf = f"__self_{i}"
        if not scf:
            scf = f"__self_{i}"
        out.append(index.setdefault(scf, len(index)))
    return np.asarray(out)



# ------------------------------------------------------------- preprocessing
class RobustPrep(BaseEstimator, TransformerMixin):
    """Make raw RDKit descriptor blocks safe for a linear model.

    RDKit's Ipc information-content index reaches 4.6e23 in this compound set.
    Standard scaling does not rescue it - after scaling the whole column is one
    molecule at z = 19 and everything else at z ~ 0 - and it alone drove the
    ridge baseline to R^2 = -1.05 +- 5.94, i.e. a baseline so broken that any
    comparison against it would have been meaningless.

    Continuous columns are therefore winsorised at the 1st/99th percentile of
    the *training fold only*, so no test-fold information leaks in.  Binary
    columns (fingerprint bits) are left untouched: percentile-clipping a
    sparse bit whose 99th percentile is 0 would silently zero out the entire
    ECFP4 baseline.
    """

    def __init__(self, lo: float = 1.0, hi: float = 99.0):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        A = np.where(np.isfinite(A), A, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.lo_ = np.nanpercentile(A, self.lo, axis=0)
            self.hi_ = np.nanpercentile(A, self.hi, axis=0)
        self.binary_ = np.array([
            np.all(np.isin(np.unique(c[np.isfinite(c)]), (0.0, 1.0))) for c in A.T])
        self.lo_ = np.where(self.binary_, -np.inf, self.lo_)
        self.hi_ = np.where(self.binary_, np.inf, self.hi_)
        self.lo_ = np.where(np.isfinite(self.lo_) | self.binary_, self.lo_, -np.inf)
        self.hi_ = np.where(np.isfinite(self.hi_) | self.binary_, self.hi_, np.inf)
        return self

    def transform(self, X):
        A = np.asarray(X, dtype=float)
        A = np.where(np.isfinite(A), A, np.nan)
        return np.clip(A, self.lo_, self.hi_)


# --------------------------------------------------------------------- models
def make_model(kind: str, seed: int):
    if kind == "ridge":
        return Pipeline([
            ("prep", RobustPrep()),
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", RidgeCV(alphas=np.logspace(-2, 4, 25))),
        ])
    if kind == "rf":
        return Pipeline([
            ("prep", RobustPrep()),
            ("imp", SimpleImputer(strategy="median")),
            ("m", RandomForestRegressor(n_estimators=400, min_samples_leaf=3,
                                        max_features="sqrt", n_jobs=1,
                                        random_state=seed)),
        ])
    if kind == "lgbm":
        return Pipeline([
            ("prep", RobustPrep()),
            ("imp", SimpleImputer(strategy="median")),
            ("m", lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03,
                                    num_leaves=8, min_child_samples=12,
                                    subsample=0.8, subsample_freq=1,
                                    colsample_bytree=0.4, reg_lambda=5.0,
                                    random_state=seed, verbose=-1, n_jobs=1)),
        ])
    raise ValueError(kind)


# ------------------------------------------------------------------ evaluation
def run_cv(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, kind: str,
           n_folds: int, n_repeats: int, seed: int, permute: bool = False):
    """Repeated scaffold-grouped CV. Returns per-fold scores and OOF predictions."""
    rows, oof_all = [], np.full((n_repeats, len(y)), np.nan)
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        yy = rng.permutation(y) if permute else y
        # shuffle group ids so repeats give genuinely different partitions
        uniq = np.unique(groups)
        remap = dict(zip(uniq, rng.permutation(len(uniq))))
        g = np.array([remap[v] for v in groups])
        gkf = GroupKFold(n_splits=n_folds)
        for fold, (tr, te) in enumerate(gkf.split(X, yy, groups=g)):
            model = make_model(kind, seed + rep * 100 + fold)
            model.fit(X.iloc[tr], yy[tr])
            pred = model.predict(X.iloc[te])
            oof_all[rep, te] = pred
            rows.append(dict(
                rep=rep, fold=fold, n_train=len(tr), n_test=len(te),
                r2=r2_score(yy[te], pred),
                rmse=float(np.sqrt(mean_squared_error(yy[te], pred))),
                spearman=float(stats.spearmanr(yy[te], pred).statistic)
                if len(np.unique(pred)) > 1 else 0.0,
            ))
    return pd.DataFrame(rows), oof_all


def nadeau_bengio(a: np.ndarray, b: np.ndarray, n_train: int, n_test: int):
    """Corrected resampled t-test for repeated CV (Nadeau & Bengio, 2003).

    Plain paired t-tests over CV folds treat overlapping training sets as
    independent and routinely declare p < 1e-6 for differences that do not
    replicate. The correction inflates the variance by (1/k + n_test/n_train).
    """
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    if n < 2 or d.std(ddof=1) == 0:
        return np.nan, np.nan
    var = d.var(ddof=1)
    corrected_se = np.sqrt(var * (1.0 / n + n_test / n_train))
    t = d.mean() / corrected_se
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    return float(t), float(p)


# ------------------------------------------------------- univariate screening
def univariate(df: pd.DataFrame, y: np.ndarray, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        v = df[c].to_numpy(float)
        ok = np.isfinite(v) & np.isfinite(y)
        if ok.sum() < 30 or np.nanstd(v[ok]) == 0:
            continue
        r, p = stats.spearmanr(v[ok], y[ok])
        rows.append(dict(descriptor=c, family=c.split("_")[0], n=int(ok.sum()),
                         spearman=r, p=p))
    out = pd.DataFrame(rows)
    if len(out):
        from s01_build_endpoint import bh_fdr
        out["q_fdr"] = bh_fdr(out.p.to_numpy())
        out = out.reindex(out.spearman.abs().sort_values(ascending=False).index)
    return out


# ------------------------------------------------------------------------ main
def main() -> None:
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    sel = pd.read_csv(PROCESSED / "pdac_selectivity_consensus.csv")
    df = desc.merge(sel, on="DRUG_NAME").reset_index(drop=True)
    y = df["selectivity"].to_numpy(float)
    groups = scaffold_groups(df["smiles_std"])
    ceiling = json.loads((RESULTS / "s03_gate_report.json").read_text())["T1"]["r2_ceiling"]

    print(f"n = {len(df)} compounds, {len(np.unique(groups))} Bemis-Murcko scaffolds")
    print(f"endpoint sd = {y.std():.3f};  reliability ceiling on R^2 = {ceiling:.3f}\n")

    fsets = feature_sets(df)
    for k, v in fsets.items():
        print(f"  {k:18s} {len(v):5d} features")

    # -------------------------------------------------- univariate screening
    print("\n" + "=" * 78)
    print("UNIVARIATE: which single descriptors track PDAC selectivity?")
    print("=" * 78)
    uni = univariate(df, y, [c for c in df.columns
                             if c.startswith(("cls_", "qm_", "qmsd_", "ion_"))])
    uni.to_csv(RESULTS / "s06_univariate.csv", index=False)
    print(uni.head(20).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n  significant at FDR<0.05: {(uni.q_fdr < 0.05).sum()}/{len(uni)}")
    for fam, label in [("qm", "quantum"), ("qmsd", "quantum-spread"),
                       ("ion", "ionization"), ("cls", "classical")]:
        sub = uni[uni.family == fam]
        if len(sub):
            print(f"    {label:16s} best |rho| = {sub.spearman.abs().max():.3f}  "
                  f"({(sub.q_fdr < 0.05).sum()}/{len(sub)} at FDR<0.05)")

    # ------------------------------------------------------------ benchmark
    print("\n" + "=" * 78)
    print(f"BENCHMARK: {N_REPEATS} x {N_OUTER_FOLDS}-fold scaffold-grouped CV")
    print("=" * 78)
    combos = [(k, n) for k in ("ridge", "rf", "lgbm") for n in fsets]
    scored = Parallel(n_jobs=3, verbose=5)(
        delayed(lambda k, n: (k, n, run_cv(df[fsets[n]], y, groups, k,
                                           N_OUTER_FOLDS, N_REPEATS, RANDOM_SEED)[0]))(k, n)
        for k, n in combos)
    results, folds_store = [], {}
    for kind, name, f in scored:
        folds_store[(kind, name)] = f
        results.append(dict(
            model=kind, features=name, n_features=len(fsets[name]),
            r2_mean=f.r2.mean(), r2_sd=f.r2.std(),
            spearman_mean=f.spearman.mean(), spearman_sd=f.spearman.std(),
            rmse_mean=f.rmse.mean(),
            frac_of_ceiling=f.r2.mean() / ceiling,
        ))
        print(f"  {kind:6s} {name:18s} R2={f.r2.mean():+.3f}+-{f.r2.std():.3f}  "
              f"rho={f.spearman.mean():+.3f}  ({f.r2.mean()/ceiling*100:5.1f}% of ceiling)",
              flush=True)

    res = pd.DataFrame(results).sort_values("r2_mean", ascending=False)
    res.to_csv(RESULTS / "s06_benchmark.csv", index=False)

    # ----------------------------------------------------- negative control
    print("\n" + "=" * 78)
    print("NEGATIVE CONTROL: permuted labels (must collapse to R^2 <= 0)")
    print("=" * 78)
    perm_rows = []
    for kind in ("ridge", "lgbm"):
        for name in ("CLASSICAL+ECFP4", "CLASSICAL+QM+ION"):
            f, _ = run_cv(df[fsets[name]], y, groups, kind, N_OUTER_FOLDS, 2,
                          RANDOM_SEED, permute=True)
            perm_rows.append(dict(model=kind, features=name, r2_mean=f.r2.mean()))
            print(f"  {kind:6s} {name:18s} R2_permuted = {f.r2.mean():+.3f}")
    pd.DataFrame(perm_rows).to_csv(RESULTS / "s06_permutation_control.csv", index=False)

    # ------------------------------------------- head-to-head vs the baseline
    print("\n" + "=" * 78)
    print("HEAD-TO-HEAD vs CLASSICAL+ECFP4 baseline (Nadeau-Bengio corrected)")
    print("=" * 78)
    best_model = res.iloc[0]["model"]
    print(f"(model = {best_model}, the best-scoring learner overall)\n")
    # keep every fold score so the comparison can be re-run without refitting
    allfolds = pd.concat([f.assign(model=k, features=n)
                          for (k, n), f in folds_store.items()], ignore_index=True)
    allfolds.to_csv(RESULTS / "s06_fold_scores.csv", index=False)

    # R^2 punishes miscalibration, which dominates here: every model is close to
    # predicting the mean. Spearman asks the weaker but more relevant question -
    # does the feature set rank compounds correctly - and the endpoint's own
    # reliability is concentrated at the tails (Pearson 0.51 vs Spearman 0.29),
    # so both metrics are reported and tested rather than only the flattering one.
    comp = []
    for metric in ("r2", "spearman"):
        base = folds_store[(best_model, "CLASSICAL+ECFP4")]
        n_tr, n_te = base.n_train.mean(), base.n_test.mean()
        print(f"\n  --- metric: {metric} ---")
        print(f"  {'feature set':20s} {'delta':>8s} {'t':>8s} {'p_corr':>10s}  verdict")
        for name in fsets:
            if name == "CLASSICAL+ECFP4":
                continue
            f = folds_store[(best_model, name)]
            t, p = nadeau_bengio(f[metric].to_numpy(), base[metric].to_numpy(),
                                 n_tr, n_te)
            d = f[metric].mean() - base[metric].mean()
            verdict = ("better" if (p < 0.05 and d > 0) else
                       "worse" if (p < 0.05 and d < 0) else "no difference")
            comp.append(dict(metric=metric, features=name, delta=d, t=t,
                             p_corrected=p, verdict=verdict))
            print(f"  {name:20s} {d:+8.3f} {t:8.2f} {p:10.4f}  {verdict}")

    # the ionization family is also compared against the classical block alone,
    # which is the comparison the mechanistic question actually asks
    for metric in ("r2", "spearman"):
        a = folds_store[(best_model, "CLASSICAL+ION")][metric].to_numpy()
        b = folds_store[(best_model, "CLASSICAL")][metric].to_numpy()
        bs = folds_store[(best_model, "CLASSICAL")]
        t, p = nadeau_bengio(a, b, bs.n_train.mean(), bs.n_test.mean())
        comp.append(dict(metric=metric, features="CLASSICAL+ION vs CLASSICAL",
                         delta=a.mean() - b.mean(), t=t, p_corrected=p,
                         verdict="better" if (p < 0.05 and a.mean() > b.mean())
                         else "no difference"))
        print(f"\n  CLASSICAL+ION vs CLASSICAL ({metric}): "
              f"delta={a.mean()-b.mean():+.3f}, p={p:.4f}")
    pd.DataFrame(comp).to_csv(RESULTS / "s06_headtohead.csv", index=False)

    summary = dict(n_compounds=int(len(df)), n_scaffolds=int(len(np.unique(groups))),
                   ceiling_r2=float(ceiling), best_model=str(best_model),
                   best_features=str(res.iloc[0]["features"]),
                   best_r2=float(res.iloc[0]["r2_mean"]))
    (RESULTS / "s06_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nBest overall:", res.iloc[0].to_dict())


if __name__ == "__main__":
    main()
