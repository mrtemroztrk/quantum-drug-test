"""Does the ionization finding actually buy anything predictive?

s07 established a correlation and s06 showed it does not help a compound-level
model.  That is not the same as showing it is useless: the effect is an
*interaction*, so a model that only sees the compound cannot exploit it by
construction.  The right test is on the drug x cell-line matrix.

The obvious version of this test is circular.  Each line's susceptibility
beta_c is estimated from the very residuals we then try to predict, so feeding
beta_c back in as a feature guarantees an improvement that means nothing.  Two
non-circular designs are used instead:

  DRUG-BLIND   hold out compounds.  beta_c is estimated using training
               compounds only, then used to predict held-out compounds'
               differential response across all lines.  Question: given a new
               compound and lines whose susceptibility we already know, does
               its ionization tell us where it will underperform?

  LINE-BLIND   hold out cell lines.  beta_c is estimated on training lines
               only, and for held-out lines it must be *predicted from
               expression* - which is exactly what s14 left us with, efflux
               and lysosomal gene-set scores.  Question: given a new cell
               line we have only profiled, can we anticipate its response to
               ionized compounds?

The second is the harder and more useful one, and it is the test that converts
s14's surviving efflux association from a curiosity into a claim.
"""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from sklearn.model_selection import GroupKFold, KFold
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from config import PROCESSED, RESULTS, RANDOM_SEED
from s06_benchmark import scaffold_groups, RobustPrep

N_FOLDS = 10


def load():
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    resid = pd.concat([pd.read_parquet(PROCESSED / f"residuals_{d}.parquet")
                       for d in ("GDSC1", "GDSC2")], axis=1)
    resid = resid.T.groupby(level=0).mean().T          # average duplicate lines
    common = resid.index.intersection(desc.DRUG_NAME)
    resid = resid.loc[common]
    desc = desc.set_index("DRUG_NAME").loc[common]
    return desc, resid


def betas(resid: pd.DataFrame, ion: np.ndarray, drug_mask: np.ndarray) -> pd.Series:
    """Per-line susceptibility, estimated from a chosen subset of drugs only."""
    out = {}
    R = resid.to_numpy(float)[drug_mask]
    x = ion[drug_mask]
    for j, line in enumerate(resid.columns):
        v = R[:, j]
        ok = np.isfinite(v) & np.isfinite(x)
        if ok.sum() >= 60:
            out[line] = stats.spearmanr(x[ok], v[ok]).statistic
    return pd.Series(out)


def score(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(pred) & np.isfinite(true)
    if ok.sum() < 50:
        return np.nan, np.nan
    return (float(stats.pearsonr(pred[ok], true[ok])[0]),
            float(stats.spearmanr(pred[ok], true[ok]).statistic))


def main() -> None:
    desc, resid = load()
    ion = desc["ion_delta_charge"].to_numpy(float)
    R = resid.to_numpy(float)
    rng = np.random.default_rng(RANDOM_SEED)
    out = {}

    # ------------------------------------------------------------ drug-blind
    print("=" * 80)
    print("DRUG-BLIND: new compound, cell lines of known susceptibility")
    print("=" * 80)
    groups = scaffold_groups(desc.smiles_std)
    uniq = np.unique(groups)
    remap = dict(zip(uniq, rng.permutation(len(uniq))))
    g = np.array([remap[v] for v in groups])
    preds = np.full(R.shape, np.nan)
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(R, groups=g):
        mask = np.zeros(len(R), bool); mask[tr] = True
        b = betas(resid, ion, mask)
        bvec = np.array([b.get(c, np.nan) for c in resid.columns])
        preds[te] = ion[te][:, None] * bvec[None, :]
    r_i, s_i = score(preds.ravel(), R.ravel())
    # null: the same compound-level information with the interaction removed
    null = np.tile(ion[:, None], (1, R.shape[1]))
    r_n, s_n = score(null.ravel(), R.ravel())
    print(f"  ionization x line-susceptibility : r = {r_i:+.4f}  rho = {s_i:+.4f}")
    print(f"  ionization alone (no interaction): r = {r_n:+.4f}  rho = {s_n:+.4f}")
    print(f"  the interaction term is what carries it "
          f"({abs(r_i)/max(abs(r_n),1e-9):.1f}x)")
    out["drug_blind"] = dict(r_interaction=r_i, rho_interaction=s_i,
                             r_main_effect_only=r_n, rho_main_effect_only=s_n)

    # ------------------------------------------------------------ line-blind
    print("\n" + "=" * 80)
    print("LINE-BLIND: new cell line, susceptibility predicted from expression")
    print("=" * 80)
    lvl = pd.read_csv(RESULTS / "s14_line_level_table.csv").set_index("model_id")
    expr_cols = [c for c in ("LYSOSOME", "V_ATPASE", "LYSO_HYDROLASE",
                             "LYSO_MEMBRANE", "ABC_EFFLUX", "PROTEASOME",
                             "RIBOSOME", "OXPHOS", "GOLGI") if c in lvl.columns]
    lines = [c for c in resid.columns if c in lvl.index]
    print(f"  {len(lines)} lines have expression as well as response data")
    E = lvl.loc[lines, expr_cols]
    b_all = betas(resid, ion, np.ones(len(R), bool)).reindex(lines).dropna()
    lines = list(b_all.index)
    E = E.loc[lines]
    Rl = resid[lines].to_numpy(float)

    def make():
        return Pipeline([("prep", RobustPrep()),
                         ("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler()),
                         ("m", RidgeCV(alphas=np.logspace(-2, 4, 25)))])

    beta_hat = np.full(len(lines), np.nan)
    for tr, te in KFold(N_FOLDS, shuffle=True, random_state=RANDOM_SEED).split(E):
        m = make(); m.fit(E.iloc[tr], b_all.to_numpy()[tr])
        beta_hat[te] = m.predict(E.iloc[te])
    r_b, p_b = stats.spearmanr(beta_hat, b_all.to_numpy())
    print(f"  susceptibility predicted from expression alone: rho = {r_b:+.4f} "
          f"(p = {p_b:.3g})")

    # rho = 0.40 is not yet a finding. Susceptibility tracks culture format
    # (s15: adherent vs suspension p = 4.8e-25) and expression obviously encodes
    # whether a line is a blood cell, so the naive number may be pure lineage
    # recovery. The same control used everywhere else decides it.
    meta = lvl.loc[lines, ["growth_properties", "TCGA_DESC"]]
    adh_mask = (meta.growth_properties == "Adherent").to_numpy()
    print(f"\n  control: predict susceptibility WITHIN adherent lines only "
          f"(n = {adh_mask.sum()})")
    if adh_mask.sum() >= 100:
        Ea, ba = E[adh_mask], b_all.to_numpy()[adh_mask]
        bh_a = np.full(adh_mask.sum(), np.nan)
        for tr, te in KFold(N_FOLDS, shuffle=True,
                            random_state=RANDOM_SEED).split(Ea):
            m = make(); m.fit(Ea.iloc[tr], ba[tr])
            bh_a[te] = m.predict(Ea.iloc[te])
        r_a, p_a = stats.spearmanr(bh_a, ba)
        print(f"    rho = {r_a:+.4f} (p = {p_a:.3g})")
        out["beta_within_adherent"] = dict(rho=float(r_a), p=float(p_a),
                                           n=int(adh_mask.sum()))
        if p_a < 0.01 and r_a > 0.15:
            print("    -> survives: susceptibility is a transcriptome-encoded")
            print("       property of the line, not a restatement of its lineage.")
        else:
            print("    -> does NOT survive: the marginal rho was largely lineage")
            print("       and culture format being read back out of expression.")

    pred_l = ion[:, None] * beta_hat[None, :]
    r_l, s_l = score(pred_l.ravel(), Rl.ravel())
    print(f"  resulting response prediction on held-out lines: r = {r_l:+.4f}  "
          f"rho = {s_l:+.4f}")
    out["line_blind"] = dict(rho_beta_from_expression=float(r_b),
                             p_beta=float(p_b), r_response=r_l, rho_response=s_l,
                             n_lines=len(lines))

    # -------------------------------------------------- does it beat a constant?
    print("\n" + "=" * 80)
    print("IS THE PER-LINE TERM DOING WORK, OR WOULD ONE GLOBAL NUMBER DO?")
    print("=" * 80)
    const = ion[:, None] * np.full((1, Rl.shape[1]), b_all.mean())
    r_c, s_c = score(const.ravel(), Rl.ravel())
    print(f"  one global susceptibility for every line: r = {r_c:+.4f}  rho = {s_c:+.4f}")
    print(f"  per-line, predicted from expression     : r = {r_l:+.4f}  rho = {s_l:+.4f}")
    verdict = ("the per-line term adds real information"
               if abs(r_l) > abs(r_c) * 1.15 else
               "a single global coefficient does just as well")
    print(f"  -> {verdict}")
    out["constant_baseline"] = dict(r=r_c, rho=s_c, verdict=verdict)

    (RESULTS / "s17_interaction.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RESULTS/'s17_interaction.json'}")


if __name__ == "__main__":
    main()
