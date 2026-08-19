"""Is the epithelial/haematological reversal just adherent versus suspension?

s14 showed that a lineage-correlated gene set can look strongly supportive and
then vanish once culture format is held fixed. The same threat applies to the
finding that motivated it: every haematological lineage in GDSC is grown in
suspension, so "epithelial versus haematological" and "adherent versus
suspension" are nearly the same split. If the weak-base reversal is a culture
artefact, it must disappear inside adherent lines.

This is the test that decides whether the s07 H3 result can be stated as a
property of tissue lineage at all.
"""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

from config import RESULTS
from s01_build_endpoint import bh_fdr

HAEM = {"LAML", "ALL", "DLBC", "MM", "LCML", "CLL", "SCLC", "NB"}
EPI = {"PAAD", "COREAD", "LIHC", "LUAD", "LUSC", "BRCA", "ESCA", "KIRC",
       "THCA", "HNSC", "OV", "STAD", "BLCA", "CESC", "PRAD"}


def main() -> None:
    df = pd.read_csv(RESULTS / "s14_line_level_table.csv")
    df["cls"] = np.where(df.TCGA_DESC.isin(HAEM), "haem",
                 np.where(df.TCGA_DESC.isin(EPI), "epi", "other"))
    out = {}

    print("=" * 78)
    print("HOW ENTANGLED ARE LINEAGE CLASS AND CULTURE FORMAT?")
    print("=" * 78)
    ct = pd.crosstab(df.cls, df.growth_properties)
    print(ct.to_string())
    haem_susp = ct.loc["haem", "Suspension"] / ct.loc["haem"].sum() if "haem" in ct.index else np.nan
    epi_adh = ct.loc["epi", "Adherent"] / ct.loc["epi"].sum() if "epi" in ct.index else np.nan
    print(f"\n  {100*haem_susp:.0f}% of haematological lines are suspension; "
          f"{100*epi_adh:.0f}% of epithelial lines are adherent.")
    out["entanglement"] = dict(haem_suspension_frac=float(haem_susp),
                               epi_adherent_frac=float(epi_adh))

    print("\n" + "=" * 78)
    print("MARGINAL: susceptibility by lineage class and by culture format")
    print("=" * 78)
    for key in ("cls", "growth_properties"):
        print(f"\n  by {key}:")
        for g, sub in df.groupby(key):
            if len(sub) >= 20:
                print(f"    {str(g):16s} n={len(sub):4d}  median susceptibility = "
                      f"{sub.susceptibility.median():+.4f}")
    e = df[df.cls == "epi"].susceptibility
    h = df[df.cls == "haem"].susceptibility
    mw_cls = stats.mannwhitneyu(e, h, alternative="greater")
    a = df[df.growth_properties == "Adherent"].susceptibility
    s_ = df[df.growth_properties == "Suspension"].susceptibility
    mw_grw = stats.mannwhitneyu(a, s_, alternative="greater")
    print(f"\n  epithelial > haematological : p = {mw_cls.pvalue:.3g} "
          f"(n = {len(e)} vs {len(h)})")
    print(f"  adherent   > suspension     : p = {mw_grw.pvalue:.3g} "
          f"(n = {len(a)} vs {len(s_)})")
    out["marginal"] = dict(p_lineage=float(mw_cls.pvalue), p_growth=float(mw_grw.pvalue))

    print("\n" + "=" * 78)
    print("THE DECIDING TEST: hold culture format fixed")
    print("=" * 78)
    adh = df[df.growth_properties == "Adherent"]
    ae, ah = adh[adh.cls == "epi"].susceptibility, adh[adh.cls == "haem"].susceptibility
    print(f"\n  (a) within ADHERENT lines only: epithelial (n={len(ae)}) vs "
          f"haematological (n={len(ah)})")
    if len(ah) >= 10:
        mw = stats.mannwhitneyu(ae, ah, alternative="greater")
        print(f"      medians {ae.median():+.4f} vs {ah.median():+.4f},  p = {mw.pvalue:.3g}")
        out["within_adherent"] = dict(p=float(mw.pvalue), n_epi=len(ae), n_haem=len(ah),
                                      med_epi=float(ae.median()), med_haem=float(ah.median()))
    else:
        print(f"      only {len(ah)} adherent haematological lines - the comparison")
        print("      is not estimable, which is itself the finding: lineage class and")
        print("      culture format are too confounded in GDSC to separate this way.")
        out["within_adherent"] = dict(n_haem=len(ah), estimable=False)

    print(f"\n  (b) within SUSPENSION lines: is there still lineage structure?")
    sus = df[df.growth_properties == "Suspension"]
    print(f"      {len(sus)} suspension lines, "
          f"{sus.cls.value_counts().to_dict()}")

    print(f"\n  (c) does susceptibility vary across ADHERENT lineages alone?")
    sub = adh[adh.cls == "epi"]
    counts = sub.TCGA_DESC.value_counts()
    keep = counts[counts >= 15].index
    grp = [sub[sub.TCGA_DESC == l].susceptibility for l in keep]
    if len(grp) >= 3:
        kw = stats.kruskal(*grp)
        print(f"      Kruskal-Wallis across {len(keep)} adherent epithelial lineages: "
              f"p = {kw.pvalue:.3g}")
        med = sub.groupby("TCGA_DESC").susceptibility.median().reindex(keep).sort_values()
        print("      median susceptibility by lineage:")
        for l, v in med.items():
            print(f"        {l:8s} n={counts[l]:3d}  {v:+.4f}")
        out["adherent_epithelial_kruskal"] = float(kw.pvalue)

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    wa = out["within_adherent"]
    if wa.get("estimable") is False:
        print("  Not estimable: GDSC has essentially no adherent haematological")
        print("  lines, so lineage class and culture format cannot be separated.")
    elif wa["p"] < 0.01:
        print(f"  The reversal SURVIVES with culture format held fixed. Inside")
        print(f"  adherent lines alone, epithelial lines sit at "
              f"{wa['med_epi']:+.4f} and haematological lines at {wa['med_haem']:+.4f} "
              f"(p = {wa['p']:.1g},")
        print(f"  n = {wa['n_epi']} vs {wa['n_haem']}). Suspension culture does not explain it.")
        print("")
        print("  Independently, susceptibility varies across the nine adherent")
        print(f"  epithelial lineages alone (Kruskal-Wallis p = "
              f"{out.get('adherent_epithelial_kruskal', float('nan')):.3g}), a comparison")
        print("  in which culture format does not vary at all.")
        print("")
        print("  This is the asymmetry that matters. The same control - hold culture")
        print("  format fixed - was applied to the lysosomal gene-set association in")
        print("  s14 and to the lineage reversal here. The lysosomal association went")
        print("  to zero; the lineage reversal did not. One was a culture artefact and")
        print("  the other is not, and we only know which is which because the control")
        print("  was run on both.")
    else:
        print(f"  The reversal weakens substantially once culture format is held")
        print(f"  fixed (p = {wa['p']:.3g}); it should be reported as confounded.")

    df.to_csv(RESULTS / "s15_growth_format_table.csv", index=False)
    (RESULTS / "s15_growth_format.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {RESULTS/'s15_growth_format.json'}")


if __name__ == "__main__":
    main()
