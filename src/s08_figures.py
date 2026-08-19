"""Publication figures."""
from __future__ import annotations

import sys, json, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from config import PROCESSED, RESULTS, FIGURES, PDAC_CODE

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "legend.frameon": False, "font.family": "DejaVu Sans",
})
C = {"pdac": "#c0392b", "epi": "#2c7fb8", "haem": "#e39a2c",
     "grey": "#7f8c8d", "ok": "#27ae60", "dark": "#2c3e50"}


def _save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote figures/{name}.png|pdf")


# ---------------------------------------------------------------- Figure 1
def fig1_variance():
    v = pd.read_csv(RESULTS / "t2_variance_decomposition.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    labels = ["compound\ngeneral potency", "cell-line\ngeneral sensitivity",
              "compound x line\nresidual"]
    cols = ["pct_drug", "pct_line", "pct_residual"]
    colors = [C["grey"], "#95a5a6", C["pdac"]]
    left = np.zeros(len(v))
    for c, lab, col in zip(cols, labels, colors):
        ax.barh(v.dataset, v[c], left=left, color=col, label=lab,
                edgecolor="white", linewidth=0.8)
        for i, (l, w) in enumerate(zip(left, v[c])):
            if w > 6:
                ax.text(l + w / 2, i, f"{w:.0f}%", ha="center", va="center",
                        color="white", fontsize=8, fontweight="bold")
        left = left + v[c].to_numpy()
    ax.set_xlabel("share of total variance in ln IC50 (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=7.5)
    ax.set_title("a  Three quarters of potency is not tumour-type specific", loc="left")

    ax = axes[1]
    ax.bar(v.dataset, v.pct_lineage_within_resid, color=C["epi"], width=0.55)
    for i, val in enumerate(v.pct_lineage_within_resid):
        ax.text(i, val + 1, f"{val:.0f}%", ha="center", fontsize=8)
    ax.set_ylabel("lineage-structured share\nof the residual (%)")
    ax.set_ylim(0, 40)
    ax.set_title("b  and only a quarter of\nwhat remains is lineage-driven", loc="left")
    _save(fig, "fig1_variance_decomposition")


# ---------------------------------------------------------------- Figure 2
def fig2_replication():
    w = pd.read_csv(RESULTS / "t1_cross_screen_replication.csv")
    rep = json.loads((RESULTS / "s03_gate_report.json").read_text())["T1"]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.axhline(0, color="k", lw=0.5, alpha=.3); ax.axvline(0, color="k", lw=0.5, alpha=.3)
    ax.scatter(w.GDSC1, w.GDSC2, s=22, c=C["pdac"], alpha=.65, edgecolor="none")
    lims = [-2.6, 2.6]
    ax.plot(lims, lims, ls="--", c=C["grey"], lw=1, label="identity")
    sl, ic = np.polyfit(w.GDSC1, w.GDSC2, 1)
    xs = np.linspace(*lims, 10)
    ax.plot(xs, sl * xs + ic, c=C["dark"], lw=1.5, label="fit")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("PDAC selectivity, GDSC1"); ax.set_ylabel("PDAC selectivity, GDSC2")
    ax.set_title("Two independent screens agree\nonly moderately", loc="left")
    ax.text(.04, .96, f"$r$ = {rep['pearson']:.2f}  (n = {rep['n']})\n"
                      f"reliability ceiling on $R^2$ = {rep['r2_ceiling']:.2f}",
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(fc="white", ec=C["grey"], lw=.6, alpha=.9, pad=3))
    ax.legend(loc="lower right", fontsize=7.5)
    _save(fig, "fig2_cross_screen_replication")


# ---------------------------------------------------------------- Figure 3
def fig3_pathway():
    d = pd.read_csv(RESULTS / "t5_pathway_annotated_selectivity.csv")
    groups = [("ERK MAPK\ninhibitors", d[d.is_erk_mapk], C["ok"]),
              ("RTK\ninhibitors", d[d.is_rtk], C["haem"]),
              ("all other\ncompounds", d[~d.is_erk_mapk & ~d.is_rtk], C["grey"])]
    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    for i, (lab, g, col) in enumerate(groups):
        y = g.selectivity.dropna()
        ax.scatter(np.random.default_rng(i).normal(i, .07, len(y)), y,
                   s=14, c=col, alpha=.5, edgecolor="none")
        bp = ax.boxplot([y], positions=[i], widths=.5, showfliers=False,
                        patch_artist=True, medianprops=dict(color="k", lw=1.6))
        bp["boxes"][0].set(facecolor=col, alpha=.25, edgecolor=col)
        ax.text(i, 2.35, f"n={len(y)}", ha="center", fontsize=7.5, color=C["grey"])
    ax.axhline(0, color="k", lw=.6, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups], fontsize=8)
    ax.set_ylabel("PDAC selectivity\n(negative = potent on PDAC)")
    ax.set_title("Blinded control: KRAS biology recovered\nwithout using any pathway label",
                 loc="left")
    ax.annotate("", xy=(-0.32, -1.2), xytext=(-0.32, 1.2),
                arrowprops=dict(arrowstyle="<->", color=C["grey"], lw=.8))
    ax.text(-0.42, -1.2, "PDAC-selective", rotation=90, va="bottom", ha="right",
            fontsize=7, color=C["grey"])
    ax.text(-0.42, 1.2, "PDAC-resistant", rotation=90, va="top", ha="right",
            fontsize=7, color=C["grey"])
    _save(fig, "fig3_pathway_positive_control")


# ---------------------------------------------------------------- Figure 4
def fig4_iontrapping():
    desc = pd.read_parquet(PROCESSED / "descriptors.parquet")
    cons = pd.read_csv(PROCESSED / "pdac_selectivity_consensus.csv")
    df = desc.merge(cons, on="DRUG_NAME")
    mech = json.loads((RESULTS / "s07_mechanism.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.0))
    ax = axes[0]
    x = np.linspace(3, 12, 400)
    for ph, col, lab in [(6.5, C["pdac"], "tumour pH 6.5"), (7.4, C["epi"], "normal pH 7.4")]:
        ax.plot(x, 1 / (1 + 10 ** (ph - x)), color=col, lw=2, label=lab)
    ax.fill_between(x, 1 / (1 + 10 ** (6.5 - x)), 1 / (1 + 10 ** (7.4 - x)),
                    color=C["pdac"], alpha=.15)
    ax.set_xlabel("basic p$K_a$"); ax.set_ylabel("fraction protonated")
    ax.set_title("a  The ion-trapping window", loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.text(7.0, .55, "charge gained\nin acidic tissue", fontsize=7.5, color=C["pdac"])

    ax = axes[1]
    q = pd.qcut(df.ion_delta_charge.rank(method="first"), 3,
                labels=["low", "mid", "high"])
    for i, lab in enumerate(["low", "mid", "high"]):
        y = df.selectivity[q == lab]
        ax.scatter(np.random.default_rng(i).normal(i, .07, len(y)), y, s=13,
                   c=C["pdac"], alpha=.4, edgecolor="none")
        bp = ax.boxplot([y], positions=[i], widths=.5, showfliers=False,
                        patch_artist=True, medianprops=dict(color="k", lw=1.6))
        bp["boxes"][0].set(facecolor=C["pdac"], alpha=.2, edgecolor=C["pdac"])
    ax.axhline(0, color="k", lw=.6, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels(["low", "mid", "high"])
    ax.set_xlabel("ion-trapping gradient  $\\Delta q_{6.5-7.4}$")
    ax.set_ylabel("PDAC selectivity")
    ax.set_title("b  Weak bases lose potency", loc="left")
    ax.text(.03, .97, f"Cliff's $\\delta$ = {mech['H1_tertile']['cliffs_delta']:+.2f}\n"
                      f"$p$ = {mech['H1_tertile']['p']:.1e}",
            transform=ax.transAxes, va="top", fontsize=7.5,
            bbox=dict(fc="white", ec=C["grey"], lw=.5, alpha=.9, pad=2))

    ax = axes[2]
    pc = pd.read_csv(RESULTS / "s07_partial_correlations.csv")
    pc = pc.iloc[::-1]
    ypos = np.arange(len(pc))
    cols = [C["pdac"] if d.startswith("ion_") else C["epi"] for d in pc.descriptor]
    ax.barh(ypos - .18, pc.rho_raw, height=.34, color=cols, alpha=.5, label="raw")
    ax.barh(ypos + .18, pc.rho_partial, height=.34, color=cols, label="partial")
    ax.axvline(0, color="k", lw=.6)
    ax.set_yticks(ypos)
    ax.set_yticklabels([d.replace("ion_", "").replace("qm_", "")
                        for d in pc.descriptor], fontsize=7.5)
    ax.set_xlabel("Spearman $\\rho$ with selectivity")
    ax.set_title("c  Not a lipophilicity artefact", loc="left")
    ax.legend(fontsize=7, loc="lower right",
              handles=[Line2D([], [], color=C["pdac"], lw=6, alpha=.5, label="raw"),
                       Line2D([], [], color=C["pdac"], lw=6, label="partial (logP, MW, potency)")])
    _save(fig, "fig4_ion_trapping")


# ---------------------------------------------------------------- Figure 5
def fig5_lineage():
    lt = pd.read_csv(RESULTS / "s07_lineage_specificity.csv").sort_values("rho")
    mech = json.loads((RESULTS / "s07_mechanism.json").read_text())
    cmap = {"solid epithelial": C["epi"],
            "haematological/neuroendocrine": C["haem"], "other": C["grey"]}
    colors = [C["pdac"] if l == PDAC_CODE else cmap[c]
              for l, c in zip(lt.lineage, lt["class"])]
    fig, ax = plt.subplots(figsize=(4.6, 5.2))
    y = np.arange(len(lt))
    se = 1.0 / np.sqrt(lt.n - 3)
    ax.errorbar(lt.rho, y, xerr=1.96 * se, fmt="none", ecolor=C["grey"],
                elinewidth=.8, alpha=.6)
    ax.scatter(lt.rho, y, s=46, c=colors, zorder=3, edgecolor="white", linewidth=.6)
    ax.axvline(0, color="k", lw=.7, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([f"$\\bf{{{l}}}$" if l == PDAC_CODE else l for l in lt.lineage],
                       fontsize=8)
    ax.set_xlabel("Spearman $\\rho$ (ion-trapping gradient vs selectivity)")
    ax.set_title("The weak-base penalty tracks tissue\narchitecture, not pancreas",
                 loc="left")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C["pdac"], label="pancreatic (PAAD)"),
                       Line2D([], [], marker="o", ls="", color=C["epi"], label="solid epithelial"),
                       Line2D([], [], marker="o", ls="", color=C["haem"], label="haematological / neuroendocrine"),
                       Line2D([], [], marker="o", ls="", color=C["grey"], label="other")],
              fontsize=7, loc="upper left", bbox_to_anchor=(-0.02, 1.005))
    ax.text(.97, .04, f"epithelial vs haematological\n$p$ = {mech['H3_tissue_class']['p']:.1e}",
            transform=ax.transAxes, fontsize=7.5, ha="right",
            bbox=dict(fc="white", ec=C["grey"], lw=.5, alpha=.9, pad=3))
    ax.set_xlim(-0.26, 0.30)
    _save(fig, "fig5_lineage_specificity")


# ---------------------------------------------------------------- Figure 6
def fig6_benchmark():
    f = RESULTS / "s06_benchmark.csv"
    if not f.exists():
        print("  (benchmark not finished, skipping fig6)")
        return
    b = pd.read_csv(f)
    ceiling = json.loads((RESULTS / "s03_gate_report.json").read_text())["T1"]["r2_ceiling"]
    order = ["ECFP4", "CLASSICAL", "CLASSICAL+ECFP4", "QM", "ION", "QM+ION",
             "CLASSICAL+QM", "CLASSICAL+ION", "CLASSICAL+QM+ION", "ALL"]
    order = [o for o in order if o in set(b.features)]
    models = ["ridge", "rf", "lgbm"]
    pal = {"ridge": C["grey"], "rf": C["epi"], "lgbm": C["pdac"]}
    fig, axes = plt.subplots(2, 1, figsize=(7.8, 5.6), sharex=True)
    w = 0.8 / len(models)

    for ax, metric, ylab in [
            (axes[0], "r2_mean", "$R^2$, scaffold-grouped CV"),
            (axes[1], "spearman_mean", "Spearman $\\rho$, scaffold-grouped CV")]:
        sd = metric.replace("_mean", "_sd")
        for j, m in enumerate(models):
            sub = b[b.model == m].set_index("features").reindex(order)
            xs = np.arange(len(order)) + (j - (len(models) - 1) / 2) * w
            ax.bar(xs, sub[metric], width=w, yerr=sub[sd] / np.sqrt(50),
                   color=pal[m], label=m, capsize=1.6,
                   error_kw=dict(lw=.7, ecolor=C["dark"]))
        ax.axhline(0, color="k", lw=.8)
        ax.set_ylabel(ylab)

    axes[0].axhline(ceiling, color=C["ok"], lw=1.3, ls="--")
    axes[0].text(len(order) - .5, ceiling - .02,
                 f"reliability ceiling ({ceiling:.2f})", color=C["ok"],
                 fontsize=7.5, va="top", ha="right")
    axes[0].set_ylim(-0.22, ceiling + 0.10)
    axes[0].set_title("a  No feature set approaches the reliability ceiling", loc="left")
    axes[0].legend(fontsize=7.5, ncol=3, loc="upper left")
    axes[1].set_title("b  Rank correlation: the ionization block is the only one that "
                      "moves,\n     and not significantly after correction "
                      "($p$ = 0.18)", loc="left")
    axes[1].set_xticks(np.arange(len(order)))
    axes[1].set_xticklabels(order, rotation=30, ha="right", fontsize=7.5)
    _save(fig, "fig6_benchmark")


# ---------------------------------------------------------------- Figure 7
def fig7_dft():
    f = RESULTS / "s05_xtb_vs_dft.csv"
    if not f.exists() or len(pd.read_csv(f)) < 5:
        print("  (DFT validation not ready, skipping fig7)")
        return
    d = pd.read_csv(f)
    pairs = [("qm_e_homo", "dft_e_homo", "$E_{HOMO}$ (eV)"),
             ("qm_e_lumo", "dft_e_lumo", "$E_{LUMO}$ (eV)"),
             ("qm_gap", "dft_gap", "HOMO-LUMO gap (eV)"),
             ("qm_dipole", "dft_dipole", "dipole moment (D)")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.1))
    for ax, (a, b, lab) in zip(axes, pairs):
        m = d[[a, b]].dropna()
        ax.scatter(m[a], m[b], s=18, c=C["epi"], alpha=.65, edgecolor="none")
        rp = stats.pearsonr(m[a], m[b])[0]; rs = stats.spearmanr(m[a], m[b])[0]
        lo = min(m[a].min(), m[b].min()); hi = max(m[a].max(), m[b].max())
        ax.plot([lo, hi], [lo, hi], ls="--", c=C["grey"], lw=.9)
        ax.set_xlabel(f"GFN2-xTB"); ax.set_ylabel("B3LYP/6-31G*")
        ax.set_title(lab, loc="left", fontsize=9)
        ax.text(.04, .95, f"$r$={rp:.2f}\n$\\rho$={rs:.2f}", transform=ax.transAxes,
                va="top", fontsize=7.5,
                bbox=dict(fc="white", ec=C["grey"], lw=.5, alpha=.9, pad=2))
    fig.suptitle(f"Semiempirical vs DFT on the same geometry (n = {len(d)}): "
                 "ranks transfer, absolute values do not",
                 x=.01, y=1.06, ha="left", fontsize=10)
    fig.subplots_adjust(top=0.80, wspace=0.34)
    _save(fig, "fig7_xtb_vs_dft")


# ---------------------------------------------------------------- Figure 8
def fig8_conformer():
    d = pd.read_parquet(PROCESSED / "descriptors.parquet")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9))
    ax = axes[0]
    ax.scatter(d.qm_dipole, d.qmsd_dipole, s=15, c=C["pdac"], alpha=.5, edgecolor="none")
    ax.set_xlabel("Boltzmann-averaged dipole (D)")
    ax.set_ylabel("SD across conformers (D)")
    ax.set_title("a  Dipole moment is strongly\nconformer-dependent", loc="left")
    med = d.qmsd_dipole.median()
    ax.axhline(med, color=C["dark"], ls="--", lw=1)
    ax.text(.97, med, f" median SD = {med:.2f} D", ha="right", va="bottom",
            fontsize=7.5, transform=ax.get_yaxis_transform())
    ax = axes[1]
    for col, lab, c in [("qmsd_dipole", "dipole (D)", C["pdac"]),
                        ("qmsd_gap", "HOMO-LUMO gap (eV)", C["epi"])]:
        ax.hist(d[col].dropna(), bins=32, alpha=.6, color=c, label=lab)
    ax.set_xlabel("conformer spread"); ax.set_ylabel("compounds")
    ax.set_xlim(0, 4)
    ax.legend(fontsize=7.5)
    ax.set_title("b  A single-conformer descriptor\ncarries this much noise", loc="left")
    _save(fig, "fig8_conformer_sensitivity")


# ---------------------------------------------------------------- Figure 9
def fig9_naive_design():
    f = RESULTS / "s10_naive_2x2.csv"
    if not f.exists():
        print("  (naive-design results not ready, skipping fig9)")
        return
    t = pd.read_csv(f)
    js = json.loads((RESULTS / "s10_naive_design.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2),
                             gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    piv = (t.groupby(["endpoint", "split"]).r2.max().unstack()
            .reindex(["potency_pdac", "selectivity"])
            .reindex(columns=["random", "scaffold"]))
    x = np.arange(2); w = .36
    for j, sp in enumerate(["random", "scaffold"]):
        ax.bar(x + (j - .5) * w, piv[sp], width=w,
               color=[C["haem"], C["epi"]][j], label=f"{sp} split")
        for xi, v in zip(x + (j - .5) * w, piv[sp]):
            ax.text(xi, v + .012, f"{v:+.2f}", ha="center", va="bottom",
                    fontsize=7.5)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["raw pancreatic potency\n(the usual design)",
                        "corrected PDAC\nselectivity"], fontsize=8)
    ax.set_ylim(min(0, piv.min().min()) - .03, piv.max().max() * 1.22)
    ax.set_ylabel("$R^2$ (best of ridge / LightGBM)")
    ax.set_title("a  The same features, four framings", loc="left")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1]
    bars = {"pancreatic\npotency": js["transfer_r_pdac"],
            "NON-pancreatic\npotency": js["transfer_r_other"],
            "PDAC\nselectivity": js["transfer_r_selectivity"]}
    cols = [C["pdac"], C["haem"], C["grey"]]
    ax.bar(range(3), list(bars.values()), color=cols, width=.6)
    for i, v in enumerate(bars.values()):
        ax.text(i, v + .02, f"{v:+.2f}", ha="center", fontsize=8)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(bars), fontsize=7.5)
    ax.set_ylabel("correlation of out-of-fold predictions")
    ax.set_ylim(min(0, min(bars.values())) - .1, max(bars.values()) + .18)
    ax.set_title("b  A model trained only on pancreatic potency\n"
                 "transfers to lineages it never saw", loc="left")
    _save(fig, "fig9_naive_design")


# --------------------------------------------------------------- Figure 10
def fig10_robustness():
    f = RESULTS / "s11_endpoint_robustness.csv"
    if not f.exists():
        print("  (robustness results not ready, skipping fig10)")
        return
    t = pd.read_csv(f).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    y = np.arange(len(t))
    ax.barh(y - .19, t.rho_ion_delta_charge, height=.36,
            color=C["pdac"], label="ion-trapping gradient")
    ax.barh(y + .19, t.rho_qm_gap, height=.36,
            color=C["epi"], label="HOMO-LUMO gap")
    ax.axvline(0, color="k", lw=.7)
    ax.set_yticks(y); ax.set_yticklabels(t.label, fontsize=7.5)
    ax.set_xlabel("Spearman $\\rho$ with PDAC selectivity")
    ax.set_title("The ionization effect survives every endpoint definition;\n"
                 "the quantum one appears under none", loc="left")
    ax.legend(fontsize=7.5, loc="lower right")
    _save(fig, "fig10_endpoint_robustness")


# --------------------------------------------------------------- Figure 11
def fig11_mechanism_refuted():
    f = RESULTS / "s14_geneset_correlations.csv"
    if not f.exists():
        print("  (mechanism test not ready, skipping fig11)")
        return
    marg = pd.read_csv(f).set_index("geneset")
    ctrl = pd.read_csv(RESULTS / "s14_confound_controls.csv")
    glob = pd.read_csv(RESULTS / "s14_partial_global_axis.csv").set_index("geneset")
    adh = ctrl[ctrl.subset == "adherent_only"].set_index("geneset")

    sets = ["LYSOSOME", "LYSO_HYDROLASE", "V_ATPASE", "ABC_EFFLUX",
            "PROTEASOME", "RIBOSOME", "OXPHOS", "GOLGI"]
    sets = [x for x in sets if x in marg.index]
    role = {"LYSOSOME": C["pdac"], "LYSO_HYDROLASE": C["pdac"], "V_ATPASE": C["pdac"],
            "ABC_EFFLUX": C["haem"]}
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    y = np.arange(len(sets))[::-1]
    cols = [role.get(k, C["grey"]) for k in sets]
    ax.barh(y + .22, [marg.loc[k, "rho"] for k in sets], height=.4,
            color=cols, alpha=.45, label="marginal")
    ax.barh(y - .22, [adh.loc[k, "rho"] if k in adh.index else np.nan for k in sets],
            height=.4, color=cols, label="adherent lines only")
    ax.axvline(0, color="k", lw=.8)
    ax.set_yticks(y); ax.set_yticklabels(sets, fontsize=8)
    ax.set_xlabel("Spearman $\\rho$ (gene-set score vs weak-base susceptibility)")
    ax.set_title("a  The lysosomal signal is culture format", loc="left")
    ax.legend(fontsize=7.5, loc="lower right",
              handles=[Line2D([], [], color=C["grey"], lw=6, alpha=.45, label="marginal"),
                       Line2D([], [], color=C["grey"], lw=6, label="adherent lines only")])

    ax = axes[1]
    keys = [k for k in ["LYSOSOME", "LYSO_HYDROLASE", "V_ATPASE", "ABC_EFFLUX"]
            if k in glob.index]
    xs = np.arange(len(keys))
    vals = [glob.loc[k, "rho_partial"] for k in keys]
    ps = [glob.loc[k, "p"] for k in keys]
    ax.bar(xs, vals, color=[role.get(k, C["grey"]) for k in keys], width=.6)
    for x, v, pp in zip(xs, vals, ps):
        ax.text(x, v + (.004 if v >= 0 else -.004), f"p={pp:.3g}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(xs)
    ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=7.5)
    ax.set_ylabel("partial $\\rho$")
    ax.set_ylim(-0.09, 0.15)
    ax.set_title("b  After growth format, lineage and\n"
                 "     PC1-3, only efflux survives", loc="left")
    _save(fig, "fig11_mechanism_refuted")


# --------------------------------------------------------------- Figure 12
def fig12_two_numbers():
    """The whole argument in one panel: what is learnable, and what is not."""
    f1 = RESULTS / "s12_chembl_benchmark.csv"
    f2 = RESULTS / "s16_all_lineages.csv"
    if not (f1.exists() and f2.exists()):
        print("  (tier-2 or lineage results missing, skipping fig12)")
        return
    ch = pd.read_csv(f1).set_index("features")
    lin = pd.read_csv(f2)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5),
                             gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    order = ["CLASSICAL+ECFP4", "ECFP4", "CLASSICAL", "CLASSICAL+QM",
             "CLASSICAL+ION", "QM", "ION"]
    order = [o for o in order if o in ch.index]
    cols = [C["dark"] if o == "CLASSICAL+ECFP4" else
            (C["epi"] if "QM" in o or "ION" in o else C["grey"]) for o in order]
    ax.barh(np.arange(len(order))[::-1], [ch.loc[o, "r2"] for o in order],
            color=cols, height=.65)
    for i, o in enumerate(order):
        v = ch.loc[o, "r2"]
        ax.text(v + .01, len(order) - 1 - i, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(np.arange(len(order))[::-1])
    ax.set_yticklabels(order, fontsize=7.5)
    ax.set_xlim(0, .48)
    ax.set_xlabel("$R^2$, scaffold-grouped CV")
    ax.set_title("a  Raw potency IS learnable\n     (5,875 ChEMBL compounds)", loc="left")

    ax = axes[1]
    lin = lin.sort_values("best_r2")
    y = np.arange(len(lin))
    colr = [C["pdac"] if l == PDAC_CODE else C["grey"] for l in lin.lineage]
    ax.scatter(lin.ceiling_r2, y, s=30, c=C["ok"], marker="|", linewidth=2,
               label="reliability ceiling")
    ax.scatter(lin.best_r2, y, s=34, c=colr, zorder=3, label="achieved $R^2$")
    ax.hlines(y, lin.best_r2, lin.ceiling_r2, color=C["grey"], lw=.7, alpha=.5)
    ax.axvline(0, color="k", lw=.8, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels([f"$\\bf{{{l}}}$" if l == PDAC_CODE else l
                        for l in lin.lineage], fontsize=6.5)
    ax.set_xlabel("$R^2$")
    ax.set_title("b  Lineage selectivity is NOT,\n     in any of 25 cancer types", loc="left")
    ax.legend(fontsize=7, loc="lower right")
    _save(fig, "fig12_what_is_learnable")


def main():
    print("rendering figures ...")
    for fn in (fig1_variance, fig2_replication, fig3_pathway, fig4_iontrapping,
               fig5_lineage, fig6_benchmark, fig7_dft, fig8_conformer,
               fig9_naive_design, fig10_robustness, fig11_mechanism_refuted,
               fig12_two_numbers):
        try:
            fn()
        except Exception as exc:                             # noqa: BLE001
            print(f"  {fn.__name__} failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
