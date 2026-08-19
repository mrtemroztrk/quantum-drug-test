# Quantum, classical and ionization descriptors of pancreatic-cancer-selective drug activity

A fully open-data, fully reproducible test of a claim that circulates widely in
the virtual-screening literature: that **quantum chemical descriptors capture
something about pancreatic cancer drug activity that classical descriptors
miss**.

We test it properly — and we test the alternative hypothesis that the physics
that actually matters is *ionization*, not frontier-orbital structure.

Everything here runs on a laptop from public data. No wet lab, no HPC, no
licences.

---

## Why the usual version of this study does not work

The standard design is: pull PANC-1 / MIA PaCa-2 IC50 values from ChEMBL, split
into "active" and "inactive", compute DFT descriptors, train a classifier,
report AUC. That design has a fatal flaw, and this repository measures its size:

> **76–78% of the variance in ln IC50 is general compound cytotoxicity.**
> Only about 5% of total variance is lineage-specific.

A model trained on raw pancreatic potency is therefore mostly learning *"is this
a cytotoxin?"*, not *"is this pancreas-selective?"*. And that general-potency
axis is exactly what you would guess: mitosis and cytoskeleton agents are 5.8%
of the compound set but 20% of the forty most generally potent compounds
(hypergeometric p = 1.0e-3), and 19 of those forty act through mitosis, DNA
replication or the cell cycle. High scores in that setting substantially
measure how well a model recognises generic cytotoxic chemotypes
(`results/s13_general_potency_classes.csv`).

There is a second flaw. The mechanism usually invoked — penetration of the dense,
acidic PDAC stroma — cannot be tested with 2D monolayer IC50 data at all. Those
wells contain no stroma, no interstitial pressure and buffered medium at pH 7.4.
We say so explicitly and do not make claims the data cannot support.

## What this study does instead

**1. Build an endpoint that is not general cytotoxicity.**
The drug × cell-line ln IC50 matrix from GDSC 8.5 (969 lines, 542 compounds) is
decomposed by NaN-tolerant Tukey median polish into a compound main effect, a
cell-line main effect and a residual. PDAC selectivity is the lineage contrast
*on the residual*: 29 pancreatic lines against the rest of the panel.

**2. Gate the project on whether the endpoint is real, before computing anything expensive.**

| gate | result |
|---|---|
| replicates across GDSC1 vs GDSC2 (independent screens) | **r = 0.509**, p = 1.2e-7 |
| implied reliability ceiling on R² | **0.67** |
| blinded pathway control: ERK/MAPK inhibitors are PDAC-selective | **p = 9.6e-8** |
| upstream RTK inhibitors are *not* selective (KRAS is downstream) | **p = 4.5e-5** |

The blinded control recovers KRAS biology from the statistics alone — GDSC's own
pathway labels were never used to build the endpoint. Trametinib, selumetinib,
PD0325901, refametinib and CI-1040 come out as the most PDAC-selective compounds
in the panel; venetoclax and the PI3K/AKT/mTOR series come out as the most
resistant. It also reproduces the clinical observation that receptor-level
inhibition fails in PDAC while direct MEK/ERK inhibition works.

**3. Compute three descriptor families over 376 compounds.**

| family | what it is | n |
|---|---|---|
| classical | RDKit 2D descriptors + ECFP4 | 132 + 2048 |
| quantum | GFN2-xTB over a Boltzmann-weighted conformer ensemble; ΔSCF IP/EA; conceptual-DFT indices; conformer spread retained | 22 |
| ionization | Dimorphite-DL titration → effective pKa, net charge and logD at pH 6.5 vs 7.4, **ion-trapping gradient** | 17 |

A stratified subset is recomputed at **B3LYP/6-31G\*** on the same geometry, so
the "your level of theory is too low" objection is answered with data rather
than argument. On 31 molecules, GFN2-xTB and DFT agree on **rank**
(Spearman 0.84-0.96) while differing by a near-constant offset in absolute
terms (for the orbital energies MAE equals the bias exactly). A constant offset
is absorbed by any model, so the null benchmark below cannot be blamed on the
level of theory — DFT descriptors would have ordered these compounds almost
identically.

**4. Test one pre-specified directional hypothesis, not 168 descriptors.**

Ion trapping predicts a *sign* before any data is seen: a weak base gains
cationic charge as pH falls, ionised molecules cross membranes poorly, so weak
bases should lose potency. That is one one-sided test.

| test | result |
|---|---|
| H1 ion-trapping gradient vs selectivity (one-sided, pre-specified) | ρ = +0.146, **p = 0.0023** |
| high vs low ion-trapping tertile | Cliff's δ = +0.21, p = 0.0018 |
| H2 weak bases (pKa 5–9) more PDAC-resistant | p = 0.013 |
| H4 partial correlation given logP, MW, general potency | ρ = +0.174, p = 0.001 — **strengthens** |
| H5 bootstrap (10,000 resamples) | ρ = +0.145, 95% CI [+0.043, +0.245] |
| H5 leave-one-scaffold-out (357 scaffolds) | ρ ∈ [+0.139, +0.154], 100% stay positive |
| H5 leave-one-compound-out | max shift in ρ = 0.0079 |

The effect is not a lipophilicity artefact: controlling for logP makes it larger,
not smaller. It is not carried by one congeneric series, and no single compound
moves it. No quantum descriptor survives the same controls.

**5. Run the specificity control that decides what it means.**

Repeating H1 in all 25 lineages shows the weak-base penalty is **not
pancreas-specific**. PAAD is the strongest of 25, but the pattern tracks tissue
architecture: positive across solid epithelial lineages, reversed in
haematological and neuroendocrine ones.

> solid epithelial mean ρ = +0.058 · haematological mean ρ = −0.080 · **p = 6.0e-5**

Since these are 2D cultures in buffered medium, tumour acidosis cannot be the
cause: the mechanism has to be cell-intrinsic. That is a **more general** claim
than the pancreas-only one it replaces — and the opposite of what the popular
"PDAC is uniquely different" framing predicts.

**6. Test the obvious mechanism directly — and report that it fails.**

The natural explanation is lysosomal sequestration: adherent epithelial lines
have far more lysosomal capacity than suspension-grown blood lines. We tested it
against Cell Model Passports RNA-seq (766 lines, 182 genes) rather than leaving
it as a story. Each line gets its own weak-base susceptibility, computed across
compounds on the interaction residual, so no lineage label enters the analysis.
That per-line quantity replicates across the two screens (ρ = 0.28, p = 1.7e-15).

| gene set | marginal ρ | adherent lines only | + growth, lineage, PC1–3 |
|---|---|---|---|
| LYSOSOME | +0.190 *** | **−0.022 (p = 0.66)** | −0.028 (p = 0.45) |
| LYSO_HYDROLASE | +0.212 *** | — | −0.047 (p = 0.20) |
| V_ATPASE | +0.134 *** | +0.040 (p = 0.42) | +0.077 (p = 0.034) |
| **ABC_EFFLUX** (competing) | **+0.313** *** | **+0.158 (p = 0.001)** | **+0.097 (p = 0.007)** |
| PROTEASOME / RIBOSOME / OXPHOS / GOLGI (controls) | mixed | ns | — |

**The lysosomal hypothesis is refuted by its own test.** The marginal
correlation is entirely explained by culture format and lineage; inside adherent
lines it is zero. Two subunits of the same V-ATPase complex correlate in
opposite directions, and 109 of 182 genes reach FDR < 0.05 — the signature of one
dominant expression axis, not a pathway. The only association that survives
growth properties, lineage and the top three expression PCs (57.6% of variance)
is **ABC efflux transporter expression**, and it is weak (ρ = 0.10).

**7. Apply the same killer control to our own headline finding.**

The control that destroyed the lysosomal association — hold culture format
fixed — threatens the lineage reversal too, because every haematological lineage
in GDSC is grown in suspension. So we ran it on our own result:

| comparison | n | p |
|---|---|---|
| epithelial > haematological, all lines | 433 vs 208 | 6.1e-34 |
| adherent > suspension, all lines | 418 vs 158 | 4.8e-25 |
| **epithelial > haematological, adherent lines only** | **306 vs 27** | **1e-06** |
| susceptibility varies across the 9 adherent epithelial lineages (format constant) | 179 | 0.010 |

**The reversal survives.** Inside adherent lines alone, epithelial lines sit at
+0.0241 and haematological lines at -0.0510. And
susceptibility still varies across adherent epithelial lineages, a comparison in
which culture format does not vary at all.

That asymmetry is the point. The same control was applied to the lysosomal
gene-set association and to the lineage reversal. One went to zero and the other
did not — and we only know which is which because it was run on both. The
lineage pattern stands; its mechanism is open, with efflux the leading
surviving candidate.

**7. Benchmark the three families honestly.**

Three learners × ten feature sets, Bemis–Murcko scaffold-grouped 10-fold CV × 5
repeats, compared by Nadeau–Bengio corrected resampled t-test:

> Best out-of-scaffold R² = **+0.024** (random forest on ECFP4) — **3.5% of the
> reliability ceiling**. Every feature set is statistically indistinguishable
> from the classical baseline on both R² and Spearman. Permuted-label controls
> collapse to R² ≤ 0.

The ionization block gives the largest rank improvement (Δρ = +0.103) but does
not reach significance after correction (p = 0.18). A single pre-specified
directional test detects the effect; a 2,048-feature model under scaffold splits
cannot exploit it. That is what a real-but-small effect looks like, and it is an
argument for stating hypotheses rather than screening descriptors.

**8. Show what the standard design would have reported.**

Holding features and learner fixed and changing only the endpoint and the split:

| framing | R² |
|---|---|
| raw pancreatic potency + random split (**the usual design**) | **+0.283** |
| corrected PDAC selectivity + scaffold split | **-0.003** |

And the test that settles what the first number means — a model trained *only*
on pancreatic potency, evaluated out-of-fold:

| predicts | r |
|---|---|
| pancreatic potency | +0.472 |
| **non-pancreatic** potency | +0.475 |
| PDAC selectivity | +0.031 |

It transfers perfectly to lineages it never saw and knows nothing about
pancreatic selectivity. Across compounds, pancreatic and non-pancreatic potency
correlate at **r = 0.973**. "Active against pancreatic cancer" and
"active against anything" are very nearly the same variable.

**9. Ask whether ANY cancer type is different.**

The PDAC benchmark is one case; the same machinery answers it for every lineage
in GDSC, each against its own reliability ceiling.

> Across **25 lineages**: median best out-of-scaffold R² = **-0.005**.
> The best anywhere is **+0.066** (SCLC), 8% of that lineage's own
> ceiling. **No lineage exceeds R² = 0.10.** Median reliability ceiling 0.674.

Learnability does not track the reliability ceiling (ρ = 0.26, p = 0.21), so this
is not an assay-noise limitation — several lineages have *more* reproducible
endpoints than PDAC (COREAD 0.84, KIRC 0.84, ALL 0.82) and are no more
predictable. The PDAC null is not a peculiarity of pancreatic cancer; it is what
this task looks like everywhere.

Rank correlation tells a softer story: Spearman is positive in 24/25
lineages (median +0.168). There is a weak, consistent ability to *order*
compounds that never becomes calibrated prediction.

**10. Convert the ionization finding into something predictive.**

The effect is an interaction, so a compound-level model cannot exploit it by
construction. Tested properly on the drug × cell-line matrix, with the circular
version avoided — each line's susceptibility β is estimated only from training
compounds, or for held-out lines predicted from expression alone:

| test | result |
|---|---|
| drug-blind: ionization × line susceptibility | r = +0.0432 vs +0.0103 without the interaction |
| **line-blind: β predicted from expression** | **ρ = +0.404, p = 1.7e-31** |
| …within adherent lines only (control) | **ρ = +0.186, p = 1.3e-04** |
| per-line β vs one global constant | r = +0.0445 vs +0.0103 |

So a cell line's susceptibility to ionized compounds is a **real,
transcriptome-encoded property** — most of the marginal ρ = 0.40 was lineage
being read back out of expression, but ρ = 0.19 survives inside adherent lines
alone. The effect on actual response prediction remains small (r ≈ 0.04): a real
mechanism of modest magnitude, which is what we report.

**11. Replicate at scale, in an independent chemical space — and find what IS learnable.**

The GDSC analysis has 376 compounds. A reviewer is entitled to call that
underpowered, so the whole comparison is repeated on **5,875 ChEMBL
compounds from 906 publications** (2,704 scaffolds), using the raw
pancreatic-potency endpoint the literature actually models.

| feature set | R² (scaffold-split) | vs baseline |
|---|---|---|
| **CLASSICAL+ECFP4** | **+0.388** | baseline |
| ECFP4 | +0.359 | worse (p = 0.016) |
| CLASSICAL | +0.345 | worse |
| CLASSICAL+QM | +0.345 | worse |
| CLASSICAL+ION | +0.349 | worse |
| QM alone | +0.179 | — |
| ION alone | +0.122 | — |
| everything | +0.383 | no difference (p = 0.35) |

**This is the result that completes the argument.** Raw potency is strongly
predictable out of scaffold at scale — R² = 0.39, ρ = 0.59 on 5,875
compounds. Lineage selectivity is not predictable in any of 25 cancer types.
The field's models work; they simply do not predict what they are claimed to
predict.

It also sharpens the quantum result. QM descriptors are **not uninformative** —
on their own they reach R² = 0.18. They are *redundant*: adding them to
classical descriptors changes nothing, and the full set is statistically
indistinguishable from CLASSICAL+ECFP4. "Uninformative" and "redundant" are
different claims and only the second is true.

Finally, an honest failure. On this raw-potency endpoint the pre-specified
ion-trapping direction **does not hold** (ρ = +0.128, wrong sign, one-sided
p = 1). We think this is the endpoint rather than the hypothesis: ChEMBL is
enriched in medicinal-chemistry-optimised compounds, where basic amines are
added for solubility, so basicity correlates with being an optimised drug. It is
a design bias, and it is exactly why the corrected endpoint exists. But the
prediction failed where we tested it, and we say so.

---

## Repository layout

```
src/
  config.py                 paths, constants, physiological pH values
  s00_download.py           GDSC 8.5 bulk download
  s01_build_endpoint.py     median polish + permutation inference
  s02_fetch_structures.py   PubChem structure resolution
  s03_signal_test.py        five gate tests (T1-T5)
  descriptors.py            the three descriptor families
  s04_compute_descriptors.py
  s05_dft_validation.py     GFN2-xTB vs B3LYP/6-31G*
  s06_benchmark.py          scaffold-split benchmark, Nadeau-Bengio tests
  s07_mechanism.py          H1-H4 confirmatory tests
  s08_figures.py            publication figures
  s09_chembl_replication.py ChEMBL tier-2 dataset (6,280 compounds)
  s10_naive_design.py       what the standard design would report
  s11_endpoint_robustness.py  five endpoint definitions
  s12_chembl_analysis.py    tier-2 benchmark
  genesets.py               lysosomal, efflux and control gene sets
  s14_lysosome_mechanism.py direct test of the proposed mechanism
  s15_growth_format_check.py  the same control applied to our own finding
  s16_all_lineages.py       the benchmark repeated for all 25 lineages
  s17_interaction_term.py   non-circular test of predictive value
tests/test_statistics.py    ground-truth checks for every statistical helper
run_all.sh                  one-command reproduction
results/                    every table referenced above
figures/                    fig1-fig8, png + pdf
PROTOCOL.md                 what was decided before seeing model performance
```

## Reproducing

```bash
pip install -r requirements.txt
cd src
python s00_download.py          # ~50 MB from Sanger
python s01_build_endpoint.py
python s02_fetch_structures.py  # PubChem, rate-limited, ~20 min
python s03_signal_test.py       # gate tests
python s04_compute_descriptors.py
python s05_dft_validation.py    # slow; B3LYP on ~50 molecules
python s06_benchmark.py
python s07_mechanism.py
python s08_figures.py
```

Seeded throughout (`RANDOM_SEED = 20260819`).

## Data sources

All open access, no credentials required.

- **GDSC release 8.5** — dose-response, cell-line and compound annotation,
  Wellcome Sanger Institute, <https://www.cancerrxgene.org>
- **PubChem PUG-REST** — structures
- **ChEMBL 37** — used for the replication set

## Methods notes worth knowing about

- **Scaffold splits only.** Random splits are not reported. With congeneric
  series in the data a random split measures scaffold memorisation.
- **Nadeau–Bengio corrected t-tests.** Plain paired t-tests over overlapping CV
  folds are anti-conservative and routinely produce p < 1e-6 for differences
  that do not replicate.
- **ΔSCF, not Koopmans.** GFN2-xTB eigenvalues sit on a contracted scale;
  Koopmans-based electrophilicity comes out near 30 eV instead of 1–5 eV.
- **Fold-local winsorisation.** RDKit's `Ipc` reaches 4.6e23 here and on its own
  drove the ridge baseline to R² = −1.05 ± 5.94. Clipping is fit on the training
  fold only, and fingerprint bits are excluded so sparse bits are not zeroed.
- **Conformer ensembles.** Dipole moments vary by ~1.4 D (median) across
  conformers of the same molecule. Single-conformer gas-phase descriptors, which
  most published QSAR studies use, carry that much noise by construction.
