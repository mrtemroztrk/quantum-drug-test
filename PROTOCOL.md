# Analysis protocol

This document states what was decided **before** looking at model performance,
so that the confirmatory claims in this study can be told apart from the
exploratory ones. Anything not listed under "Confirmatory" is exploratory and
is reported as such.

## 1. Question

Do quantum chemical descriptors, or pH-dependent ionization descriptors, explain
pancreatic-cancer-selective drug activity better than classical 2D descriptors?

The motivating claim in the literature is that classical descriptors miss
electronic properties that determine whether a drug works against pancreatic
ductal adenocarcinoma (PDAC). We test that claim, and we test the alternative
that the relevant physics is ionization rather than frontier-orbital structure.

## 2. Endpoint

**Not** raw potency. Raw ln IC50 on a pancreatic cell line is dominated by two
nuisance terms:

| term | meaning |
|---|---|
| compound main effect | general cytotoxicity — a microtubule poison kills everything |
| cell-line main effect | intrinsic fragility of a given line |

Both are removed by NaN-tolerant Tukey median polish of the drug x cell-line
ln IC50 matrix,

```
ln IC50[d,c] = mu + alpha[d] + beta[c] + residual[d,c]
```

and the endpoint is the lineage contrast on the residuals:

```
SELECTIVITY[d] = median(residual[d, PDAC lines]) - median(residual[d, other lines])
```

Negative = more potent on PDAC than the compound's own general potency and
those lines' general sensitivity predict. GDSC1 and GDSC2 are processed
independently so their agreement can be measured.

## 3. Gate conditions (decided before descriptor computation)

The study only proceeds to descriptor modelling if **both** hold:

- **G1** the endpoint replicates across the two independent screens at
  Pearson r > 0.4, p < 0.01;
- **G2** a blinded biological control passes — GDSC pathway annotations, never
  used to build the endpoint, show ERK/MAPK inhibitors enriched among
  PDAC-selective compounds at p < 0.01.

If either fails the result is reported as a negative finding and no descriptor
benchmark is run. *(Outcome: G1 r = 0.509, p = 1.2e-7; G2 p = 9.6e-8. Both passed.)*

## 4. Confirmatory hypotheses

**H1 (primary, one-sided).** The ion-trapping gradient `ion_delta_charge` —
the fractional cationic charge gained on going from pH 7.4 to pH 6.5 —
correlates **positively** with selectivity, i.e. weak bases are *less* potent
on PDAC than expected. One descriptor, one test, direction fixed in advance.

**H2 (supporting, one-sided).** Weak bases (basic pKa in 5–9) have higher
selectivity than non-bases.

**H3 (specificity).** The H1 contrast is repeated in every other lineage. This
control decides the interpretation and can refute the tumour-acidosis reading:
GDSC lines grow in buffered medium at pH ~7.4 with no stroma, so an effect
present in all lineages is general physicochemistry, not pancreatic acidosis.

**H4 (confounders).** H1 is repeated as a partial correlation given Crippen
logP, molecular weight and the compound's own general potency.

## 5. Benchmark design

- **Splits.** Bemis–Murcko scaffold-grouped 10-fold CV, 5 repeats. No scaffold
  appears in both train and test. Random splits are not reported.
- **Baseline.** RDKit 2D descriptors **and** ECFP4, preprocessed and tuned
  identically to every other feature set. Beating a weak baseline proves nothing.
- **Feature sets.** ECFP4; CLASSICAL; CLASSICAL+ECFP4; QM; ION; QM+ION;
  CLASSICAL+QM; CLASSICAL+ION; CLASSICAL+QM+ION; ALL.
- **Learners.** Ridge, random forest, LightGBM.
- **Comparison statistic.** Nadeau–Bengio corrected resampled t-test against
  CLASSICAL+ECFP4. An ordinary paired t-test over CV folds is anti-conservative
  because the training sets overlap.
- **Ceiling.** All R² values are also reported as a fraction of the endpoint's
  cross-screen reliability (R² = 0.67). A model cannot beat the assay.
- **Negative control.** The whole pipeline is re-run on permuted labels and
  must collapse to R² ≤ 0.

## 6. Level of theory

Every molecule: GFN2-xTB over an ETKDGv3/MMFF94 conformer ensemble, Boltzmann
averaged at 298.15 K, with the conformer spread retained as a descriptor.
Vertical IP and EA come from ΔSCF, not Koopmans — GFN2-xTB eigenvalues sit on a
contracted scale and Koopmans-based electrophilicity comes out near 30 eV
instead of the 1–5 eV range real organics occupy.

A stratified subset is recomputed at B3LYP/6-31G\* (RI-J) on the same geometry
to measure how well the semiempirical descriptors rank-order against DFT.

## 6b. Mechanism follow-up (added after H3, and pre-committed before running)

H3 showed the weak-base penalty is epithelial rather than pancreatic, and
lysosomal sequestration is the natural explanation. Before touching expression
data we fixed what would count as support and what would count as refutation:

- **support** requires the lysosomal association to survive (i) restriction to
  adherent lines, (ii) partial correlation on growth properties and lineage,
  and (iii) partial correlation on the leading expression principal components;
  and requires the four control gene sets not to behave the same way;
- **refutation** is any of those controls removing it;
- **ABC efflux is a competing hypothesis, not a control** — many weak bases are
  P-glycoprotein substrates, and it is judged by the same three criteria.

*(Outcome: refuted. The lysosomal association is zero inside adherent lines and
after partialling. Only ABC efflux survives, weakly.)*

## 7. Stopping rule

The analysis is complete when the benchmark, the confirmatory tests and the DFT
validation have all run once. No feature set, learner or endpoint variant is
added after seeing benchmark results; anything added later is labelled
exploratory in the manuscript.

## 8. Known limitations, stated up front

- GDSC compounds are ~620 in total and 376 after structure resolution and QC.
  This is a hypothesis-testing sample, not a deep-learning-scale one.
- 61–73% of GDSC IC50 values are extrapolated above the top tested
  concentration; a censoring-sensitivity analysis is reported.
- Dimorphite-DL underestimates amine pKa by roughly 0.8–1.3 units against
  literature values. Rank order, which is what the models use, is preserved.
- 2D monolayer culture has no stroma, no interstitial pressure and no acidic
  microenvironment. This dataset therefore **cannot** test stromal penetration,
  and no claim about it is made.
