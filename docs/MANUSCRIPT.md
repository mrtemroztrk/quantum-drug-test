# General cytotoxicity, not quantum structure, dominates pancreatic cancer drug-sensitivity models

*Draft manuscript. Section 3.8 awaits the DFT validation run; everything else
is filled from `results/`.*

---

## Abstract

Virtual-screening studies increasingly propose that quantum chemical
descriptors capture determinants of anticancer activity that classical
physicochemical descriptors miss, and pancreatic ductal adenocarcinoma (PDAC)
is a frequent target for this claim because of its dense, acidic
microenvironment. We tested it on 376 compounds profiled across 969 cancer cell
lines (GDSC release 8.5), using an endpoint constructed to be free of general
cytotoxicity. Median-polish decomposition of the drug × cell-line ln IC50
matrix shows that 76–78% of potency variance is compound-level general
cytotoxicity and only ~5% is lineage-specific, meaning that models trained on
raw pancreatic potency are largely learning which compounds are cytotoxic at
all. Our corrected PDAC-selectivity endpoint replicates across two technically
independent screens at r = 0.51, implying a reliability ceiling of R² = 0.67,
and passes a blinded biological control: ERK/MAPK inhibitors emerge as the most
PDAC-selective class (p = 9.6 × 10⁻⁸) while upstream receptor tyrosine kinase
inhibitors do not (p = 4.5 × 10⁻⁵), recovering the KRAS-driven pharmacology of
PDAC without using any pathway annotation. Against this endpoint, frontier
orbital descriptors computed at GFN2-xTB with ΔSCF ionisation potentials and
validated against B3LYP/6-31G\* carry no signal that survives correction for
lipophilicity. A pre-specified, one-sided test of the ion-trapping hypothesis is
confirmed instead (ρ = +0.146, p = 0.0023): compounds that gain cationic charge
between pH 7.4 and 6.5 are less potent than expected, an effect that
*strengthens* after controlling for logP, molecular weight and general potency.
Critically, a specificity control across all 25 lineages shows the effect is not
pancreatic: it tracks tissue architecture, positive across solid epithelial
lineages and reversed in haematological ones (p = 6.0 × 10⁻⁵). We conclude that
the widely proposed "quantum blind spot" in PDAC drug discovery is not
supported, that the reproducible physicochemical signal in these data is
ionisation rather than frontier-orbital structure, and that it reflects
cell-intrinsic weak-base sequestration rather than tumour acidosis.

---

## 1. Introduction

*Points to make:*

1. The volume of "AI + descriptors + cancer cell line" literature, and the
   editorial fatigue with binary active/inactive classifiers that offer no
   mechanism.
2. The specific circulating claim: classical descriptors (and Lipinski-style
   filters) are blind to electronic structure; DFT descriptors — HOMO–LUMO gap,
   dipole moment, electrostatic potential — should therefore predict activity
   in PDAC, whose dense desmoplastic stroma and acidic extracellular pH are
   said to defeat otherwise "drug-like" molecules.
3. **Why that argument does not survive contact with the data.** Two problems,
   both structural rather than technical:
   - *Endpoint confounding.* Potency on a pancreatic line is mostly general
     cytotoxicity. We quantify this rather than assert it.
   - *Mechanism–endpoint mismatch.* 2D monolayer IC50 assays contain no stroma,
     no interstitial pressure and buffered medium at pH 7.4. They cannot
     test stromal penetration, whatever descriptors are used.
4. What a defensible version of the question looks like, and what we do about
   each problem.
5. State the alternative hypothesis explicitly: if pH-related physics matters
   for drug uptake, the governing quantity is pKa-driven ionisation
   (ion trapping; Mahoney et al. 2003; Gerweck & Seetharaman 1996), not dipole
   moment or orbital energies.

## 2. Methods

### 2.1 Drug-sensitivity data
GDSC release 8.5, GDSC1 and GDSC2 processed independently. QC: `WEBRELEASE = Y`,
curve RMSE ≤ 0.3, non-null LN_IC50 and lineage. Censoring (IC50 extrapolated
above the top tested concentration) flagged and used in a sensitivity analysis.
Final matrices: GDSC1 378 drugs × 787 lines, GDSC2 286 × 782.

### 2.2 The PDAC-selectivity endpoint
NaN-tolerant Tukey median polish; endpoint is the median residual contrast
between 29 PAAD lines and the rest. Inference by permutation of the lineage
label across cell lines (2000 permutations), Benjamini–Hochberg FDR. Consensus
across screens by inverse-variance weighting.

### 2.3 Structures
PubChem PUG-REST, primary name then synonyms, 384/501 resolved (76.6%).
Standardisation: largest fragment, neutralisation, sanitisation.

### 2.4 Descriptors
Three families — classical (132 RDKit 2D + 2048-bit ECFP4), quantum (22), and
ionisation (17). Quantum descriptors from GFN2-xTB (tblite) over ETKDGv3/MMFF94
conformer ensembles, Boltzmann-weighted at 298.15 K, with conformer spread
retained as its own descriptor. Vertical IP/EA by ΔSCF. Ionisation descriptors
from Dimorphite-DL titration over pH 1–13 in 0.25 steps, with effective pKa
values extracted from unit-decomposed charge transitions and fractional charge
computed by Henderson–Hasselbalch.

### 2.5 DFT validation
Stratified subset recomputed at B3LYP/6-31G\* with RI-J on the lowest-energy
GFN2-xTB geometry. `[FIGURE 7]`

### 2.6 Modelling
Bemis–Murcko scaffold-grouped 10-fold CV × 5 repeats; ridge, random forest,
LightGBM; fold-local winsorisation of continuous descriptors; comparisons by
Nadeau–Bengio corrected resampled t-test; permuted-label negative control.

## 3. Results

### 3.1 Three quarters of potency variance is not tumour-type specific
`Figure 1`, `results/t2_variance_decomposition.csv`

### 3.2 The corrected endpoint replicates, and sets a ceiling
`Figure 2`. r = 0.509 across screens; Spearman 0.292, i.e. the endpoint is
reliable at the tails and noisy in the middle — a fact that constrains how the
benchmark should be read.

### 3.3 A blinded control recovers KRAS pharmacology
`Figure 3`. MEK/ERK inhibitors most selective; RTK inhibitors not. This is the
in-silico counterpart of erlotinib's marginal benefit in PDAC.

### 3.4 Pancreas is not an outlier among lineages
PAAD ranks 18/25 by spread of selectivity scores; haematological lineages show
far more lineage-specific pharmacology. `results/t3_lineage_comparison.csv`

### 3.5 No descriptor family predicts selectivity out of scaffold
`Figure 6`, `results/s06_benchmark.csv`, `results/s06_headtohead.csv`

Across 3 learners x 10 feature sets, the best out-of-scaffold R^2 is
**+0.024** (random forest on ECFP4), i.e. 3.5% of the reliability ceiling.
Every feature set is statistically indistinguishable from the
CLASSICAL+ECFP4 baseline under the Nadeau-Bengio corrected test, on both R^2
and Spearman. The ionization block gives the largest positive rank shift
(delta rho = +0.103) but does not reach significance after correction
(p = 0.18). Permuted-label controls collapse to R^2 = -0.01 to -0.18,
confirming no leakage.

Note the apparent tension with 3.6 below: a single pre-specified directional
test detects a small effect that a 2,048-feature model under scaffold splits
cannot exploit. That is the expected pattern for a real but small effect, not
a contradiction - and it is an argument for stating hypotheses rather than
screening descriptors.

### 3.6 A pre-specified ionisation effect is confirmed
`Figure 4`. H1 ρ = +0.146, one-sided p = 0.0023; tertile Cliff's δ = +0.21;
partial correlation given logP/MW/potency ρ = +0.174, p = 0.001.

### 3.7 The effect is epithelial, not pancreatic
`Figure 5`. Solid epithelial ρ = +0.058 vs haematological ρ = −0.080,
p = 6.0 × 10⁻⁵.

### 3.7b The obvious mechanism for it is wrong
`Figure 11`, `results/s14_*.csv`

Lysosomal sequestration is the natural reading of 3.7 and we tested it rather
than asserting it. Each of 766 cell lines was given its own weak-base
susceptibility — the correlation across compounds between the ion-trapping
gradient and the interaction residual — a quantity that uses no lineage label
and replicates across the two screens (ρ = 0.28, p = 1.7 × 10⁻¹⁵). It was then
regressed on Cell Model Passports RNA-seq gene-set scores.

The marginal correlation with lysosomal expression is strong (ρ = +0.19,
q = 2.7 × 10⁻⁷) and **entirely spurious**. Inside adherent lines alone it is
ρ = −0.022 (p = 0.66); after partialling growth properties, lineage and the
first three expression principal components (57.6% of variance) it is
ρ = −0.028 (p = 0.45). Two subunits of the same V-ATPase complex correlate in
opposite directions (ATP6V0A2 −0.28, ATP6V0A4 +0.25), and 109 of 182 genes
reach FDR < 0.05: this is one dominant expression axis, not a pathway.

The only association surviving every control is **ABC efflux transporter
expression** (ρ = +0.097, p = 0.007), which is mechanistically coherent —
cationic amphiphiles are classic P-glycoprotein and BCRP substrates — but weak.

We therefore report 3.7 as a robust observation whose mechanism is open, with
efflux the leading surviving candidate, and we retract the lysosomal reading.

### 3.7c The reversal itself survives the control that killed the mechanism
`results/s15_*.csv`

Every haematological lineage in GDSC is grown in suspension, so the same
confound could in principle explain 3.7. Held to the same standard as 3.7b, it
does not: within adherent lines alone, epithelial lines sit at +0.024 and
haematological lines at -0.051 (p = 1 x 10^-6, n = 306 vs 27), and
susceptibility still varies across the nine adherent epithelial lineages
(Kruskal-Wallis p = 0.010), a comparison in which culture format is constant.

The asymmetry is the evidence. One control, applied to both a gene-set
association and to our own headline result, removed one and left the other.

### 3.8 Semiempirical descriptors rank-order like DFT
`Figure 7`, `results/s05_xtb_dft_agreement.csv`

The obvious escape from a null result on quantum descriptors is that GFN2-xTB is
too crude and real DFT would have worked. We closed it. On 31 molecules
recomputed at B3LYP/6-31G* (RI-J) on the identical geometry:

| property | Pearson r | Spearman rho | MAE | bias |
|---|---|---|---|---|
| E_HOMO | 0.924 | 0.904 | 4.33 eV | -4.33 eV |
| E_LUMO | 0.970 | 0.962 | 6.30 eV | -6.30 eV |
| HOMO-LUMO gap | 0.891 | 0.853 | 1.97 eV | -1.97 eV |
| dipole moment | 0.871 | 0.840 | 0.93 D | +0.32 D |

Absolute agreement is poor and expected to be: GFN2-xTB eigenvalues sit on a
contracted scale, and for the orbital energies the mean absolute error equals
the bias exactly, i.e. the discrepancy is a constant offset rather than scatter.
Rank agreement is what a QSAR descriptor needs, and it is high
(rho = 0.84-0.96).

A constant offset is absorbed by any model, and any descriptor set that orders
molecules the same way produces the same model. The null benchmark in 3.5
therefore cannot be attributed to the level of theory: DFT descriptors would
have ranked these compounds almost identically and would have given
substantially the same result.

### 3.9 Single-conformer descriptors carry substantial noise
`Figure 8`. Median across-conformer SD of the dipole moment is ~1.4 D.

### 3.10 What the standard design would have reported
`Figure 9`, `results/s10_naive_2x2.csv`

Holding features and learner fixed and changing only the endpoint and the
split, the conventional framing (raw pancreatic potency, random split) yields
**R^2 = +0.283** while the corrected framing yields
**R^2 = -0.003**.

The transfer test settles what the first number means. A model trained only on
pancreatic potency predicts pancreatic potency at r = +0.472
and *non-pancreatic* potency at r = +0.475 - indistinguishable -
while carrying almost no information about pancreatic selectivity
(r = +0.031). Across compounds, pancreatic and non-pancreatic
potency correlate at **r = 0.973**. On this evidence,
"active against pancreatic cancer" and "active against anything" are very
nearly the same variable.

### 3.11 The finding does not depend on the endpoint definition
`Figure 10`, `results/s11_endpoint_robustness.csv`

Across five endpoint constructions the ionization effect has the predicted sign
in 5/5 and reaches one-sided p < 0.05 in 4/5. The single failure (E3) is the
one definition that does not remove the cell-line effect, which is mechanistically
consistent. The HOMO-LUMO gap association is comparably sign-stable (4/5) but
does not survive the lipophilicity control and adds nothing multivariately.

## 4. Discussion

1. **The negative result and why it is informative.** The claim under test is
   specific and testable, and it fails on a well-powered, correctly-specified
   endpoint. Reported successes in this area are consistent with endpoint
   confounding plus random splits.
2. **The positive result and its correct scope.** Ion trapping is real,
   directional, pre-specified, and independent of lipophilicity — but it is not
   pancreatic. Claiming pancreatic specificity would have been the easy paper
   and the wrong one.
3. **Why tumour acidosis cannot be the mechanism here**, and why the obvious
   replacement is also wrong. Lysosomal sequestration predicts exactly the
   observed lineage pattern and fails its own direct test; reporting it on the
   strength of the pattern alone would have been the easy paper and the wrong
   one. The episode is worth stating explicitly, because a lineage-correlated
   gene set will almost always look supportive until culture format and the
   global expression axis are removed.
4. **What this implies for study design**: report the reliability ceiling;
   use scaffold splits; decompose the endpoint before modelling it; and state a
   directional hypothesis instead of screening hundreds of descriptors.
5. **Limitations** (see PROTOCOL.md §8): 376 compounds; pKa prediction bias;
   monolayer culture; GDSC censoring; and the mechanism behind the epithelial /
   haematological reversal remains unidentified. Efflux is the surviving
   candidate at ρ ≈ 0.10, which is suggestive rather than established.

## 5. Data and code availability

All data are public (GDSC 8.5, PubChem, ChEMBL 37). Code, seeds, protocol and
intermediate results in this repository.

---

## Candidate venues

| journal | fit |
|---|---|
| **Journal of Cheminformatics** | best fit — open data/code, welcomes rigorous benchmarks and negative results |
| **Digital Discovery** (RSC) | good fit for the methodological framing |
| **Journal of Chemical Information and Modeling** | possible if the benchmark section is expanded |
| **Molecular Informatics** | fallback |

Positioning: this is a *methodological correction plus a mechanistic finding*,
not a "we built a predictor" paper. The variance decomposition and the
reliability ceiling are the reusable contributions.
