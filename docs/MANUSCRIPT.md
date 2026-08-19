# General cytotoxicity, not quantum structure, dominates pancreatic cancer drug-sensitivity models

*Draft manuscript — sections marked `[BENCHMARK]` are filled from `results/s06_*.csv`.*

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
`[BENCHMARK]` `Figure 6`

### 3.6 A pre-specified ionisation effect is confirmed
`Figure 4`. H1 ρ = +0.146, one-sided p = 0.0023; tertile Cliff's δ = +0.21;
partial correlation given logP/MW/potency ρ = +0.174, p = 0.001.

### 3.7 The effect is epithelial, not pancreatic
`Figure 5`. Solid epithelial ρ = +0.058 vs haematological ρ = −0.080,
p = 6.0 × 10⁻⁵.

### 3.8 Semiempirical descriptors rank-order like DFT
`[BENCHMARK]` `Figure 7`

### 3.9 Single-conformer descriptors carry substantial noise
`Figure 8`. Median across-conformer SD of the dipole moment is ~1.4 D.

## 4. Discussion

1. **The negative result and why it is informative.** The claim under test is
   specific and testable, and it fails on a well-powered, correctly-specified
   endpoint. Reported successes in this area are consistent with endpoint
   confounding plus random splits.
2. **The positive result and its correct scope.** Ion trapping is real,
   directional, pre-specified, and independent of lipophilicity — but it is not
   pancreatic. Claiming pancreatic specificity would have been the easy paper
   and the wrong one.
3. **Why tumour acidosis cannot be the mechanism here**, and what can:
   lysosomal sequestration capacity differs sharply between adherent epithelial
   and suspension-grown haematological lines.
4. **What this implies for study design**: report the reliability ceiling;
   use scaffold splits; decompose the endpoint before modelling it; and state a
   directional hypothesis instead of screening hundreds of descriptors.
5. **Limitations** (see PROTOCOL.md §8): 376 compounds; pKa prediction bias;
   monolayer culture; GDSC censoring.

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
