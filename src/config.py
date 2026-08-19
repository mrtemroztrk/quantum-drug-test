"""Central configuration and paths for the PDAC quantum-descriptor study."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
for _p in (RAW, INTERIM, PROCESSED, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20260819

# ---------------------------------------------------------------- data sources
GDSC_BASE = "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5"
GDSC_FILES = {
    "GDSC1_fitted_dose_response_27Oct23.xlsx": f"{GDSC_BASE}/GDSC1_fitted_dose_response_27Oct23.xlsx",
    "GDSC2_fitted_dose_response_27Oct23.xlsx": f"{GDSC_BASE}/GDSC2_fitted_dose_response_27Oct23.xlsx",
    "screened_compounds_rel_8.5.csv": f"{GDSC_BASE}/screened_compounds_rel_8.5.csv",
    "Cell_Lines_Details.xlsx": f"{GDSC_BASE}/Cell_Lines_Details.xlsx",
}
PUBCHEM_REST = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
CHEMBL_REST = "https://www.ebi.ac.uk/chembl/api/data"

# ------------------------------------------------------------------- endpoints
# TCGA_DESC code used by GDSC for pancreatic ductal adenocarcinoma.
PDAC_CODE = "PAAD"
# Lineages with too few lines give unstable contrasts; used for the
# "is pancreas special?" lineage comparison in s03.
MIN_LINES_PER_LINEAGE = 10
# A drug must be screened on at least this many PDAC lines and this many
# non-PDAC lines for its selectivity contrast to be estimable.
MIN_PDAC_LINES = 15
MIN_OTHER_LINES = 100

# --------------------------------------------------------------- physiological
# Extracellular pH of the PDAC tumour microenvironment vs normal tissue.
# Ion-trapping descriptors are evaluated as the difference between these.
PH_TUMOUR = 6.5
PH_NORMAL = 7.4

# -------------------------------------------------------------------- quantum
# Semiempirical level applied to every molecule.
XTB_METHOD = "GFN2-xTB"
# DFT level applied to the validation subset (reviewer-proof level of theory).
DFT_FUNCTIONAL = "b3lyp"
DFT_BASIS = "6-31g*"
DFT_SUBSET_N = 120          # molecules re-computed at DFT level
HARTREE_TO_EV = 27.211386245988

# ------------------------------------------------------------------ modelling
N_OUTER_FOLDS = 10          # repeated scaffold-stratified CV
N_REPEATS = 5
N_INNER_FOLDS = 4
