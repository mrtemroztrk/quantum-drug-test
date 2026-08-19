#!/usr/bin/env bash
# Reproduce the whole study from a clean checkout.
#
# Wall-clock on 4 cores: roughly 4 hours, dominated by s05 (DFT) and
# s12 (quantum descriptors for 6,280 ChEMBL compounds). Everything is
# cached, so re-running skips completed stages.
set -euo pipefail
cd "$(dirname "$0")/src"

run () { echo; echo "=== $* ==="; python3 "$@"; }

run s00_download.py            # GDSC 8.5, ~50 MB
run s01_build_endpoint.py      # median polish + permutation inference
run s02_fetch_structures.py    # PubChem, rate-limited, ~20 min
run s03_signal_test.py         # gate tests T1-T5; stops the study if they fail
run s04_compute_descriptors.py # three descriptor families, ~8 min on 4 cores
run s06_benchmark.py           # scaffold-split benchmark
run s07_mechanism.py           # confirmatory hypotheses H1-H4
run s10_naive_design.py        # what the standard design would report
run s11_endpoint_robustness.py # five endpoint definitions
run s09_chembl_replication.py  # ChEMBL tier-2 dataset
run s05_dft_validation.py 64   # B3LYP/6-31G*, slow, time-budgeted
run s12_chembl_analysis.py     # tier-2 benchmark
run s08_figures.py             # all figures last, so they pick up every result

echo
echo "done. results/ holds every table, figures/ holds fig1-fig10."
