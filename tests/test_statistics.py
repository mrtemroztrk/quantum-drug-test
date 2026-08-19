"""Ground-truth checks for the statistical machinery the conclusions rest on.

Every claim in this study passes through one of three helpers, so each is
checked against data whose answer is known in advance rather than against
itself. Run with `python3 tests/test_statistics.py` or `pytest tests/`.
"""
from __future__ import annotations

import sys, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import stats

from s01_build_endpoint import median_polish, bh_fdr
from s06_benchmark import nadeau_bengio, scaffold_groups, RobustPrep
from descriptors import standardize, ionization_descriptors, quantum_descriptors


def test_median_polish_recovers_known_effects():
    """With 40% missingness - the real matrix density - effects must come back."""
    rng = np.random.default_rng(0)
    row, col = rng.normal(0, 2, 40), rng.normal(0, 1, 60)
    M = 5.0 + row[:, None] + col[None, :] + rng.normal(0, 0.1, (40, 60))
    M[rng.random(M.shape) < 0.4] = np.nan
    resid, r_eff, c_eff, _ = median_polish(M)
    assert np.corrcoef(r_eff, row)[0, 1] > 0.99
    assert np.corrcoef(c_eff, col)[0, 1] > 0.99
    assert np.nanstd(resid) < 0.15          # true noise sd is 0.10


def test_median_polish_is_robust_to_outliers():
    """A handful of hypersensitive lines must not drag the fit around."""
    rng = np.random.default_rng(1)
    row, col = rng.normal(0, 2, 30), rng.normal(0, 1, 40)
    M = row[:, None] + col[None, :] + rng.normal(0, 0.1, (30, 40))
    M_out = M.copy()
    M_out[:, :2] += 50.0                    # two wildly aberrant cell lines
    _, r_clean, _, _ = median_polish(M)
    _, r_dirty, _, _ = median_polish(M_out)
    assert np.abs(r_clean - r_dirty).max() < 1.0


def test_bh_fdr_controls_error_and_is_monotone():
    rng = np.random.default_rng(2)
    assert (bh_fdr(rng.random(1000)) < 0.05).sum() <= 5
    p = np.concatenate([rng.random(900), rng.random(100) * 1e-6])
    q = bh_fdr(p)
    assert 80 <= (q < 0.05).sum() <= 120
    assert np.all(np.diff(q[np.argsort(p)]) >= -1e-12)


def test_nadeau_bengio_is_more_conservative_than_paired_t():
    """The whole point of the correction is that overlapping folds are not
    independent; if it is not markedly more conservative it is not applied.

    The difference vector is standardised to an exact mean and sd rather than
    drawn randomly, so the comparison does not depend on a seed - and so that
    the naive p-value is small enough for a ratio to be meaningful at all
    (p is capped at 1, so a large naive p cannot be exceeded five-fold).
    """
    rng = np.random.default_rng(3)
    z = rng.normal(size=50)
    z = (z - z.mean()) / z.std(ddof=1)
    d = 0.03 + 0.06 * z                       # mean 0.03, sd 0.06 exactly
    n_train, n_test = 338, 38

    _, p_corrected = nadeau_bengio(d, np.zeros(50), n_train, n_test)
    _, p_naive = stats.ttest_rel(d, np.zeros(50))
    assert p_naive < 0.01, "test setup: naive p must be small to compare ratios"
    assert p_corrected > 5 * p_naive

    # and the inflation factor is the published one: sqrt(1/n + n_test/n_train)
    # relative to the ordinary standard error sqrt(1/n)
    expected = np.sqrt((1 / 50 + n_test / n_train) / (1 / 50))
    t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(50))
    t_corrected, _ = nadeau_bengio(d, np.zeros(50), n_train, n_test)
    assert np.isclose(t_naive / t_corrected, expected, rtol=1e-6)


def test_scaffold_groups_separate_distinct_cores_and_join_analogues():
    smis = ["c1ccccc1CCN", "c1ccccc1CCCN", "c1ccccc1CCCCN",     # one benzene core
            "c1ccc2ccccc2c1CN", "c1ccc2ccccc2c1CCN"]            # one naphthalene core
    g = scaffold_groups(smis)
    assert len(set(g[:3])) == 1
    assert len(set(g[3:])) == 1
    assert g[0] != g[3]


def test_robustprep_tames_ipc_but_leaves_fingerprint_bits_alone():
    """RDKit's Ipc reaches 4.6e23 in this dataset and breaks the ridge baseline;
    percentile clipping must fix that without zeroing sparse binary columns."""
    rng = np.random.default_rng(4)
    cont = rng.normal(0, 1, (200, 1))
    cont[0, 0] = 4.6e23                                  # the Ipc pathology
    binary = (rng.random((200, 1)) < 0.05).astype(float)  # a sparse ECFP bit
    X = np.hstack([cont, binary])
    out = RobustPrep().fit_transform(X)
    assert np.abs(out[:, 0]).max() < 1e3
    assert out[:, 1].sum() == binary.sum()               # bits survive untouched


def test_ionization_matches_literature_classes():
    """Absolute pKa is approximate; the class assignment must still be right."""
    aspirin = ionization_descriptors(standardize("CC(=O)Oc1ccccc1C(=O)O"))
    assert 2.5 < aspirin["ion_pka_acidic"] < 4.5         # literature 3.5
    assert aspirin["ion_charge_pH65"] < -0.9             # anionic at both pH

    verapamil = ionization_descriptors(standardize(
        "COc1ccc(CCN(C)CCCC(C#N)(C(C)C)c2ccc(OC)c(OC)c2)cc1OC"))
    assert verapamil["ion_charge_pH65"] > 0.9            # cationic, literature pKa 8.9
    assert verapamil["ion_delta_charge"] > 0             # gains charge as pH falls

    benzene = ionization_descriptors(standardize("c1ccccc1"))
    assert abs(benzene["ion_charge_pH65"]) < 1e-6
    assert abs(benzene["ion_delta_charge"]) < 1e-6


def test_quantum_descriptors_order_molecules_chemically():
    """Not a numerical check - a chemistry check. If these orderings break,
    the descriptors are wrong however clean the code looks."""
    benzene = quantum_descriptors(standardize("c1ccccc1"))
    doxorubicin = quantum_descriptors(standardize(
        "COc1cccc2c1C(=O)c1c(O)c3c(c(O)c1C2=O)CC(O)(C(=O)CO)CC3OC1CC(N)C(O)C(C)O1"))
    # extended conjugation narrows the gap
    assert doxorubicin["qm_gap"] < benzene["qm_gap"]
    # benzene is symmetric, so its dipole must vanish
    assert benzene["qm_dipole"] < 0.05
    assert doxorubicin["qm_dipole"] > 3.0
    # the anthracycline quinone is the softer, more electrophilic species
    assert doxorubicin["qm_hardness"] < benzene["qm_hardness"]
    assert doxorubicin["qm_electrophilicity"] > benzene["qm_electrophilicity"]
    # Delta-SCF must land in the physical range, unlike Koopmans on xTB
    # eigenvalues which gives ~30 eV electrophilicities
    assert 1.0 < benzene["qm_electrophilicity"] < 15.0


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc}")
        except Exception as exc:                             # noqa: BLE001
            failed += 1
            print(f"  ERROR {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
