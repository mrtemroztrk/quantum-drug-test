"""Three descriptor families, computed from SMILES.

FAMILY A - classical
    RDKit 2D constitutional / topological / physicochemical descriptors, plus
    an ECFP4 Morgan fingerprint.  This is the baseline any new descriptor set
    has to beat, and it is deliberately the strongest reasonable baseline
    rather than a straw man.

FAMILY B - quantum (frontier-orbital)
    GFN2-xTB over an RDKit conformer ensemble, Boltzmann-averaged at 298.15 K.
    Conformer averaging matters: the dipole moment of a flexible drug-like
    molecule can vary by several Debye between conformers, so a single
    gas-phase conformer - which is what most published QSAR studies use - is
    close to meaningless.  We therefore also record the spread across the
    ensemble, which lets us report how conformer-dependent each descriptor is.

FAMILY C - ionization (pH-dependent)
    The mechanistically correct way to encode the acidic PDAC microenvironment.
    Protonation state is governed by pKa, not by dipole moment.  We titrate
    each molecule with Dimorphite-DL, extract effective pKa values, and derive
    the charge and logD difference between tumour pH (6.5) and normal pH (7.4)
    - the ion-trapping gradient.
"""
from __future__ import annotations

import warnings
import numpy as np

warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Crippen, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

from config import HARTREE_TO_EV, PH_TUMOUR, PH_NORMAL, XTB_METHOD

BOHR_PER_ANGSTROM = 1.8897261254535
KT_298 = 0.001593601                       # Hartree at 298.15 K
DEBYE_PER_AU = 2.541746473

_UNCHARGER = rdMolStandardize.Uncharger()
_LFC = rdMolStandardize.LargestFragmentChooser()


# ============================================================ standardisation
def standardize(smiles: str):
    """Desalt, keep the largest fragment, neutralise, canonicalise."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _LFC.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        Chem.SanitizeMol(mol)
    except Exception:                                        # noqa: BLE001
        return None
    if mol.GetNumHeavyAtoms() < 4:
        return None
    return mol


# ================================================== FAMILY A - classical 2D
_RDKIT_DESC = [d for d in Descriptors._descList
               if not d[0].startswith("fr_")]          # drop 85 sparse fragment counts


def classical_descriptors(mol) -> dict:
    out = {}
    for name, fn in _RDKIT_DESC:
        try:
            v = fn(mol)
        except Exception:                                    # noqa: BLE001
            v = np.nan
        out[f"cls_{name}"] = float(v) if v is not None else np.nan
    return out


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def ecfp4(mol) -> np.ndarray:
    return np.asarray(_MORGAN.GetFingerprintAsNumPy(mol), dtype=np.uint8)


# ================================================== FAMILY B - quantum (xTB)
def embed_conformers(mol, max_confs: int = 10, seed: int = 0xF00D):
    """ETKDGv3 embedding + MMFF94 relaxation, pruned by RMSD."""
    molh = Chem.AddHs(mol)
    n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    n_conf = int(min(max_confs, max(3, 1 + 2 * n_rot)))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.5
    params.useSmallRingTorsions = True
    cids = AllChem.EmbedMultipleConfs(molh, numConfs=n_conf, params=params)
    if len(cids) == 0:
        params.useRandomCoords = True
        cids = AllChem.EmbedMultipleConfs(molh, numConfs=n_conf, params=params)
        if len(cids) == 0:
            return None, []
    try:
        AllChem.MMFFOptimizeMoleculeConfs(molh, maxIters=500)
    except Exception:                                        # noqa: BLE001
        pass
    return molh, list(cids)


def _xtb_singlepoint(numbers: np.ndarray, coords_ang: np.ndarray, charge: int = 0):
    """One GFN2-xTB single point; returns raw property dict or None."""
    from tblite.interface import Calculator
    calc = Calculator(XTB_METHOD, numbers, coords_ang * BOHR_PER_ANGSTROM,
                      charge=float(charge))
    calc.set("verbosity", 0)
    res = calc.singlepoint()
    eps = np.asarray(res.get("orbital-energies"), float)     # Hartree
    occ = np.asarray(res.get("orbital-occupations"), float)
    occupied = occ > 1e-6
    if not occupied.any() or occupied.all():
        return None
    e_homo = eps[occupied].max()
    e_lumo = eps[~occupied].min()
    order = np.argsort(eps)
    i_homo = int(np.where(order == np.argmax(np.where(occupied, eps, -np.inf)))[0][0])
    e_homo1 = eps[order][i_homo - 1] if i_homo >= 1 else np.nan
    e_lumo1 = eps[order][i_homo + 2] if i_homo + 2 < len(order) else np.nan
    dip = np.asarray(res.get("dipole"), float)
    q = np.asarray(res.get("charges"), float)
    return dict(energy=float(res.get("energy")),
                e_homo=e_homo, e_lumo=e_lumo, e_homo1=float(e_homo1),
                e_lumo1=float(e_lumo1),
                dipole=float(np.linalg.norm(dip)) * DEBYE_PER_AU,
                q_max=float(q.max()), q_min=float(q.min()),
                q_absmean=float(np.abs(q).mean()), q_var=float(q.var()))


def _conceptual_dft(ip_ev: float, ea_ev: float) -> dict:
    """Conceptual-DFT reactivity indices from *vertical* IP and EA (eV).

    These are deliberately NOT taken from Koopmans' theorem.  GFN2-xTB
    eigenvalues sit on a shifted, contracted scale, so -e_HOMO is not an
    ionisation potential and plugging it into omega = mu^2/(2*eta) produces
    electrophilicities around 30 eV instead of the 1-3 eV range real organic
    molecules occupy.  We therefore compute IP and EA by Delta-SCF - the
    energy difference to the cation and the anion at frozen geometry - which
    is well defined at this level of theory and costs two extra single points.
    """
    if not (np.isfinite(ip_ev) and np.isfinite(ea_ev)):
        return dict(qm_ip=np.nan, qm_ea=np.nan, qm_chem_potential=np.nan,
                    qm_hardness=np.nan, qm_softness=np.nan,
                    qm_electrophilicity=np.nan, qm_electrodonating=np.nan)
    mu = -(ip_ev + ea_ev) / 2.0
    eta = ip_ev - ea_ev                       # Parr-Pearson hardness (IP - EA)
    eta_safe = eta if abs(eta) > 1e-3 else np.nan
    return dict(
        qm_ip=ip_ev,
        qm_ea=ea_ev,
        qm_chem_potential=mu,
        qm_hardness=eta,
        qm_softness=1.0 / eta_safe if eta_safe == eta_safe else np.nan,
        qm_electrophilicity=mu ** 2 / (2 * eta_safe) if eta_safe == eta_safe else np.nan,
        # Gazquez electrodonating power: propensity to donate electron density
        qm_electrodonating=(3 * ip_ev + ea_ev) ** 2 / (16 * eta_safe)
        if eta_safe == eta_safe else np.nan,
    )


def quantum_descriptors(mol, max_confs: int = 10) -> dict | None:
    """Boltzmann-averaged GFN2-xTB descriptors over a conformer ensemble."""
    molh, cids = embed_conformers(mol, max_confs=max_confs)
    if molh is None:
        return None
    numbers = np.array([a.GetAtomicNum() for a in molh.GetAtoms()])
    charge = Chem.GetFormalCharge(molh)

    per_conf = []
    for cid in cids:
        xyz = molh.GetConformer(cid).GetPositions()
        try:
            r = _xtb_singlepoint(numbers, xyz, charge)
        except Exception:                                    # noqa: BLE001
            r = None
        if r is not None:
            per_conf.append(r)
    if not per_conf:
        return None

    energies = np.array([c["energy"] for c in per_conf])
    rel = energies - energies.min()
    w = np.exp(-rel / KT_298)
    w = w / w.sum()

    keys = ["e_homo", "e_lumo", "e_homo1", "e_lumo1",
            "dipole", "q_max", "q_min", "q_absmean", "q_var"]
    avg = {k: float(np.nansum(w * np.array([c[k] for c in per_conf]))) for k in keys}
    spread = {k: float(np.nanstd([c[k] for c in per_conf])) for k in keys}

    ev = {k: avg[k] * HARTREE_TO_EV for k in ("e_homo", "e_lumo", "e_homo1", "e_lumo1")}
    out = {
        "qm_e_homo": ev["e_homo"],
        "qm_e_lumo": ev["e_lumo"],
        "qm_gap": ev["e_lumo"] - ev["e_homo"],
        "qm_e_homo1": ev["e_homo1"],
        "qm_e_lumo1": ev["e_lumo1"],
        "qm_dipole": avg["dipole"],
        "qm_q_max": avg["q_max"],
        "qm_q_min": avg["q_min"],
        "qm_q_absmean": avg["q_absmean"],
        "qm_q_var": avg["q_var"],
        "qm_n_conformers": len(per_conf),
        "qm_conf_energy_range_kcal": float(rel.max() * 627.509),
        # conformer sensitivity - reported, not just averaged away
        "qmsd_gap": (spread["e_lumo"] + spread["e_homo"]) * HARTREE_TO_EV,
        "qmsd_dipole": spread["dipole"],
        "qmsd_e_homo": spread["e_homo"] * HARTREE_TO_EV,
    }
    # Delta-SCF vertical IP / EA on the lowest-energy conformer
    best = int(np.argmin(energies))
    xyz_best = molh.GetConformer(cids[best]).GetPositions()
    e_neutral = energies[best]
    ip = ea = np.nan
    try:
        cat = _xtb_singlepoint(numbers, xyz_best, charge + 1)
        if cat:
            ip = (cat["energy"] - e_neutral) * HARTREE_TO_EV
    except Exception:                                        # noqa: BLE001
        pass
    try:
        ani = _xtb_singlepoint(numbers, xyz_best, charge - 1)
        if ani:
            ea = (e_neutral - ani["energy"]) * HARTREE_TO_EV
    except Exception:                                        # noqa: BLE001
        pass
    out.update(_conceptual_dft(ip, ea))
    return out


# ============================================= FAMILY C - ionization (pH)
_BASIC_SMARTS = [Chem.MolFromSmarts(s) for s in (
    "[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N=*);!$(N#*);!$([N+]);!$(Nc)]",  # aliphatic amine
    "[nX2r5,nX2r6;!$(n[#6]=O)]",                                          # basic ring N
    "[NX3][CX3](=[NX2])[NX3]",                                            # guanidine
    "[NX2]=[CX3]([NX3])[NX3]",                                            # amidine
)]
_ACIDIC_SMARTS = [Chem.MolFromSmarts(s) for s in (
    "[CX3](=O)[OX2H1]",        # carboxylic acid
    "[SX4](=O)(=O)[OX2H1]",    # sulfonic acid
    "[PX4](=O)[OX2H1]",        # phosphonic acid
    "c1nnn[nH]1",              # tetrazole
    "[SX2H1]",                 # thiol
    "[OX2H1][c]",              # phenol
)]


def _dominant_charge(smiles: str, ph: float) -> float:
    """Net formal charge of the dominant microspecies at a given pH."""
    from dimorphite_dl import protonate_smiles
    try:
        states = protonate_smiles(smiles, ph_min=ph, ph_max=ph, precision=0.0,
                                  max_variants=8, validate_output=True)
    except Exception:                                        # noqa: BLE001
        return np.nan
    charges = []
    for s in states:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            charges.append(Chem.GetFormalCharge(m))
    return float(np.mean(charges)) if charges else np.nan


def _titrate(smiles: str, lo: float = 1.0, hi: float = 13.0, step: float = 0.25):
    """Charge-versus-pH curve; effective pKa values are the transition points."""
    phs = np.arange(lo, hi + 1e-9, step)
    q = np.array([_dominant_charge(smiles, float(p)) for p in phs])
    return phs, q


def _transitions(phs: np.ndarray, q: np.ndarray, pka_lo: float = 2.0,
                 pka_hi: float = 12.0):
    """Extract effective pKa values from a dominant-species charge/pH curve.

    Two details that a naive step-detector gets wrong:

    * A single observed step can span more than one charge unit when two
      centres titrate within the same pH bin.  Doxorubicin goes straight from
      +1 to -1 between pH 7.0 and 7.4 - its daunosamine amine and a phenol.
      Treating that as one event and classifying it by the final charge loses
      the basic centre entirely, which is the pharmacologically important one.
      We therefore decompose every step into unit deprotonations and classify
      each by the charge level it starts from: leaving a positive level is a
      basic centre, leaving a neutral or negative level is an acidic one.

    * Transitions outside [pka_lo, pka_hi] are discarded.  They are
      amide/alcohol pseudo-ionisations reported at the edge of Dimorphite's
      range that carry no charge at physiological pH but wreck logD.
    """
    ok = np.isfinite(q)
    if ok.sum() < 3:
        return [], []
    p, c = phs[ok], q[ok]
    basic, acidic = [], []
    for i in range(len(p) - 1):
        drop = c[i] - c[i + 1]
        if drop < 0.4:
            continue
        mid = float((p[i] + p[i + 1]) / 2.0)
        if not (pka_lo <= mid <= pka_hi):
            continue
        for k in range(max(1, int(round(drop)))):
            level_from = c[i] - k
            (basic if level_from >= 0.5 else acidic).append(mid)
    return basic, acidic


def ionization_descriptors(mol) -> dict:
    """pH-dependent ionisation descriptors, evaluated at tumour vs normal pH."""
    smi = Chem.MolToSmiles(mol)
    n_basic = sum(len(mol.GetSubstructMatches(p)) for p in _BASIC_SMARTS if p)
    n_acidic = sum(len(mol.GetSubstructMatches(p)) for p in _ACIDIC_SMARTS if p)

    phs, curve = _titrate(smi)
    pka_b, pka_a = _transitions(phs, curve)

    def net_charge(ph: float) -> float:
        """Fractional net charge via Henderson-Hasselbalch.

        Continuous, unlike the dominant-microspecies charge, which is a step
        function and is therefore zero for almost every drug at both pH values.
        """
        pos = sum(1.0 / (1.0 + 10 ** (ph - k)) for k in pka_b)
        neg = sum(1.0 / (1.0 + 10 ** (k - ph)) for k in pka_a)
        return pos - neg

    def logd(ph: float, logp: float) -> float:
        pen = sum(np.log10(1 + 10 ** (k - ph)) for k in pka_b)
        pen += sum(np.log10(1 + 10 ** (ph - k)) for k in pka_a)
        return logp - pen

    logp = float(Crippen.MolLogP(mol))
    q_t, q_n = net_charge(PH_TUMOUR), net_charge(PH_NORMAL)
    ld_t, ld_n = logd(PH_TUMOUR, logp), logd(PH_NORMAL, logp)
    most_basic = max(pka_b) if pka_b else np.nan
    most_acidic = min(pka_a) if pka_a else np.nan

    return {
        "ion_n_basic": float(n_basic),
        "ion_n_acidic": float(n_acidic),
        "ion_n_pka_basic": float(len(pka_b)),
        "ion_n_pka_acidic": float(len(pka_a)),
        "ion_pka_basic": float(most_basic),
        "ion_pka_acidic": float(most_acidic),
        "ion_charge_pH65": float(q_t),
        "ion_charge_pH74": float(q_n),
        # ION-TRAPPING GRADIENT: extra cationic character acquired on moving
        # from normal tissue (7.4) into the acidic PDAC microenvironment (6.5).
        # A weak base with pKa near 7 gains charge here and stops crossing the
        # membrane; this is the mechanism the classical descriptors cannot see.
        "ion_delta_charge": float(q_t - q_n),
        "ion_logP": logp,
        "ion_logD_pH65": float(ld_t),
        "ion_logD_pH74": float(ld_n),
        "ion_delta_logD": float(ld_n - ld_t),
        "ion_frac_cationic_pH65": float(max(q_t, 0.0)),
        "ion_frac_anionic_pH65": float(max(-q_t, 0.0)),
        "ion_is_weak_base": float(any(5.0 <= k <= 9.0 for k in pka_b)),
        "ion_is_weak_acid": float(any(4.0 <= k <= 8.0 for k in pka_a)),
    }
