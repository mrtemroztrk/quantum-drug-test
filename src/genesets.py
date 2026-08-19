"""Gene sets for the mechanism test.

LYSOSOME is the hypothesis set. It is split into two blocks because they make
different predictions: V_ATPASE drives the pH gradient that actually traps a
protonated weak base, while HYDROLASE and MEMBRANE report lysosomal mass. If
the effect is really ion trapping, the acidification block should carry it.

The control sets are chosen to be equally large, equally well expressed and
equally housekeeping-like, so that a positive result cannot be explained by
"any big gene set correlates with anything".

ABC_EFFLUX is not a control - it is the main competing explanation. Many weak
bases are P-glycoprotein substrates, so efflux capacity could produce the same
association without any lysosome being involved.
"""

V_ATPASE = [
    "ATP6V0A1", "ATP6V0A2", "ATP6V0A4", "ATP6V0B", "ATP6V0C", "ATP6V0D1",
    "ATP6V0E1", "ATP6V0E2", "ATP6V1A", "ATP6V1B2", "ATP6V1C1", "ATP6V1D",
    "ATP6V1E1", "ATP6V1F", "ATP6V1G1", "ATP6V1H", "ATP6AP1", "ATP6AP2",
]
LYSO_MEMBRANE = [
    "LAMP1", "LAMP2", "LAMP3", "LAMP5", "SCARB2", "CD63", "CD68", "MCOLN1",
    "NPC1", "NPC2", "SLC38A9", "M6PR", "IGF2R", "SORT1", "LAPTM4A", "LAPTM4B",
    "TMEM55B", "SLC15A4",
]
LYSO_HYDROLASE = [
    "CTSA", "CTSB", "CTSD", "CTSF", "CTSL", "CTSS", "CTSZ", "GBA", "GLA",
    "GUSB", "HEXA", "HEXB", "NEU1", "PSAP", "TPP1", "GAA", "ASAH1", "GALC",
    "SMPD1", "MAN2B1", "FUCA1", "AGA", "IDUA", "NAGLU", "ARSA", "ARSB",
    "DNASE2", "PLD3", "GRN",
]
LYSO_BIOGENESIS = [
    "TFEB", "TFE3", "MITF", "RRAGA", "RRAGC", "RRAGD", "LAMTOR1", "LAMTOR2",
    "LAMTOR4", "FLCN", "GNPTAB", "GNPTG", "NAGPA", "VPS33A", "VPS16", "VPS18",
    "HGS", "RAB7A",
]
LYSOSOME = sorted(set(V_ATPASE + LYSO_MEMBRANE + LYSO_HYDROLASE + LYSO_BIOGENESIS))

# ------------------------------------------------------- competing hypothesis
ABC_EFFLUX = [
    "ABCB1", "ABCG2", "ABCC1", "ABCC2", "ABCC3", "ABCC4", "ABCC5", "ABCB11",
]

# ------------------------------------------------------------ negative controls
PROTEASOME = [
    "PSMA1", "PSMA2", "PSMA3", "PSMA4", "PSMA5", "PSMA6", "PSMA7",
    "PSMB1", "PSMB2", "PSMB3", "PSMB4", "PSMB5", "PSMB6", "PSMB7",
    "PSMC1", "PSMC2", "PSMC3", "PSMC4", "PSMC5", "PSMC6",
    "PSMD1", "PSMD2", "PSMD3", "PSMD4", "PSMD6", "PSMD7", "PSMD8",
]
RIBOSOME = [
    "RPL3", "RPL4", "RPL5", "RPL6", "RPL7", "RPL8", "RPL9", "RPL10", "RPL11",
    "RPL13", "RPL15", "RPL18", "RPL23", "RPL26", "RPL30", "RPS2", "RPS3",
    "RPS4X", "RPS5", "RPS6", "RPS8", "RPS9", "RPS11", "RPS13", "RPS15",
    "RPS18", "RPS19", "RPS23", "RPS24", "RPS27",
]
OXPHOS = [
    "NDUFA1", "NDUFA2", "NDUFA4", "NDUFB1", "NDUFB4", "NDUFS1", "NDUFS3",
    "SDHA", "SDHB", "UQCRC1", "UQCRC2", "COX4I1", "COX5A", "COX6B1", "COX7C",
    "ATP5F1A", "ATP5F1B", "ATP5MC1", "ATP5PB", "CYC1", "CYCS",
]
GOLGI = [
    "GOLGA2", "GOLGB1", "GOLPH3", "GOSR1", "GOSR2", "STX5", "COPA", "COPB1",
    "COPB2", "ARF1", "ARFGEF1", "TMED2", "TMED9", "B4GALT1", "MAN1A1",
]

SETS = {
    "LYSOSOME": LYSOSOME,
    "V_ATPASE": V_ATPASE,
    "LYSO_MEMBRANE": LYSO_MEMBRANE,
    "LYSO_HYDROLASE": LYSO_HYDROLASE,
    "LYSO_BIOGENESIS": LYSO_BIOGENESIS,
    "ABC_EFFLUX": ABC_EFFLUX,
    "PROTEASOME": PROTEASOME,
    "RIBOSOME": RIBOSOME,
    "OXPHOS": OXPHOS,
    "GOLGI": GOLGI,
}
CONTROL_SETS = ["PROTEASOME", "RIBOSOME", "OXPHOS", "GOLGI"]
ALL_GENES = sorted({g for v in SETS.values() for g in v})
