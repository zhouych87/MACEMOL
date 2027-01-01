"""OPT3D (opt3DM) descriptors for logP modelling.

For every atom weighting w and scattering parameter s, the descriptor is

    I_w(s) = sum_{i<j} a_i(w) a_j(w) sin(sL*s*r_ij) / (sL*s*r_ij),

with s = 0, ..., Ns-1. The default sL=0.5 and Ns=500 follow Zeng et al.,
J. Mater. Inf. 2025, 5, 4 (DOI: 10.20517/jmi.2024.61). Nine weightings
(U/M/V/P/E/C/IP/IS/RC) give 9*Ns features. Explicit hydrogens are used.

Atomic weight tables are taken verbatim from the authors' libset.py:
carbon-normalized 110-element tables (mw/vdW/neg/pol/ionpol/rcov), Gasteiger
charges divided by 0.05348207, and the libset intrinsic-state definition
(H and d<=0 atoms set to 1.0). RDKit's Gasteiger scheme has no Se
parameters (NaN); those atoms use the fixed S-analog charge -0.1689
(Gasteiger charge of S in dimethyl sulfide, Chem. Rev. Lett. 2025
substitution practice) instead of a per-molecule PySCF calculation.
"""

from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom, rdPartialCharges

RDLogger.DisableLog("rdApp.*")

WEIGHT_NAMES = ("U", "M", "V", "P", "E", "C", "IP", "IS", "RC")
DEFAULT_SL = 0.5
DEFAULT_NS = 500
# Bump when the weight tables/definitions change; keeps descriptor caches apart.
DESC_VERSION = "libset_v3"
_C_CHARGE_SCALE = 0.05348207  # libset.py charge normalization constant
# Fixed fallback for atoms whose Gasteiger charge is NaN (Se in RDKit).
# Value = Gasteiger charge of S in dimethyl sulfide (CSC, -0.1689), the
# same-group sulfur analog of the dominant R-Se-R selenide environment in
# OPERA, following the published S-analog substitution practice for
# organoselenium (Thjeel et al., Chem. Rev. Lett. 2025, DOI
# 10.48309/chemrevlett.2025.243900). Applied once here; no per-molecule
# quantum-chemistry recalculation.
_SE_CHARGE_FALLBACK = -0.1689

# ---------------------------------------------------------------------
# Atomic weight tables extracted verbatim from libset.py: carbon-
# normalized values for Z = 1..110 (index = Z-1).
# ---------------------------------------------------------------------
mw = [
    0.0841, 0.3333, 0.5779, 0.7504, 0.9001, 1.0,
    1.1665, 1.3322, 1.582, 1.6803, 1.9143, 2.0237,
    2.2465, 2.3389, 2.5787, 2.6703, 2.9517, 3.3262,
    3.2555, 3.3371, 3.7432, 3.9856, 4.2416, 4.3297,
    4.5745, 4.6503, 4.9067, 4.8868, 5.2914, 5.4446,
    5.8052, 6.0458, 6.2381, 6.5745, 6.6528, 6.9775,
    7.1164, 7.2956, 7.4027, 7.5957, 7.7357, 7.9883,
    8.1599, 8.4155, 8.5684, 8.8609, 8.9817, 9.3597,
    9.5604, 9.8843, 10.1382, 10.6245, 10.5662, 10.9317,
    11.0662, 11.4344, 11.5659, 11.6666, 11.7326, 12.01,
    12.0733, 12.5196, 12.6531, 13.0933, 13.2327, 13.5304,
    13.7327, 13.9267, 14.0661, 14.408, 14.5684, 14.8618,
    15.0664, 15.3072, 15.5043, 15.8393, 16.0047, 16.2431,
    16.4005, 16.7019, 17.0175, 17.2523, 17.4005, 17.4854,
    17.4854, 18.4846, 18.5679, 18.8177, 18.9009, 19.3204,
    19.237, 19.8192, 19.7336, 20.3164, 20.2331, 20.5662,
    20.5662, 20.8993, 20.9825, 21.3988, 21.4821, 21.5654,
    21.8152, 21.7319, 21.8152, 22.1482, 21.9817, 22.398,
    22.3147, 22.5645,
]

vdW = [
    0.2634, 0.5583, 1.2269, 0.0, 0.0, 1.0,
    0.758, 0.7148, 0.6467, 0.7434, 2.381, 1.0539,
    0.0, 1.8848, 1.1871, 1.1871, 1.0909, 1.3523,
    4.2328, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.8814, 0.5583, 0.5466,
    1.3309, 0.0, 1.2886, 1.396, 1.2886, 1.6778,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.8814, 1.0355, 0.8027,
    1.4631, 2.0797, 0.0, 1.7794, 1.5802, 2.051,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 1.0355,
    0.931, 0.758, 1.5326, 1.6778, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.3095, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]

neg = [
    0.9418, 0.0, 0.3236, 0.6582, 0.8291, 1.0,
    1.16, 1.3273, 1.4545, 1.6364, 0.2036, 0.48,
    0.6218, 0.7782, 0.9164, 1.0764, 1.2655, 1.2036,
    0.1636, 0.3455, 0.3709, 0.3964, 0.5055, 0.6036,
    0.8, 0.8, 0.9309, 0.7055, 0.72, 0.8109,
    0.88, 0.9527, 1.0255, 1.0945, 1.1709, 1.0582,
    0.1127, 0.2618, 0.2364, 0.3273, 0.5164, 0.4182,
    0.0, 0.0, 0.0, 0.0, 0.6655, 0.72,
    0.7782, 0.8364, 0.8945, 0.9527, 1.0109, 0.8509,
    0.08, 0.2473, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.3564, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.8, 0.8182, 0.8327, 0.8509, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]

pol = [
    0.3807, 0.1136, 13.8068, 3.1818, 1.7216, 1.0,
    0.625, 0.4545, 0.3182, 0.2216, 13.4091, 6.0227,
    3.8636, 3.0568, 2.0625, 1.6477, 1.2386, 0.9318,
    24.6591, 12.9545, 10.1136, 8.2955, 7.0455, 6.5909,
    5.3409, 4.7727, 4.2614, 3.8636, 3.4659, 4.0341,
    4.6136, 3.4489, 2.4489, 2.142, 1.733, 1.4091,
    26.875, 15.6818, 12.8977, 10.1705, 8.9205, 7.2727,
    6.4773, 5.4545, 4.8864, 2.7273, 4.0909, 4.0909,
    5.7955, 4.375, 3.75, 3.125, 3.0398, 2.2955,
    33.8636, 22.5568, 17.6705, 16.8182, 16.0227, 17.8409,
    17.1023, 16.3636, 15.7386, 13.3523, 14.4886, 13.9205,
    13.4091, 12.8977, 12.3864, 11.9318, 12.4432, 9.2045,
    7.4432, 6.3068, 5.5114, 4.8295, 4.3182, 3.6932,
    3.2955, 3.2386, 4.3182, 3.8636, 4.2045, 3.8636,
    3.4091, 3.0114, 27.6705, 21.7614, 18.2386, 18.2386,
    14.4318, 15.5682, 14.0909, 13.9205, 13.2386, 13.0682,
    12.8977, 11.6477, 11.1932, 13.5227, 10.3409, 9.9432,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]

ionpol = [
    1.2076, 2.1835, 0.4788, 0.8279, 0.7369, 1.0,
    1.2907, 1.2094, 1.5473, 1.9151, 0.4564, 0.679,
    0.5316, 0.7239, 0.9313, 0.92, 1.1516, 1.3996,
    0.3855, 0.5429, 0.5827, 0.6064, 0.5991, 0.6009,
    0.6602, 0.7018, 0.6999, 0.6785, 0.6862, 0.8343,
    0.5328, 0.7016, 0.8717, 0.8661, 1.0492, 1.2433,
    0.371, 0.5058, 0.5521, 0.5891, 0.6002, 0.6299,
    0.6465, 0.6537, 0.6624, 0.7404, 0.6728, 0.7987,
    0.5139, 0.6522, 0.7645, 0.8001, 0.9282, 1.0772,
    0.3458, 0.4628, 0.4953, 0.4919, 0.486, 0.4907,
    0.4929, 0.5012, 0.5036, 0.5461, 0.5208, 0.5274,
    0.5348, 0.5424, 0.5492, 0.5554, 0.4819, 0.6061,
    0.6705, 0.6984, 0.6957, 0.7494, 0.7963, 0.7956,
    0.8193, 0.9269, 0.5425, 0.6587, 0.647, 0.7472,
    0.0, 0.9545, 0.3617, 0.4688, 0.4591, 0.5601,
    0.5231, 0.5501, 0.5564, 0.5352, 0.5305, 0.5321,
    0.5504, 0.5579, 0.5701, 0.5772, 0.5844, 0.5906,
    0.4352, 0.5328, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]

rcov = [
    0.4079, 0.3684, 1.6842, 1.2632, 1.1053, 1.0,
    0.9342, 0.8684, 0.75, 0.7632, 2.1842, 1.8553,
    1.5921, 1.4605, 1.4079, 1.3816, 1.3421, 1.3947,
    2.6711, 2.3158, 2.2368, 2.1053, 2.0132, 1.8289,
    1.8289, 1.7368, 1.6579, 1.6316, 1.7368, 1.6053,
    1.6053, 1.5789, 1.5658, 1.5789, 1.5789, 1.5263,
    2.8947, 2.5658, 2.5, 2.3026, 2.1579, 2.0263,
    1.9342, 1.9211, 1.8684, 1.8289, 1.9079, 1.8947,
    1.8684, 1.8289, 1.8289, 1.8158, 1.8289, 1.8421,
    3.2105, 2.8289, 2.7237, 2.6842, 2.6711, 2.6447,
    2.6184, 2.6053, 2.6053, 2.5789, 2.5526, 2.5263,
    2.5263, 2.4868, 2.5, 2.4605, 2.4605, 2.3026,
    2.2368, 2.1316, 1.9868, 1.8947, 1.8553, 1.7895,
    1.7895, 1.7368, 1.9079, 1.9211, 1.9474, 1.8421,
    1.9737, 1.9737, 3.4211, 2.9079, 2.8289, 2.7105,
    2.6316, 2.5789, 2.5, 2.4605, 2.3684, 2.2237,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
]



def _table_value(table, atomic_num, name):
    if 1 <= atomic_num <= len(table):
        return table[atomic_num - 1]
    raise ValueError(f"no {name} weight for atomic number {atomic_num}")


def _principal_quantum_number(atomic_num):
    """Principal quantum number (libset.py, from RDKit EState.py)."""
    if atomic_num <= 2:
        return 1
    if atomic_num <= 10:
        return 2
    if atomic_num <= 18:
        return 3
    if atomic_num <= 36:
        return 4
    if atomic_num <= 54:
        return 5
    if atomic_num <= 86:
        return 6
    return 7


def _libset_istate(mol):
    """Intrinsic-state weights exactly as in libset.prepareWeight.

    All atoms start at 1.0; only heavy atoms (Z>1) with more heavy
    neighbours than bonded hydrogens (d>0) receive the EState value.
    """
    periodic = Chem.GetPeriodicTable()
    istate = np.ones(mol.GetNumAtoms(), dtype=np.float64)
    for j in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(j)
        atomic_num = atom.GetAtomicNum()
        degree = atom.GetDegree()
        if degree > 0 and atomic_num > 1:
            n_h = atom.GetTotalNumHs(includeNeighbors=True)
            n_valence = periodic.GetNOuterElecs(atomic_num) - n_h
            n_principal = _principal_quantum_number(atomic_num)
            d = degree - n_h
            if d > 0:
                istate[j] = round(
                    1000 * (4.0 / (n_principal * n_principal) * n_valence
                            + 1.0) / d) / 1000
    return istate


def _gasteiger_charges(mol):
    """Gasteiger charges with a fixed S-analog value for NaN atoms (Se)."""
    rdPartialCharges.ComputeGasteigerCharges(mol)
    charges = np.array(
        [a.GetDoubleProp("_GasteigerCharge") for a in mol.GetAtoms()],
        dtype=np.float64)
    return np.where(np.isnan(charges), _SE_CHARGE_FALLBACK, charges)


def atom_weight_matrix(mol):
    """Return the (n_atoms, 9) OPT3D atomic-weight matrix for a molecule.

    ``mol`` must contain explicit hydrogens. Columns follow the cal3dcore
    concatenation order U/M/V/P/E/C/IP/IS/RC; all element tables are the
    carbon-normalized values from libset.py.
    """
    if mol.GetNumAtoms() < 2:
        raise ValueError("OPT3D requires at least two atoms")

    charges = _gasteiger_charges(mol) / _C_CHARGE_SCALE
    istate = _libset_istate(mol)

    weights = np.ones((mol.GetNumAtoms(), len(WEIGHT_NAMES)),
                      dtype=np.float64)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        weights[i, 1] = _table_value(mw, z, "mass")
        weights[i, 2] = _table_value(vdW, z, "vdW volume")
        weights[i, 3] = _table_value(pol, z, "polarizability")
        weights[i, 4] = _table_value(neg, z, "electronegativity")
        weights[i, 5] = charges[i]
        weights[i, 6] = _table_value(ionpol, z, "ionization potential")
        weights[i, 7] = istate[i]
        weights[i, 8] = _table_value(rcov, z, "covalent radius")
    return weights


def opt3d_from_coords(weights, coords, sL=DEFAULT_SL, ns=DEFAULT_NS,
                      chunk_size=100):
    """Compute one OPT3D vector from atomic weights and 3D coordinates.

    Returns an array ordered as (weighting, s), i.e. all Ns values for U,
    followed by M, V, P, E, C, IP, IS and RC. Identical to libset.cal3dcore
    with ndecimal=0: member = sin(s*d)/(s*d), s=0 -> 1.0.
    """
    weights = np.asarray(weights, dtype=np.float64)
    coords = np.asarray(coords, dtype=np.float64)
    if coords.shape != (weights.shape[0], 3):
        raise ValueError("coords must have shape (n_atoms, 3)")
    if weights.shape[1] != len(WEIGHT_NAMES):
        raise ValueError("weights must have nine columns")

    i, j = np.triu_indices(weights.shape[0], k=1)
    distances = np.linalg.norm(coords[i] - coords[j], axis=1)
    pair_weights = weights[i] * weights[j]
    s_values = np.arange(ns, dtype=np.float64) * float(sL)

    out = np.empty((ns, len(WEIGHT_NAMES)), dtype=np.float64)
    for start in range(0, ns, chunk_size):
        stop = min(start + chunk_size, ns)
        x = s_values[start:stop, None] * distances[None, :]
        # np.sinc(x/pi) = sin(x)/x and gives the correct limit at s=0.
        kernel = np.sinc(x / np.pi)
        out[start:stop] = kernel @ pair_weights
    return out.T.reshape(-1)


def embed_conformers(smiles, n_conformers=3, seed=42):
    """Build an explicit-H molecule and MMFF/UFF-relaxed ETKDG conformers."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    coords = []
    for c in range(n_conformers):
        params = rdDistGeom.ETKDGv3()
        params.randomSeed = seed + c
        conf_id = AllChem.EmbedMolecule(mol, params)
        if conf_id < 0:
            params.randomSeed = seed + c + 1
            conf_id = AllChem.EmbedMolecule(mol, params)
            if conf_id < 0:
                raise ValueError(f"3D embedding failed: {smiles}")
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, confId=conf_id, maxIters=500)
        else:
            try:
                AllChem.UFFOptimizeMolecule(mol, confId=conf_id, maxIters=500)
            except Exception:
                pass
        coords.append(mol.GetConformer(conf_id).GetPositions().copy())
    return mol, coords


def compute_opt3d(smiles, sL=DEFAULT_SL, ns=DEFAULT_NS, n_conformers=3,
                  seed=42, average=True):
    """Compute OPT3D directly from SMILES.

    By default three independently generated conformers are averaged, as in
    the OPERA logP pipeline. Set ``average=False`` to return one vector per
    conformer instead.
    """
    mol, conformers = embed_conformers(smiles, n_conformers, seed)
    weights = atom_weight_matrix(mol)
    descriptors = np.stack([
        opt3d_from_coords(weights, xyz, sL=sL, ns=ns) for xyz in conformers
    ])
    return descriptors.mean(axis=0) if average else descriptors


def descriptor_key(smiles, sL=DEFAULT_SL, ns=DEFAULT_NS, n_conformers=3):
    """A stable cache key for a list of SMILES and descriptor settings."""
    import hashlib
    payload = ("\n".join(smiles)
               + f"|sL={sL}|Ns={ns}|k={n_conformers}"
               + f"|weights={DESC_VERSION}").encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def save_descriptor_cache(path, descriptors, smiles, y, sL=DEFAULT_SL,
                          ns=DEFAULT_NS, n_conformers=3):
    path = Path(path)
    np.savez_compressed(
        path,
        X=np.asarray(descriptors, dtype=np.float32),
        y=np.asarray(y, dtype=np.float64),
        key=descriptor_key(smiles, sL, ns, n_conformers),
        weight_names=np.asarray(WEIGHT_NAMES),
        desc_version=DESC_VERSION,
        sL=float(sL),
        ns=int(ns),
        n_conformers=int(n_conformers),
    )
