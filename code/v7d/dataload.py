"""OPERA/SAMPL data loading and RDKit conformer caching."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom

HERE = Path(__file__).resolve().parent.parent
RDLogger.DisableLog("rdApp.*")


def load_dataset(path: Path):
    """SMILES (cleaned) + logP from opera.csv."""

    smiles, logp = [], []

    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            s, y = row[0].strip(), float(row[1])

            # mixtures "A|B": keep the first component
            s = s.split("|")[0]

            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue

            # salts / multi-fragment: keep the largest fragment
            frags = Chem.GetMolFrags(mol, asMols=True)
            if len(frags) > 1:
                mol = max(frags, key=lambda m: m.GetNumAtoms())
                s = Chem.MolToSmiles(mol)

            smiles.append(s)
            logp.append(y)

    return smiles, np.asarray(logp, dtype=np.float64)


def embed_3d(smiles: str, seed: int = 42):
    """SMILES -> (Z, coords) with an MMFF/UFF-relaxed ETKDG conformer,
    or None if the molecule cannot be embedded."""

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol = Chem.AddHs(mol)

    params = rdDistGeom.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        # retry with a different seed before giving up
        params.randomSeed = seed + 1
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None

    if AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    else:
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
        except Exception:
            pass  # keep the plain ETKDG geometry

    conf = mol.GetConformer()
    pos = conf.GetPositions()

    Z = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()])

    return Z, pos.astype(np.float32)


def load_sAMPL(path: Path):
    """SAMPL6/SAMPL9 csv: (id, SMILES, log_P) with varying headers."""
    import csv
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        # columns: id, SMILES, logP (header names differ between files)
        smi_col = next(i for i, h in enumerate(header)
                       if "smil" in h.lower())
        val_col = next(i for i, h in enumerate(header)
                       if "log" in h.lower())
        for row in reader:
            if len(row) <= max(smi_col, val_col):
                continue
            try:
                rows.append((row[smi_col], float(row[val_col])))
            except ValueError:
                continue
    return rows


def build_or_load_cache(smiles, y, k, base_seed=42, cache_name=None):
    """
    K ETKDG conformers per molecule.

    Returns
    -------
    groups : list (per molecule) of lists (per conformer) of
             (Z LongTensor, pos FloatTensor)
    y_kept : logP of the kept molecules
    """

    key = hashlib.sha256(
        "\n".join(smiles).encode() + f"|k={k}".encode()
    ).hexdigest()[:16]

    cache = HERE / (cache_name or f"conformers_opera_k{k}.npz")

    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if str(data["key"]) == key:
            offsets = data["offsets"]          # [n_mol * k + 1]
            Z_flat = torch.from_numpy(data["Z"].astype(np.int64))
            pos_flat = torch.from_numpy(data["pos"].astype(np.float32))

            groups = []
            n_mol = (len(offsets) - 1) // k
            for i in range(n_mol):
                confs = [
                    (Z_flat[offsets[i * k + c]:offsets[i * k + c + 1]],
                     pos_flat[offsets[i * k + c]:offsets[i * k + c + 1]])
                    for c in range(k)
                ]
                groups.append(confs)

            print(f"loaded cached conformers: {len(groups)} molecules "
                  f"x {k} conformers", flush=True)
            return groups, data["y"]

    print(f"embedding {k} conformers per molecule "
          f"(RDKit ETKDG + MMFF) ...", flush=True)

    groups, y_kept = [], []

    for i, smi in enumerate(smiles):
        confs = []
        for c in range(k):
            out = embed_3d(smi, seed=base_seed + c)
            if out is None:
                break  # drop the molecule if any conformer fails
            confs.append(
                (torch.from_numpy(out[0]).long(),
                 torch.from_numpy(out[1]))
            )
        if len(confs) == k:
            groups.append(confs)
            y_kept.append(y[i])

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(smiles)} SMILES processed "
                  f"({len(groups)} kept)", flush=True)

    print(f"kept {len(groups)}/{len(smiles)} molecules", flush=True)

    offsets = np.zeros(len(groups) * k + 1, dtype=np.int64)
    for i, confs in enumerate(groups):
        for c, (Z, _) in enumerate(confs):
            offsets[i * k + c + 1] = (
                offsets[i * k + c] + Z.shape[0]
            )

    np.savez(
        cache,
        key=key,
        offsets=offsets,
        Z=np.concatenate(
            [Z.numpy() for confs in groups for Z, _ in confs]
        ),
        pos=np.concatenate(
            [p.numpy() for confs in groups for _, p in confs]
        ),
        y=np.asarray(y_kept, dtype=np.float64),
    )
    print(f"cached to {cache.name}", flush=True)

    return groups, np.asarray(y_kept, dtype=np.float64)
