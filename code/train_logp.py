"""
Train Random Forest and XGBoost regressors on the MACE-like descriptor
to predict logP from the OPERA dataset (opera.csv).

Pipeline
--------
1. opera.csv: column 0 = SMILES, column 1 = logP.
   * mixture rows ("SMILES1|SMILES2", 74 rows): keep the first component
   * salts / fragments (".", 146 rows): keep the largest fragment
2. RDKit: AddHs -> ETKDGv3 conformer (seeded) -> MMFF (or UFF) relaxation
   -> 3D coordinates in Angstrom.
3. Descriptor: MACE_Mol with default parameters, fixed random seed
   (weights are untrained), invariant scalar channels of the sum-pooled
   molecular features. Molecules are evaluated in batches.
4. Models: sklearn RandomForest and XGBoost on an 80/20 split
   (stratification is unnecessary for regression of this size).

NOTE: the descriptor weights are randomly initialized and NOT trained;
the regressors learn on top of a fixed random equivariant projection of
the 3D geometry. This isolates the descriptive power of the
architecture itself.

Usage
-----
    python train_logp.py                # full run
    python train_logp.py --limit 200    # quick smoke test
"""

import os
import argparse
import csv
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MACEMOL_DATA_DIR", str(HERE.parent / "data")))
if not (DATA_DIR / "opera.csv").exists():
    DATA_DIR = HERE
CACHE_DIR = Path(os.environ.get("MACEMOL_CACHE_DIR", str(DATA_DIR / "cache")))
sys.path.insert(0, str(HERE / "libs"))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom
from rdkit import RDLogger

from MACE_Mol import MACE_Mol

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# 3D conformers
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Descriptor computation
# ---------------------------------------------------------------------

def compute_descriptors(smiles_list, batch_size: int = 64,
                        device: str = "cpu"):
    """Batched invariant molecular descriptors with default parameters."""

    torch.manual_seed(0)  # reproducible random descriptor weights

    model = MACE_Mol()  # all default parameters
    model = model.to(device)
    model.eval()

    valid_idx, valid_smiles = [], []

    all_Z, all_coords, groups = [], [], []

    print(f"embedding conformers (RDKit ETKDG + MMFF) ...", flush=True)

    kept = 0
    for i, smi in enumerate(smiles_list):
        out = embed_3d(smi)
        if out is None:
            continue
        Z, pos = out

        valid_idx.append(i)
        valid_smiles.append(smi)

        all_Z.append(torch.from_numpy(Z).long())
        all_coords.append(torch.from_numpy(pos))
        groups.append((all_Z[-1], all_coords[-1]))
        kept += 1

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(smiles_list)} SMILES processed "
                  f"({kept} embedded)", flush=True)

    print(f"embedded {kept}/{len(smiles_list)} molecules", flush=True)

    # -------------------------------------------------------------
    # batched forward passes
    # -------------------------------------------------------------

    n_batches = (len(groups) + batch_size - 1) // batch_size
    feats = []

    print(f"computing descriptors "
          f"({len(groups)} molecules, {n_batches} batches) ...",
          flush=True)

    t0 = time.time()
    with torch.no_grad():
        for b in range(n_batches):
            chunk = groups[b * batch_size:(b + 1) * batch_size]

            Z, coords, batch = MACE_Mol.collate(chunk)
            Z = Z.to(device)
            coords = coords.to(device)
            batch = batch.to(device)

            d = model(
                Z,
                coords,
                batch=batch,
                invariant=True,       # scalar (0e) channels
                return_atomic=False,
            )

            feats.append(d.cpu().numpy())

            if (b + 1) % max(1, n_batches // 10) == 0:
                dt = time.time() - t0
                print(f"  batch {b + 1}/{n_batches} "
                      f"({dt:.0f}s elapsed)", flush=True)

    X = np.concatenate(feats, axis=0)
    print(f"descriptor matrix: {X.shape}", flush=True)

    return valid_idx, X


# ---------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------

def evaluate(name, y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    print(f"\n{name}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R^2  : {r2:.4f}")

    return {"rmse": rmse, "mae": mae, "r2": r2}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0,
                        help="use only the first N molecules (testing)")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="auto",
        help="'auto' (cuda if available), 'cuda', 'cpu'",
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"device: {device}", flush=True)

    # -----------------------------------------------------------------
    # 1) data
    # -----------------------------------------------------------------

    print("loading opera.csv ...", flush=True)
    smiles, y = load_dataset(Path(args.csv))
    print(f"loaded {len(smiles)} valid molecules", flush=True)

    if args.limit:
        smiles, y = smiles[:args.limit], y[:args.limit]
        print(f"limited to {len(smiles)} molecules", flush=True)

    # -----------------------------------------------------------------
    # 2) descriptors
    # -----------------------------------------------------------------

    valid_idx, X = compute_descriptors(smiles, device=device)
    y = y[valid_idx]

    # -----------------------------------------------------------------
    # 3) split
    # -----------------------------------------------------------------

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.seed,
    )

    print(f"\ntrain: {X_train.shape[0]}  test: {X_test.shape[0]}",
          flush=True)

    # -----------------------------------------------------------------
    # 4) Random Forest
    # -----------------------------------------------------------------

    from sklearn.ensemble import RandomForestRegressor

    print("\ntraining RandomForest ...", flush=True)
    t0 = time.time()
    rf = RandomForestRegressor(
        n_estimators=300,
        random_state=args.seed,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    print(f"  fitted in {time.time() - t0:.0f}s", flush=True)

    rf_metrics = evaluate(
        "Random Forest (test)",
        y_test,
        rf.predict(X_test),
    )

    # -----------------------------------------------------------------
    # 5) XGBoost
    # -----------------------------------------------------------------

    from xgboost import XGBRegressor

    print("\ntraining XGBoost ...", flush=True)
    t0 = time.time()
    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    print(f"  fitted in {time.time() - t0:.0f}s", flush=True)

    xgb_metrics = evaluate(
        "XGBoost (test)",
        y_test,
        xgb.predict(X_test),
    )

    # -----------------------------------------------------------------
    # summary
    # -----------------------------------------------------------------

    print("\n" + "=" * 50)
    print(f"descriptor : MACE_Mol defaults, invariant scalar channels")
    print(f"dim        : {X.shape[1]}")
    print(f"molecules  : {X.shape[0]} "
          f"(train {X_train.shape[0]} / test {X_test.shape[0]})")
    print(f"RF         : RMSE {rf_metrics['rmse']:.4f}  "
          f"R^2 {rf_metrics['r2']:.4f}")
    print(f"XGBoost    : RMSE {xgb_metrics['rmse']:.4f}  "
          f"R^2 {xgb_metrics['r2']:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
