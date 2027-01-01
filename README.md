# MACEMOL

This repository contains the code, data and archived run records for the manuscript **"An E(3)-equivariant molecular descriptor with controllable body order for partition-coefficient prediction"** (Zhenya Du, Jun Li, Yecheng Zhou).

## 1. Brief theory

MACEMOL is an E(3)-equivariant molecular descriptor whose nominal body order is set explicitly by the user. Each input molecule is represented by its atomic numbers `Z` and 3D Cartesian coordinates `r` (by default three ETKDGv3 conformers relaxed with MMFF94, seeds 42, 43 and 44). Atoms are embedded into an irreducible-representation space (`hidden_irreps`, e.g. `128x0e + 128x1o + 128x2e`). Neighbours within a cutoff distance (3.5 Å in the final recipe) form a radius graph; each edge is described by spherical harmonics up to angular momentum `l_max` (= 2) and by radial basis functions followed by a small MLP (enveloped sine / DimeNet-style Bessel basis, internal name `bessel`, `n_radial = 16`, `radial_hidden = 256`).

At every interaction block `t` (final `T = 4`), equivariant messages are formed by tensor products of neighbour features and edge spherical harmonics, with path weights predicted from the radial features, and are summed onto central atoms:

    m_i^(t) = sum_{j in N(i)} TP(h_j^(t), Y(r_ij_hat); w_ij^(t))

The aggregated message is then passed through a MACE-style **symmetric contraction** of correlation order κ. With `y_1 = m` and `y_k = L_k(rt(y_{k-1}, m))` for `k = 2..κ`, where `rt` is a binary exchange-symmetrized reduced tensor product and `L_k` are equivariant linear maps, the contraction computes `C_κ(m) = sum_{j=1..κ} y_j` and the block update is

    h_i^(t+1) = h_i^(t) + P_t( L_t( C_κ(m_i^(t)) ) ).

Products of aggregated neighbour messages raise the many-body character of the representation: starting from body order ν_0 = 1, each block updates `ν_{t+1} = κ·ν_t + 1`. Over `T = 4` blocks, κ = 1, 2, 3 and 4 give nominal body orders **5, 31, 121 and 341**, respectively. Because contraction acts on exchange-symmetrized irrep components replicated over the feature multiplicity, the coupling cost is independent of the channel multiplicity.

After the last block, five pooling operators convert per-atom features into molecular vectors: `sum`, `mean`, `gated` (learned sigmoid weights on scalar channels), `attention` (learned softmax weights) and `norm` (per-channel norms of summed equivariant features). Selecting the scalar (`0e`) channels (`invariant=True`) or taking channel norms gives strictly E(3)-invariant, fixed-length molecular descriptors. MACEMOL supports three usage regimes:

1. **Untrained**: random-weight backbone as a fixed equivariant featurizer + random forest or XGBoost.
2. **Pretrained backbone (reported recipe)**: supervised pretraining on OPERA logP for at most 3,000 steps (early stopping on validation), then descriptor extraction and an XGBoost regressor.
3. **End-to-end**: regression heads trained jointly with the backbone.

**Reported final recipe**: κ = 4 (`correlation=4`), T = 4 blocks, `hidden_irreps = "128x0e + 128x1o + 128x2e"`, `l_max = 2`, `n_radial = 16`, `radial_hidden = 256`, `cutoff = 3.5` Å, `radial_basis = "bessel"`, `pooling = "gated"` (128-dimensional scalar descriptor), and `XGBRegressor(n_estimators=2400, learning_rate=0.01, max_depth=7, subsample=0.8, colsample_bytree=0.8, random_state=0)`. Over ten complete retrains (split seeds 0–9, weight-init seed = split seed + 1), the reported mean ± SD is **OPERA RMSE 0.4208 ± 0.0134** (R² 0.9492 ± 0.0027) and mean per-split external RMSEs of **0.3073 ± 0.0662 on SAMPL6** and **0.9071 ± 0.0398 on SAMPL9**. Averaging the ten split-model predictions gives **retrospective ensemble RMSEs of 0.2788 on SAMPL6 and 0.8969 on SAMPL9** — these are retrospective ensemble estimates, not blind challenge submissions.

## 2. Repository layout and data availability

Unzip `macemol_github.zip` so that the items below sit at the root of your local clone of `https://github.com/zhouych87/MACEMOL`:

```
README.md                       This file
LICENSE                         MIT License
requirements.txt                Python dependencies
final_recipe.json               Machine-readable specification of the final recipe
code/                           All Python scripts (flat modules + opt3d/ + job_scripts/)
data/
  opera.csv                     OPERA logP training data (SMILES, logP; 13,963 rows)
  SAMPL6_molecules.csv          SAMPL6 external test set (11 molecules)
  SAMPL9_molecules.csv          SAMPL9 external test set (16 molecules)
  README.md                     Data provenance and SHA256 checksums
  supplementary_csv/            All 19 machine-readable CSV tables (S0_*.csv ... S17_*.csv)
  MACEMOL_supplementary_tables.xlsx  The same 19 CSV tables combined into one Excel workbook (with an Index sheet)
  results/                      Archived JSONL/CSV/JSON run records, checkpoint manifests and SLURM logs
MANIFEST_SHA256.csv             SHA256 and byte size of every file in this repository
```

Notes on data and provenance:

- **Data locations.** Scripts automatically locate `data/` relative to `code/` (or `code/opt3d/`). Set the environment variable `MACEMOL_DATA_DIR` to override the dataset directory. Generated conformer and OPT3D `.npz` caches are written to `data/cache/` (override with `MACEMOL_CACHE_DIR`), and generated `.pt` model checkpoints are written under `code/` (ignored by `.gitignore`).
- **CSV numbering vs SI table numbering.** The `S0_`–`S17_` prefixes in `data/supplementary_csv/` are **archival file identifiers**, independent of Supporting Information `Table S1`–`Table S22` numbering. In particular, `S10_phys9_7split.csv` is the historical 7-split phys9 run and is superseded by the 10-split `S17_phys9_10split.csv`.
- **Archived run records (`data/results/`).** JSONL files such as `hpo_tree_joint_results.jsonl` (the reported `corr4_steps3000` cell) live directly under `data/results/`, while `finalminimax/` holds the factorial, correlation-extension and physical-weight run records, and `opt3d/` holds the OPT3D 10-split records. Source hashes in `S0_source_hashes.csv` refer to the original cluster paths; `data/README.md` and `MANIFEST_SHA256.csv` give the checksums for this repository's files.
- **Not included due to size.** Trained model checkpoints (`best_model_v7d_*.pt`, ~745 MB each, above GitHub's 100 MB per-file limit) and precomputed `.npz` feature/conformer caches (up to ~242 MB) are **not** included. Backbone checkpoints can be regenerated with the command in Section 4.2 below; their identities and provenance are documented in `data/results/finalminimax/ckpt_identity.json`, `ckpt_inventory.json` and `ckpt_*_provenance.json`.

## 3. Installation

The manuscript experiments were run with Python 3.11.15, PyTorch 2.5.1 (CUDA 11.8), e3nn 0.4.4, RDKit 2025.09.5, XGBoost 3.2.0, NumPy 2.4.6, SciPy 1.17.1 and joblib 1.5.3.

```bash
# 1) Create and activate a Python 3.11 environment (conda or venv)
conda create -n macemol python=3.11 -y
conda activate macemol

# 2) Install PyTorch for your platform (CUDA 11.8 example; CPU-only wheels also work)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118

# 3) Install remaining dependencies
pip install -r requirements.txt
```

Optional packages:

- `cuequivariance-torch` — enables `--backend cueq` tensor products on NVIDIA GPUs (the default `--backend e3nn` is portable across CPU and GPU).
- `torch-cluster` — fast radius-graph neighbour search (a chunked brute-force fallback in `MACE_Mol.py` is used automatically if it is absent).
- **For `code/opt3d/` only** (the OPT3D control experiment): `train_eval.py` uses `ReadoutBlock` from **Bamboo-Mixer** (Apache-2.0). Clone Bamboo-Mixer and set the environment variable `BAMBOO_MIXER_ROOT` to its repository root (the directory containing `bamboo_mixer/`). `code/opt3d/libset.py` additionally imports `pyscf` and `openbabel`, but it is **not** imported by `opt3d.py`, `train_eval.py` or `phys9_10split.py` (their atomic weight tables are already embedded in `opt3d.py`).

## 4. How to use

All commands below assume you run them **from the repository root**. New results are written to `runs/` (create it with `mkdir -p runs`, or pass any output path you prefer). The supplied scripts append/skip completed splits in existing `--results` JSONL files, so use fresh file names when starting new runs.

### 4.1 Compute MACEMOL descriptors from SMILES

The following minimal example uses the final architecture with untrained weights and returns conformer-averaged 128-dimensional invariant descriptors. (To use a pretrained backbone, train it as in Section 4.2 and load weights with `model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])` before calling `.eval()`.)

```python
import sys
sys.path.insert(0, "code")

import torch
from MACE_Mol import MACE_Mol
from train_logp import embed_3d

model = MACE_Mol(
    hidden_irreps="128x0e + 128x1o + 128x2e",
    l_max=2,
    n_radial=16,
    n_layers=4,
    cutoff=3.5,
    radial_hidden=256,
    radial_basis="bessel",
    pooling="gated",
    correlation=4,
    backend="e3nn",
).eval()

smiles = ["CCO", "c1ccccc1"]  # ethanol, benzene
groups = []
for smi in smiles:
    mol_confs = []
    for seed in (42, 43, 44):
        z, xyz = embed_3d(smi, seed=seed)  # ETKDGv3 + MMFF/UFF relaxation
        mol_confs.append((torch.from_numpy(z).long(), torch.from_numpy(xyz)))
    groups.append(mol_confs)

rows = []
with torch.no_grad():
    for mol_confs in groups:  # average descriptor over the 3 conformers
        Z, coords, batch = MACE_Mol.collate(mol_confs)
        h, _ = model(Z, coords, batch, return_atomic=True, pooling="norm")
        d = model.pool_from_atomic(h, batch, invariant=True, pooling="gated")
        rows.append(d.mean(dim=0))

X = torch.stack(rows)  # tensor of shape (2, 128)
print(X.shape)
```

For end-to-end or multi-readout models, `code/train_logp_v7c.py` provides `LogPHeadsV6` and `forward_readouts`, and `code/train_logp.py` provides the random-weight baseline (`python code/train_logp.py --device auto --csv data/opera.csv`).

### 4.2 Reproduce the reported 10-split recipe from scratch

Two stages are needed: (a) train and save ten backbone checkpoints (each a complete retrain with a different OPERA partition and weight initialization), and (b) fit the XGBoost models on the frozen pretrained descriptors.

```bash
mkdir -p runs

# Stage A: pretrain 10 backbones (kappa=4, up to 3000 steps, 3 conformers, cutoff 3.5 A).
# Saves best_model_v7d_<hash>.pt files into code/ and per-split metrics to runs/.
python code/train_eval_v7d_10split.py \
    --device cuda --backend e3nn \
    --steps 3000 --n-splits 10 --correlation 4 --cutoff 3.5 \
    --conformers 3 --batch 32 \
    --results runs/v7d_corr4_results.jsonl \
    --summary runs/v7d_corr4_summary.csv

# Stage B: fit the tree models on the saved kappa=4 checkpoints.
# xgb_l2n2400 + pretrained/gated is the reported final model.
python code/hpo_tree_sweep.py \
    --device cuda --corr 4 \
    --splits 0 1 2 3 4 5 6 7 8 9 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results runs/hpo_tree_joint_results.jsonl
```

For a fast smoke test of the training pipeline, reduce the workload, e.g. `--limit 200 --steps 10 --n-splits 2` in Stage A (use matching settings in Stage B or skip Stage B on the smoke-test checkpoints). The default configuration dictionary `CFG` in `code/train_eval_v7d_10split.py` sets `hidden_irreps`, `n_radial`, `radial_hidden`, `radial_basis` and `pooling`; `--correlation` and `--cutoff` override it from the command line.

### 4.3 Re-run the three supplementary control experiments

These scripts reproduce `S8`/`S9` (RDKit features), `S17` (phys9) and `S13` (OPT3D) records:

```bash
# (1) RDKit feature augmentation: base, delta-Crippen and plus-RDKit XGBoost models (S8/S9)
python code/tier_a_rdkit.py \
    --csv data/opera.csv --device cuda \
    --splits 0 1 2 3 4 5 6 7 8 9 \
    --results runs/tier_a_results.jsonl

# (2) phys9 experiment: nine atom-wise physical-weight inputs to the network (S17, 10 splits)
python code/phys9_10split.py \
    --csv data/opera.csv --device cuda --backend e3nn \
    --steps 3000 --batch 32 --splits 0 1 2 3 4 5 6 7 8 9 \
    --results runs/phys9_results.jsonl
# Summarize an existing phys9 file and run paired tests against data/results/hpo_tree_joint_results.jsonl:
python code/phys9_10split.py --results runs/phys9_results.jsonl --summarize-only

# (3) OPT3D -> Bamboo-Mixer baseline (S13); requires BAMBOO_MIXER_ROOT (see Section 3).
# Builds the k=3 conformer cache automatically on first run into data/cache/.
cd code/opt3d
BAMBOO_MIXER_ROOT=/path/to/bamboo_mixer-main python train_eval.py \
    --device cuda --workers 24 --n-splits 10 \
    --results ../../runs/opt3d_10split_results.jsonl \
    --summary ../../runs/opt3d_10split_summary.csv
cd ../..
```

### 4.4 Verify tables and summarize archived records without training

To read and average the already-published per-split results directly:

```python
import pandas as pd

per_split = pd.read_csv("data/supplementary_csv/S1_final_per_split.csv")
print(per_split[["opera_rmse", "SAMPL6_rmse", "SAMPL9_rmse"]].agg(["mean", "std"]))

s16 = pd.read_csv("data/supplementary_csv/S16_kappa_steps_factorial.csv")
sub = s16[(s16["cell"] == "corr4_steps3000") & (s16["readout"] == "pretrained/gated")]
print(sub["opera_rmse"].mean(), sub["opera_rmse"].std())  # 0.4208..., 0.0134...
```

To re-run the pre-declared recipe-selection analysis and CSV export **from the archived JSONL records** (already verified to reproduce the reported numbers and to regenerate `S16_kappa_steps_factorial.csv` and `S17_phys9_10split.csv` identically):

```bash
# Writes a fresh summary JSON; reads data/results/ and data/results/finalminimax/ automatically.
python code/select_final_recipe.py --out runs/finalminimax_summary_new.json

# Regenerates S16 and S17 CSVs into a separate folder (so data/supplementary_csv/ is untouched).
MACEMOL_EXPORT_DIR=runs/exported_csv python code/export_csv.py
```

Both scripts also honour `MACEMOL_RESULTS_ROOT` (default `data/results`), `MACEMOL_RESULTS_DIR` (default `data/results/finalminimax`) and `MACEMOL_DATA_DIR` (default `data/`).

### 4.5 SLURM / cluster job templates

`code/job_scripts/` (and `code/job_scripts/finalminimax/`) and `code/opt3d/*.sbatch` are the **archival job scripts** used on the authors' GPU cluster. They contain the original cluster's absolute paths, conda environment location, partition and `--gres` GPU specifications (e.g. `/home/share/zhouych/...`). Adapt those lines to your own cluster before submitting, and adjust paths so scripts run with `code/` on `PYTHONPATH`.

## 5. License, external data and citation

- **Code license:** MIT License (see `LICENSE`).
- **Data sources:** OPERA logP data originate from the public OPERA dataset (Mansouri et al., *J. Cheminform.* 2018, 10:5); SAMPL6 (octanol–water) and SAMPL9 (toluene–water) molecule sets come from the official SAMPL challenges. Please cite the original data/challenge publications and the official SAMPL9 archive (Amezcua, Mobley and Bergazin, Zenodo, 2023, DOI: `10.5281/zenodo.7644720`) when reusing them. Third-party packages (PyTorch, e3nn, RDKit, XGBoost, Bamboo-Mixer, etc.) remain under their respective licenses.
- **Citation:** If you use MACEMOL, please cite Du, Z.; Li, J.; Zhou, Y., *An E(3)-equivariant molecular descriptor with controllable body order for partition-coefficient prediction* (JCIM submission) and this repository (`https://github.com/zhouych87/MACEMOL`).
