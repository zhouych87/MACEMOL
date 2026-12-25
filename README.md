# MACEMOL logP  -  Code and logs for the core experiments of the manuscript

This repository collects the **programs and run logs** of the core experiments reported in the
MACEMOL manuscript (an E(3)-equivariant molecular descriptor for logP prediction).

---

## 1. Repository layout

```
macemol_github_release/
|-- README.md                     This file
|-- FILE_MAP.csv                  Item-by-item map: program <-> manuscript location <-> log file
|-- MANIFEST_SHA256.csv           SHA256 and byte size of every file in the repository
|-- final_recipe.json             The reported recipe (kappa=4 / gated / XGBoost) and its metrics
|-- .gitignore                    Excludes weights, caches and derived data
|-- requirements.txt              Python dependencies (torch / e3nn / xgboost / rdkit ...)
|
|-- data/
|   |-- opera.csv                 OPERA logP data (13,963 rows, SMILES,logP)
|   |-- SAMPL6_molecules.csv      SAMPL6 external test set (11 molecules)
|   |-- SAMPL9_molecules.csv      SAMPL9 external test set (16 molecules)
|   `-- README.md                 Provenance, hashes and regeneration notes for the data
|
|-- code/
|   |-- MACE_Mol.py               Descriptor backbone (E(3) equivariant, kappa symmetric contraction, 5 pooling operators)
|   |-- train_logp.py             Baseline: random-weight descriptor + RF/XGBoost
|   |-- train_logp_v3.py          Main pipeline: 4 blocks / 900 steps / 3 conformers
|   |-- train_logp_v4.py          OOM-safe training loop + descriptor extraction helpers (shared downstream)
|   |-- train_logp_v6.py          * Stage I round 1: random search + coordinate refinement
|   |-- train_logp_v7.py          * Stage I round 2: exhaustive grid search (108 configurations)
|   |-- train_logp_v7c.py         * Stage I round 3: capacity extension / fine tuning (18 configurations)
|   |-- v8hpo.py                  * Structural HPO at correlation order 4 (18 configs, 3-split screen then 10 splits)
|   |-- eval_v6_sampl.py ... eval_v7c_sampl.py   External SAMPL6/9 evaluation of the models of each stage
|   |-- hpo_tree_sweep.py         * Tree-layer / readout hyperparameter sweep (checkpoints located by hash)
|   |-- v7d/                      Shared modules of the final protocol (data loading / training / utilities)
|   |-- finalminimax/             * Stage II: the kappa factorial design, the selection rule and its verification
|   `-- job_scripts/              Slurm job scripts of the archived stages (the original command record)
|
`-- logs/
    |-- finalminimax/             All kappa=3/4/5/6 sweep results, checkpoint manifests and Slurm outputs
    |-- v6hpo/ ... (root)         Stage I result JSONL/CSV files and job outputs
    `-- ...                       Remaining archived results and summaries
```

* A star marks a program whose results are reported directly in the manuscript.

---

## 2. Programs and the experiments they produced

The complete item-by-item map (23 entries, each with its log file names) is in **`FILE_MAP.csv`**.
The core correspondence is summarised below.

### 2.1 Stage I: the single-split development campaign (Sec. 2.10)

| Round in the manuscript | Program | Scale | Key logs |
|---|---|---|---|
| Round 1: random search + coordinate refinement | `code/train_logp_v6.py` | 64 random configurations + 2 refinement rounds + the top 3 re-run with extra seeds = 102 runs | `logs/v6hpo/v6_hpo_results.jsonl`, `.csv` |
| Round 2: grid search | `code/train_logp_v7.py` | exhaustive 3x3x3x4 = 108 configurations, 90/10 split | `logs/v7_hpo_results.jsonl` |
| Round 3: capacity extension (capacity fine tuning) | `code/train_logp_v7c.py` | 18 configurations (n_radial x radial_hidden x hidden_irreps) | `logs/v7c_hpo_results.jsonl` |
| Structural HPO at kappa=4 | `code/v8hpo.py` | 18 configs x 3-split screen, the winner completed to 10 splits | `logs/v8hpo_results.jsonl`, `logs/v8hpo_nr32_cut4_10split.jsonl` |

> Note: the manuscript describes the third round as a "capacity extension beyond the grid boundary".
> Its program is `train_logp_v7c.py` (the source docstring calls it the "scale-up round").

### 2.2 Stage II: correlation order kappa = 3 / 4 / 5 / 6 (Sec. 3.3, Tables 4 and 5)

Backbone training (one independent, complete retraining per cell across ten splits) and the tree-layer
sweep are handled by two programs; selection and verification by one program each:

| Role | Program |
|---|---|
| Backbone training + descriptor extraction + ten-split retraining | `code/finalminimax/train_eval_v7d_10split.py` (shared modules in `code/v7d/`) |
| Tree/readout sweep over frozen checkpoints | `code/finalminimax/tree_sweep_finalminimax.py`, `code/finalminimax/hpo_tree_sweep.py` |
| Implementation of the pre-declared selection rule | `code/finalminimax/select_final_recipe.py` |
| Independent recomputation of the kappa=5/6 paired differences, the drift band and the ensemble bootstrap | `code/finalminimax/verify_kappa5.py`, `verify_kappa6.py`, `kappa_extra.py`, `ens_bootstrap.py` |

The result file of each cell is given directly by `CELL_FILES` and `EXT_CELL_FILES` in
`select_final_recipe.py`:

| Cell | Description | Result file |
|---|---|---|
| corr3 / 900 | kappa=3, 900 steps (campaign configuration) | `logs/finalminimax/hpo_tree_corr3_900_results.jsonl` |
| corr3 / 3000 | kappa=3, 3000 steps (archived sweep) | `logs/hpo_tree_r2_results.jsonl` |
| corr4 / 900 | kappa=4, 900 steps (the cell that completed the factorial) | `logs/finalminimax/hpo_tree_corr4_900_results.jsonl` |
| **corr4 / 3000 (the reported cell)** | kappa=4, 3000 steps | `logs/hpo_tree_joint_results.jsonl` |
| corr4ref / 3000 | protocol-identical kappa=4 re-run, used as the retraining-drift yardstick | `logs/finalminimax/hpo_tree_corr4ref_3000_results.jsonl` |
| corr5 / 3000 | kappa=5 extension cell | `logs/finalminimax/hpo_tree_corr5_3000_results.jsonl` (plus merged / partA / partB) |
| corr6 / 3000 | kappa=6 extension cell | `logs/finalminimax/hpo_tree_corr6_3000_results.jsonl` |

The archived kappa=3 comparison is additionally supported by `logs/hpo_tree_results.jsonl` (three-split
tree-layer sweep) and `logs/hpo_tree_val_results.jsonl` (the continuation over splits 4-9); these are
the source records behind the "Correlation-3 comparison" of the Supporting Information.

### 2.3 The final model

The reported recipe (also in `final_recipe.json`):

- Backbone: kappa = 4, T = 4 interaction blocks, `128x0e + 128x1o + 128x2e`, n_radial = 16,
  radial_hidden = 256, cutoff = 3.5 A, Bessel radial basis, gated pooling; pretraining for 3,000 steps
  (early stopping with a patience of 6 evaluations), batch 32, 3 conformers per molecule, weight
  initialisation seed = split seed + 1;
- Descriptor: the 128-dimensional invariant gated descriptor;
- Regressor: XGBoost, 2,400 trees, learning rate 0.01, depth 7, row/column subsampling 0.8.

**The trained weights are not in this repository**: each `.pt` checkpoint is about 745 MB, above the
GitHub per-file limit of 100 MB, so by agreement only the code, the configuration and the logs are
published. The complete commands that regenerate the weights and descriptors are given in
`logs/finalminimax/README.md` and in `code/job_scripts/rmaceval_corr4` and
`code/job_scripts/rmaceval_joint`.
The binding of checkpoints to splits is recorded in `logs/finalminimax/ckpt_*_provenance.json`; the
checkpoint identity manifests are `logs/finalminimax/ckpt_identity.json` and `ckpt_inventory.json`.

---

## 3. Environment

```bash
conda create -n mace python=3.11 -y && conda activate mace
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# optional accelerations:
pip install cuequivariance-torch torch-cluster
```

The environment and GPU inventory of the original jobs are recorded in
`logs/finalminimax/gpu_inventory.json` and `code/finalminimax/env_versions.sh`. The original
environment was the conda env `maceiso` (MACE 0.3.16 plus the MACE-LES patch).

## 4. Reproduction notes

1. **Single-split development campaign** (Sec. 2.10):
   ```bash
   cd code
   python -u train_logp_v6.py --device cuda --backend e3nn --steps 900 --batch 32 --layers 4 \
       --conformers 3 --atom-budget 2500 --n-random 64 --refine-rounds 2 --final-seeds 1,2 --max-hours 110
   python -u train_logp_v7.py --device cuda --backend e3nn --steps 900 --batch 32 --layers 4 \
       --conformers 3 --atom-budget 2500 --max-hours 110
   python -u train_logp_v7c.py --device cuda --backend e3nn
   ```
2. **The kappa factorial design** (Sec. 3.3): see `code/finalminimax/sb_corr4_900.sh`,
   `sb_sweep_corr3_900.sh`, `sb_corr5_3000.sh`, `sb_sweep_c5_3000.sh`, `sb_corr6_3000.sh`,
   `sb_sweep_c6_3000.sh` and `sb_corr4ref_3000.sh`. Each script begins with the original submitted
   command, including its Slurm resource declaration.
3. **Selection and verification**:
   ```bash
   cd code/finalminimax
   python -u select_final_recipe.py      # applies the pre-declared rule, writes finalminimax_summary.json
   python -u verify_kappa5.py            # recomputes the kappa=5 differences from the raw sweep records
   python -u verify_kappa6.py            # same for kappa=6
   ```
4. **Checkpoint binding**: before a sweep, generate the checkpoint list with
   `make_ckpt_list_by_identity.py` (or the builder for the relevant cell). It pins every checkpoint to
   its full run identity: `config hash | split | init seed | steps | conformer count | correlation order`.

> The path constants inside `finalminimax/select_final_recipe.py` point at the original compute
> directory `/home/share/zhouych/macemol/logp/finalminimax`; rewrite `HERE` / `SRC` accordingly when
> recomputing on a different machine.

## 5. Integrity checks

- `MANIFEST_SHA256.csv` gives the SHA256 and byte size of every file in this repository (the manifest
  does not hash itself).
- The files that overlap with the Supporting Information table `S0_source_hashes.csv` were compared
  **one by one and all matched**, including:
  `MACE_Mol.py`, `train_logp.py`, `train_logp_v7c.py`, `hpo_tree_sweep.py`,
  `hpo_tree_results.jsonl`, `hpo_tree_val_results.jsonl`, `hpo_tree_r2_results.jsonl`,
  `hpo_tree_joint_results.jsonl`, `v7d_corr4_results.jsonl`, `v7d_steps3000_10split_results.jsonl`,
  `v8hpo_results.jsonl`, `v8hpo_nr32_cut4_10split.jsonl`,
  `finalminimax/hpo_tree_corr3_900_results.jsonl`, `finalminimax/hpo_tree_corr4_900_results.jsonl`,
  `finalminimax/v7d_corr4_900_results.jsonl`, `finalminimax/v7d_corr4_900_summary.csv`,
  `finalminimax/tree_sweep_finalminimax.py`, `finalminimax/make_ckpt_list_corr4_900.py`.
- Two known version differences are documented in `logs/version_drift.md`:
  `finalminimax/train_eval_v7d_10split.py` gained OOM drop counters after archiving (current version
  `cb8b82bb...`; the version recorded in the Supporting Information, `3eea95a4...`, is kept as
  `train_eval_v7d_10split.py.bak_preoom`), and `finalminimax/select_final_recipe.py` grew from
  18,134 to 36,754 bytes when the kappa=5/6 extension was added (current version `3dc6833e...`).
- Removed from the package: `__pycache__`, `.bak*` backups (except the one file listed above), `*.pt`
  weights, and the non-core comparator experiments (phys9 physical weights, RDKit tier_a, OPT3D),
  since only the core experiments were agreed to be published. The two phys9 job logs
  (`slurm-8416.out`, `slurm-8485.out`) are not included either.

## 6. About the data files

The three CSVs under `data/` are the inputs the scripts need (the OPERA logP training data and the two
SAMPL external sets), about 0.5 MB in total; their hashes match the records in the Supporting
Information and their provenance is described in `data/README.md`. If you prefer a repository that
contains code and logs only, delete the `data/` directory: the scripts read these files from the
working directory and rebuild the conformer cache automatically.

## 7. Licence and citation

This repository contains only the experimental code and run records of the manuscript authors. If you
cite the results contained in it, please cite the manuscript and its Supporting Information, and
refer to the source records listed in `FILE_MAP.csv`.
