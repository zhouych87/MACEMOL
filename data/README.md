# Data files

| File | Contents | Size |
|---|---|---|
| `opera.csv` | OPERA octanol-water logP data (two columns: SMILES, logP) | 13,963 rows, 537 KB |
| `SAMPL6_molecules.csv` | SAMPL6 external test set (11 molecules, SMILES and experimental logP) | 485 B |
| `SAMPL9_molecules.csv` | SAMPL9 external test set (16 molecules, SMILES and experimental logP) | 697 B |

Provenance and hashes:

| File | SHA256 |
|---|---|
| `opera.csv` | `f9e0c5012255078a597784989740c3871a58b34f6182008473596d539e7e7221` |
| `SAMPL6_molecules.csv` | `285c09c758e3ba09aaee9277a103e067e6deefbd439be4d300eaf2cd0b5aff36` |
| `SAMPL9_molecules.csv` | `f457fdc34fea62ac3d42e7823e843d51dba5a9bc08744e7ec36dcdb6b321edc2` |

All three hashes agree with the Supporting Information table `S0_source_hashes.csv`.

Notes:

- The OPERA logP data come from the dataset used by Tor et al. in the OPERA models paper
  (*J. Cheminform.* 2018, 10:5). What is included here is the author's own copy, in exactly the form
  used for the experiments of the manuscript, including the convention for salt and mixture rows;
  the processing logic is in `load_dataset` in `code/train_logp.py`.
- The SAMPL6 and SAMPL9 molecule sets are taken from the official SAMPL challenge files.
- The conformer cache `conformers_opera_k3.npz` (26 MB) is **not included**: it is generated on the
  fly by `embed_3d` in `code/train_logp.py` using RDKit ETKDGv3 + MMFF, and is rebuilt automatically on
  the first run.
- The scripts look for these CSV files in `../data/` relative to `code/` (or in the directory given by
  the `MACEMOL_DATA_DIR` environment variable). Conformer caches are written to `data/cache/` (override with
  `MACEMOL_CACHE_DIR`).
- Subdirectories of `data/`:
  - `supplementary_csv/` — all 19 machine-readable supplementary CSV tables (`S0_*.csv` … `S17_*.csv`; CSV file-number
    prefixes are independent of SI table numbers).
  - `MACEMOL_supplementary_tables.xlsx` — a single workbook containing all 19 CSV tables as worksheets, with an index sheet.
  - `results/` — archived run logs (`.jsonl`, `.csv`, `.json`), checkpoint provenance manifests, and SLURM logs supporting the reported tables.
