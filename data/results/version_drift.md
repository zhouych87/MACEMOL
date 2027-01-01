# Known version differences (version drift)

Two core programs were modified after the archived records were taken (`S0_source_hashes.csv`). This
note records the differences so that a reader can tell whether a given file is byte-identical to the
record in the Supporting Information.

## 1. `finalminimax/train_eval_v7d_10split.py`

| Version | SHA256 | Bytes | State |
|---|---|---|---|
| Current (`code/finalminimax/train_eval_v7d_10split.py`) | `cb8b82bb66e6e6798c42b669e79fb3d50eda2654893e7769f3f7662c3547f13a` | 22,822 | OOM drop counters added after archiving |
| Supporting Information version (`code/finalminimax/train_eval_v7d_10split.py.bak_preoom`) | `3eea95a47f7ae92ca5001bb7f0f14e7e6ae7f254d0edb5e97c4e440a353a6e9a` | 22,305 | identical to `S0_source_hashes.csv` |

The difference (measured with diff) consists only of the added OOM accounting: the import of
`oom_counters` and `reset_oom_counters` from `train_logp_v4`, a call to `reset_oom_counters()` before
each split, and a new `"oom_dropped_molecules"` field in every split record. The training protocol
(data split, initialisation seed, number of pretraining steps, descriptor extraction, tree fitting,
record format) is unchanged. That field is the source of the hardware-control statement in Sec. 3.3
that the kappa=5/6 extension cells dropped no molecules at all, while the reference re-run dropped
3,582.

## 2. `finalminimax/select_final_recipe.py`

| Version | SHA256 | Bytes | State |
|---|---|---|---|---|
| Current (`code/finalminimax/select_final_recipe.py`) | `3dc6833e6fc48122045f113e68e03fe19aa0ee1cf495ce0bfec6d987f600c84e` | 36,754 | includes the kappa=5/6 extension cells and the OOM counts |
| Supporting Information version | `eff5bc6670316b392bb55cd8eeb411540e918758289379fc07d019e82a8ad001` | 18,134 | the four-cell factorial version from before the extension |

The visible differences between the two versions are the new `EXT_CELL_FILES` entries (corr4ref,
corr5, corr6), the OOM drop files (`oom_drops_*.json`), the paired comparison and the ensemble
bootstrap for the extension cells, and the corresponding expansion of `finalminimax_summary.json`.

> **Not verified**: the Supporting Information version (18,134 bytes) no longer exists on the compute
> node, so a byte-level diff was not possible. The statement that "the `CELL_FILES` mapping of the four
> original cells and the selection rule are literally unchanged between the two versions" therefore
> **remains unverified and is not asserted here**. Readers who need certainty should request that
> version from the author. In the current version the mapping of the four original cells can be read
> directly from `CELL_FILES`, and the corresponding result files match the Supporting Information
> hashes one by one (see README section 5).

## 3. `code/v7d/train_eval_v7d_10split.py` and `code/finalminimax/train_eval_v7d_10split.py`

These are two module-layout variants of the same driver: the former uses `ROOT = HERE.parent` and
imports from `dataload` / `training`, the latter is self-contained and imports from `train_logp` /
`train_logp_v4`. The split logic, descriptor extraction, tree fitting and record format are identical;
the difference is limited to import paths and the `HERE`/`ROOT` handling, as stated at the top of
`logs/finalminimax/README.md`.

## 4. The duplicated modules under `code/finalminimax/`

`MACE_Mol.py`, `train_logp.py`, `train_logp_v3.py`, `train_logp_v4.py`, `train_logp_v7c.py`,
`eval_v7c_sampl.py` and `hpo_tree_sweep.py` each exist both at the root of `code/` and under
`code/finalminimax/`. All seven pairs were compared with SHA256 and are **byte-identical**, which
confirms the "byte-identical copies" claim in `logs/finalminimax/README.md`. Both copies are kept
so that each directory can run on its own, since the scripts resolve their imports relative to their
own location.
