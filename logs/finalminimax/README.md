# finalminimax - final protocol runs for the MACEMOL logP manuscript

Created 2026-12-07 on node18. This directory holds the runs that close the
"single-split screen -> final recipe" gap and complete the nine-physical-weight
experiment to ten splits.

## Why this directory exists

* The module `train_eval_v7d_10split.py` was moved into `v7d/` on 2026-11-29,
  so the top-level `hpo_tree_sweep.py` and `phys9_10split.py` in the parent
  directory no longer import. Every file needed for the final protocol is
  therefore copied here, verbatim, so the reported numbers can be regenerated
  from one place.
* `MACE_Mol.py`, `train_logp.py`, `train_logp_v3.py`, `train_logp_v4.py`,
  `train_logp_v7c.py` and `eval_v7c_sampl.py` are byte-identical copies
  (md5 verified) of the modules that produced the archived results.
* `train_eval_v7d_10split.py` is the 2026-10-10 revision of the driver; it is
  identical to `v7d/train_eval_v7d_10split.py` except for the module layout
  (imports of `dataload.py` / `training.py` / `utils.py`) and for
  `HERE` -> `ROOT` path handling. The split logic, descriptor extraction,
  tree fitting and record format are unchanged.
* Data are symlinks to the parent directory (`opera.csv`,
  `conformers_opera_k3.npz`, `SAMPL6_molecules.csv`, `SAMPL9_molecules.csv`).

## Protocol

Ten complete retraining runs: OPERA is split 9:1 with
`train_test_split(test_size=0.1, random_state=split_seed)`, 1,024 validation
molecules are carved from the training pool with `numpy.random.default_rng`,
the backbone is re-initialised per run (init seed = split seed + 1), pretraining
runs to 3,000 steps (900 steps in the campaign configuration) with early
stopping, descriptors are averaged over K = 3 conformers, and the tree regressor
is refit on the training part only. Split seeds 0-9.

## Runs

| job | script | purpose |
|---|---|---|
| 8414 | `sb_corr4_900.sh` | missing cell of the kappa x steps factorial: corr=4, 900 steps, 10 splits |
| 8479 | `sb_sweep_corr3_900.sh` | tree/readout sweep on the archived corr=3, 900-step checkpoints (campaign configuration) |
| 8416 | `sb_phys9.sh` | nine-physical-weight experiment, splits 7-9 (0-6 already archived) |
| 8417 | `sb_sweep_corr4_900.sh` | tree/readout sweep on the new corr=4, 900-step checkpoints (afterok:8414) |

### Which version of the job scripts actually ran

Slurm copies a batch script into the spool at submission time, so editing the
`*.sh` file in this directory after `sbatch` does **not** change a job that
has already been submitted. The scripts in this directory were edited after
submission, and the difference is recorded here.

Job 8417 (the corr=4 / 900-step sweep) therefore ran the version that was
submitted on 7 December, which built its checkpoint list with
`ls -1 best_model_v7d_*.pt > ckpt_corr4_900.txt`. The hardened builder
`make_ckpt_list_corr4_900.py` was written afterwards and was **not** the code that
produced the list for this run; the file `sb_sweep_corr4_900.sh` in this directory now
contains the hardened call and describes what a future submission would run.

The result is unaffected, and this was checked rather than assumed:

* after job 8414 finished, `make_ckpt_list_corr4_900.py` was run over the same
  directory with the same `--min-mtime` bound; it accepted exactly ten
  checkpoints, all with `cfg.correlation = 4`, with split seeds 0-9 and no
  duplicated split, and rejected no candidate. The record is in
  `ckpt_corr4_900_provenance.json`.
* `tree_sweep_finalminimax.py` re-derives the list-to-split mapping from the metadata
  inside each checkpoint, so the order of the list does not matter, and it
  aborts with "missing checkpoints for splits" if any split is absent. The
  list used by the run contained exactly the ten checkpoints of job 8414.
* `ckpt_corr4_900.txt` is the list actually used by job 8417 (alphabetical);
  `ckpt_corr4_900_verified.txt` is the split-ordered list produced by the checker.

The submitted script of a finished job cannot be recovered afterwards
(`scontrol write batch_script` reports "Invalid job id specified" and the spool is not
readable), so the job logs `slurm-<jobid>.out` in this directory are the primary
record of what each job executed.

Outputs:

* `v7d_corr4_900_results.jsonl`, `v7d_corr4_900_summary.csv` - backbone run
* `hpo_tree_corr3_900_results.jsonl`, `hpo_tree_corr4_900_results.jsonl` -
  tree/readout sweeps, same record format as `hpo_tree_joint_results.jsonl`
* `phys9_results.jsonl` - ten splits (7 archived + 3 new)
* `finalminimax_summary.json` - aggregated comparison and recipe selection,
  written by `select_final_recipe.py`

## Selection criterion (fixed before any of the four cells was inspected)

* The candidate recipe is one of the four (kappa, pretraining-steps) cells.
* Every cell is scored with the same downstream regressor (XGB, 2,400 trees,
  lr 0.01, depth 7, subsample/colsample 0.8) and the same readout (gated),
  over all ten retraining splits, so the comparison isolates the two training
  factors.
* The primary score is the mean OPERA test RMSE, i.e. the training
  distribution. Cells whose mean OPERA RMSE lie within one pooled standard
  deviation of the best cell are treated as tied and are separated by the mean
  SAMPL6 RMSE and then the mean SAMPL9 RMSE.
* Mean-prediction (ensemble) metrics are reported for every cell but do not
  decide the winner.
* The script also computes, for every cell, the paired differences against the
  selected recipe with a Wilcoxon test, and the paired ten-split statistics of
  the nine-physical-weight experiment against that same baseline.

## Hardware and scheduling notes (2026-12-07)

The cluster owns a single RTX4090 (node21) and three V100G32 nodes, all of which
were occupied by long-running external jobs at submission time (node19 reports
"No devices were found" and cannot be used at all). The four jobs were therefore
re-balanced with `scontrol update`; the `#SBATCH` headers in the scripts in
this directory were edited to match what the scheduler actually ran, so the
scripts remain a faithful record of the executed configuration.

| job | requested | actually run | note |
|---|---|---|---|
| 8414 | RTX4090, 24 CPU, 30 h | RTX4090, 24 CPU, 30 h | unchanged |
| 8479 | RTX4090, 24 CPU, 30 h | RTX3080, 24 CPU, 12 h | re-submitted to node18 after the checkpoint list was corrected (see below) |
| 8416 | V100G32, 24 CPU, 30 h | RTX4090, 24 CPU, 30 h | + `afterok:8414`; the V100G32 nodes were busy |
| 8417 | RTX4090, 24 CPU, 30 h | RTX3090, 12 CPU, 12 h | + `afterok:8414`; the sweep needs the 8414 checkpoints |

Consequences for the manuscript:

* Jobs 8479 and 8417 are inference-only (descriptor extraction + tree fitting),
  so the GPU model does not affect their numbers.
* Job 8416 trains the nine-physical-weight backbone for splits 7-9 on an
  RTX4090, whereas the archived splits 0-6 were trained on a V100G32. Both are
  CUDA devices of the same precision; the trained models differ only through
  non-deterministic CUDA kernel reductions, not through the protocol. This
  hardware difference is disclosed in the SI.
* Job 8414 (corr=4, 900 steps, 10 splits) and the archived corr=3, 900-step
  checkpoints were both trained on an RTX4090 (archived run `rmaceval`, job
  `macev7d3k10`), so the factorial comparison is hardware-consistent.

## Checkpoint provenance for the archived corr=3 / 900-step cell

The archived campaign checkpoints live in `../v7dv9models/`, where 56 files
with the `best_model_v7d_*` prefix coexist from many different runs. They are
distinguished only by an md5 of the configuration, so a checkpoint cannot be
identified from its name alone.

The first version of the checkpoint list (`make_ckpt_list.py`) grouped the
files by calendar date and took the first match per split. That is unsafe here:
the 900-step run (10-11 10:44 - 17:23) and the first split of the 3000-step
run (10-11 23:07) fall on the same calendar date, and the 3000-step checkpoint
sorted first. The resulting list therefore contained one 3000-step model
(`best_model_v7d_28856074.pt`) in place of the 900-step split-0 model
(`best_model_v7d_7fd448a5.pt`).

The defect was detected by two independent checks:

1. The archived results file `../v7d_10split_randinit_results.jsonl` was
   written at 10-11 17:33, and the 900-step run ends at 17:23, whereas the
   3000-step run does not start until 23:07.
2. The file sizes form two disjoint classes - 745,395,762 bytes for the
   corr=3 models and 745,400,410 bytes for the corr=4 models - so the size
   confirms the model configuration of a checkpoint, although it does not
   encode the pretraining budget (the 900-step and the 3000-step corr=3
   models have the same size). The budget of the selected run is witnessed
   instead by the wall-clock time per split in the archived summary CSV
   (about 2,660 s for the 900-step runs against about 6,200 s for the
   3000-step run).

Numerically, the wrongly substituted checkpoint reproduced the archived
corr=3 / 3000-step split-0 OPERA RMSE (0.4099 against 0.4092 in
`hpo_tree_r2_results.jsonl`) rather than the 900-step value (0.4435 in
`v7d_10split_randinit_results.jsonl`).

`make_ckpt_list_fixed.py` rebuilds the list under explicit provenance rules
(ties every checkpoint to the archived run that produced it, requires exactly
splits 0-9, and requires a single model configuration) and writes
`ckpt_corr3_900_provenance.json` alongside the list. The corrected list is
recorded in the sweep's own output, and `select_final_recipe.py` verifies the
result numerically: the sweep evaluates `xgb_base`, whose hyperparameters are
identical to those of the archived training driver, so the `xgb_base` records
must reproduce the archived `v7d_10split_randinit_results.jsonl` OPERA RMSEs
split by split.

The superseded partial output of the first sweep attempt is kept as
`hpo_tree_corr3_900_results.STALE_wrongsplit0.jsonl` and is not used.

`select_final_recipe.py` now reports this check as a discrimination test with
two numbers instead of a single pass/fail tolerance. The *reproducibility
scale* is how far a re-run of the identical configuration on the correct
checkpoints lands from the archived value, in OPERA RMSE, over the
split/variant pairs that have been compared so far. The *wrong-checkpoint
contrast* is how far the same sweep lands when it is pointed at the
superseded 3,000-step checkpoint (4.5e-02); it is a fixed property of the
two checkpoints and does not depend on how much of the campaign has
finished. The ratio of the two is roughly an order of magnitude, i.e. the
checkpoint-provenance error shifts the result far more than the run-to-run
noise of the pipeline, which is why the corrected list is the right one.

Both numbers are recomputed on every run of `select_final_recipe.py` and the
current values are printed in its `equivalence_corr3_900` line and stored
in `finalminimax_summary.json`; the reproducibility scale grows with the
number of compared pairs, so quote the value from the final summary rather
than from this file.

The reproducibility scale is NOT the resolution limit below which a paired
difference between two cells cannot be interpreted. It measures how much the
*tree fit* moves when it is repeated on the *same* descriptors, so it is a
property of the regressor alone. Two cells that were trained separately also
differ through the training run itself, and that spread is an order of
magnitude larger (about +0.02 mean OPERA RMSE for a kappa = 4 re-run; see
the correlation-order extension below). For comparing two trained cells the
resolution limit is therefore the retraining drift, not the reproducibility
scale; the reproducibility scale only bounds the checkpoint-provenance
comparison it was computed for.

## Hardware of the physical-weight continuation

The nine-physical-weight arm of splits 0-6 was trained on an NVIDIA V100
(32 GB). Because the V100G32 nodes of this cluster were occupied by
long-running jobs, splits 7-9 were continued on the cluster's only RTX 4090
(48 GB), which is the same device the paired baseline recipe was trained on.
The arm therefore mixes two GPU models across the ten splits while the
baseline is homogeneous. This is stated in the Supporting Information, and the
per-split differences are reported so that a hardware contribution cannot be
separated from a genuine one.

## Comparison with the archived cells

The same downstream regressor (XGB, 2,400 trees, lr 0.01, depth 7, 0.8/0.8) is
used for every cell of the factorial:

| cell | source |
|---|---|
| corr=3, 900 steps | new sweep on the archived checkpoints (`ckpt_corr3_900.txt`) |
| corr=3, 3,000 steps | `../hpo_tree_r2_results.jsonl` |
| corr=4, 900 steps | new sweep on the new checkpoints (`ckpt_corr4_900.txt`) |
| corr=4, 3,000 steps | `../hpo_tree_joint_results.jsonl` (the reported recipe) |

The sweep script `tree_sweep_finalminimax.py` was written for this directory
and differs from the archived `hpo_tree_sweep.py` only in how the checkpoints
are located (explicit list plus metadata inspection inside the checkpoint blob
instead of a filename pattern) and in `torch.load(weights_only=False)` /
print formatting. The descriptor extraction, the tree configurations and the
record format are identical, so the archived cells need not be re-run.

`collect_finalminimax.py` is kept only as a thin wrapper around
`select_final_recipe.py`, which is the single place where the final recipe,
the pairing baselines and the physical-weight statistics are computed.

## Completion of the physical-weight experiment (2026-12-08)

Job 8416 trained splits 7-9 to completion: `phys9_results.jsonl` now holds
ten successful records (splits 0-9, no error records). The job itself exited
with a non-zero status because the post-processing summariser at the end of
`phys9_10split.py` raised `KeyError: 'opera'`. The training and the archived
records were complete before that point, so the failure was in the summary
printer only.

Cause: the paired baseline is read from `hpo_tree_joint_results.jsonl`, where
every record stores OPERA flat (`opera_rmse`) and SAMPL nested
(`sampl.SAMPL6.rmse`). The paired t-test block of `phys9_10split.py` indexed
the baseline as `r["opera"]["xgb"]["rmse"]`, i.e. the nested spelling used
by the physical-weight records, and therefore failed on the first common
split. The per-split print loop was unaffected because it already used the
`_base_opera()` accessor, which accepts both spellings.

Fix applied to `phys9_10split.py` in this directory:

* the baseline OPERA value is read through `_base_opera()` in the paired test
  as well, and a new `_base_sampl()` accessor does the same for
  SAMPL6/SAMPL9;
* a split is dropped from a paired test only when its baseline value is
  genuinely absent, and a test with fewer than three paired splits is
  reported as skipped instead of raising;
* `--summarize-only` recomputes the summary from an existing results file
  without building the context or training, so the summary can be regenerated
  without repeating the five-hour run.

The pre-fix file is kept as `phys9_10split.py.orig_before_summary_fix`.

The authoritative summary is still `select_final_recipe.py`, which reads the
baseline with the flat `opera_rmse` key and is therefore unaffected. It
additionally reports the paired statistics of the original seven splits next
to the full ten-split ones (`phys9.subset_first7` in
`finalminimax_summary.json`), with a per-dataset qualitative label, so that
the manuscript compares the two groups from the archive instead of from a
written claim.

Ten-split result of the nine-physical-weight arm, paired against the
selected recipe (kappa = 4, 3,000 steps, gated):

| dataset | mean change in RMSE | 95% CI | Wilcoxon p | outcome |
|---|---|---|---|---|
| OPERA | +0.0013 | -0.0051 to 0.0077 | 0.625 | unchanged |
| SAMPL6 | +0.0594 | 0.0273 to 0.0915 | 0.006 | worsened |
| SAMPL9 | +0.0159 | -0.0092 to 0.0410 | 0.232 | unchanged |

The original seven splits give the same three labels (unchanged, worsened,
unchanged), so the ten-split conclusion is not an artefact of the three added
splits. The manuscript states this outcome in both the main text and the
Supporting Information.


## Correlation-order extension: kappa = 5 and kappa = 6

The manuscript reports kappa = 4 with 3,000 pretraining steps as the final
recipe.  This section records an extension that trains the same protocol at
kappa = 5 and kappa = 6, to test whether the reported recipe is the best
available or merely the best of the four cells that were originally
screened.

The selection rule that chose the reported recipe was fixed before any cell
was inspected and covers the 2 x 2 factorial (kappa in {3, 4} x steps in
{900, 3000}) only.  The higher-correlation cells therefore never enter that
rule; they are reported here as a separate extension.

### What was actually extended

The archive contains a "kappa = 5" screen, but its "k = 5" is the number of
conformer samples per molecule, not the correlation order: the correlation in
that run's checkpoint blobs is 3.  No run in the archive ever trained a
correlation order above 4.  The extension trains kappa = 5 and kappa = 6 for
the first time, with every other element of the protocol unchanged:

| element | value |
|---|---|
| pretraining steps | 3,000 |
| batch size | 32 |
| conformer samples per molecule | 3 |
| atom budget | 272 |
| readouts trained | norm, gated, attention |
| weight-init seed | split seed + 1 |

The atom budget is the binding constraint on the body order.  With b_0 = 1
and b_{t+1} = kappa * b_t + 1 over four interaction layers, the body order
grows as 121 (kappa = 3), 341 (kappa = 4), 781 (kappa = 5) and 1,555
(kappa = 6).  Every generation of the model was nevertheless trained with
the same 272-atom budget, so the extension changes the correlation order and
nothing else.  A 30-step probe on all three cards confirmed this: 6.8 GB of
device memory and 2.9 s/step at kappa = 4 against 3.1 s/step at kappa = 5.

### The yardstick: how much does the pipeline move when nothing changes

A difference between two cells only means something if it is larger than the
difference the pipeline produces when the same recipe is trained again.  The
extension therefore re-runs the reported recipe (kappa = 4, 3,000 steps) from
scratch, with the same seeds, and measures the difference between the two
runs.  That difference is the yardstick, and it is measured with the same
regressor (XGB, 2,400 trees, lr 0.01, depth 7, subsample/colsample 0.8) and
the same gated readout as the comparison it judges.

Two independent estimates of that drift exist:

* a retrain of kappa = 4 with the same seeds, of which the five
  protocol-identical splits give a mean OPERA RMSE shift of +0.0248
  (SD 0.0253, largest single-split shift 0.0619) and a mean SAMPL6 shift of
  +0.051, and
* two archived reproductions of the kappa = 4 recipe in a different software
  environment, which over the two splits they cover give mean OPERA RMSE
  shifts of +0.0176 and +0.0059 and mean SAMPL6 shifts of +0.051 and +0.071.
  These reproductions cover only two splits, so they corroborate the order of
  magnitude rather than the spread.

Both therefore put a kappa = 4 re-run at roughly +0.02 OPERA RMSE, with the
SAMPL6 shift of the same order as well.  The 6.25e-03 "reproducibility
scale" quoted elsewhere in this file is a different and much smaller
quantity: it is the spread of the *tree fit* on the *same* descriptors, not
the spread of the *training* run.  It therefore cannot serve as the
resolution limit for comparing two trained cells, and the kappa extension
uses the retraining drift instead.

The archived kappa = 4 cell was trained in October 2026 and its job logs
are no longer on the cluster, so it cannot be checked for molecules dropped
for lack of memory; it was trained on a 48 GB RTX 4090, where no drop was
observed for any later run of the same recipe, so the archived cell is
treated as protocol-identical.  The same question cannot be asked of the
archived kappa = 3 cells, which are used only through the selection rule
that was fixed before any cell was inspected.

A difference counts as an improvement only if it is both significant
(Wilcoxon p < 0.05 on the paired per-split differences) and larger in
magnitude than that drift.

### Molecules dropped for lack of GPU memory

The training driver retries a failing micro-batch in half and, when a single
molecule still does not fit on the device, drops it from that step and prints
a warning.  How many molecules fit therefore depends on the card the run
landed on, and a run on a smaller card is not protocol-identical to a run on
a larger one even with the same split, seed, atom budget and step count.
The warning is not counted in the result records, so the drops were counted
afterwards from the job logs by `collect_oom_drops.py`.

The counts are large enough to matter: on the 10 GB RTX 3080 the reference
re-run lost 563, 967, 880, 902 and 245 molecules in splits 5 to 9, against
4, 10, 5, 5 and 1 in splits 0-4 (on a 16 GB V100-SXM2) and zero in every
split of the kappa = 5 and kappa = 6 runs.  The reference re-run lost 3582
molecules in total; a split counts as protocol-identical only when it lost
at most 30 molecules over the 3,000 pretraining steps, so the five splits
of the 10 GB card are the ones that are excluded.  The card sizes were
measured with nvidia-smi on every node of the cluster and are archived in
`gpu_inventory.json`.  The kappa = 4 re-run is therefore reported
over the protocol-identical splits only, and the drift used as the yardstick
is measured there too.  The kappa = 5 and kappa = 6 runs lost no molecules at
all, so their comparison against the archived kappa = 4 cell is unaffected.

### How the kappa = 5 and kappa = 6 cells were measured

Both cells are measured with the same regressors, the same readouts and the
same ten splits, so all three cells (the archived kappa = 4, kappa = 5 and
kappa = 6) are compared with one ruler.  The sweep itself is inference-only,
so the card it runs on does not change a model's numbers; the card does
matter for the training, and that is accounted for above.

The kappa = 5 sweep was run in two halves on two cards, splits 0-4 on a V100
and splits 4-9 on the RTX 4090.  Split 4 is deliberately measured on both
cards, so the difference between the two measurements of the same split is
the contribution of the card to the sweep numbers, measured rather than
assumed.  The halves are written to separate files and merged afterwards by
`merge_c5.py`, which validates every record before use and refuses a file
that does not carry the per-molecule prediction arrays.  The merge and its
provenance file are written to `hpo_tree_corr5_3000_merge_provenance.json`.

The kappa = 4 re-run is swept over splits 0-4 only, because splits 5-9 of
that re-run are not protocol-identical to the archived cell (see below).

### Results of the correlation-order extension

Both higher-correlation cells were trained over the full ten splits and
swept with the same regressors and the same gated readout as the archived
kappa = 4 cell, so all three cells are compared with one ruler.  The
independent recomputation in verify_kappa5.py reads the raw sweep records
only and reproduces every number below.

Paired differences against the archived kappa = 4 / 3,000-step cell,
per split, xgb_l2n2400 + pretrained/gated (n = 10):

| cell | metric | mean difference | Wilcoxon p | drift band | beyond drift | call |
|---|---|---|---|---|---|---|
| kappa = 5 | OPERA RMSE | +0.0195 | 0.322 | 0.0256 | no | not separated |
| kappa = 5 | SAMPL6 RMSE | +0.0098 | 0.375 | 0.0885 | no | not separated |
| kappa = 5 | SAMPL9 RMSE | +0.0250 | 0.232 | 0.0626 | no | not separated |
| kappa = 6 | OPERA RMSE | +0.0249 | 0.064 | 0.0256 | no | not separated |
| kappa = 6 | SAMPL6 RMSE | -0.0129 | 0.770 | 0.0885 | no | not separated |
| kappa = 6 | SAMPL9 RMSE | +0.0153 | 0.375 | 0.0626 | no | not separated |

The drift band is the mean absolute shift of the kappa = 4 re-run against
the archived kappa = 4 cell, measured with the same regressor and readout
over the five protocol-identical splits: OPERA 0.0256 (mean +0.0254, SD
0.0269, largest single-split shift 0.0653), SAMPL6 0.0885 (mean +0.0116,
SD 0.1155), SAMPL9 0.0626 (mean +0.0136, SD 0.0790).

Neither cell is separated from kappa = 4 on any of the three metrics: no
difference reaches p < 0.05, and no difference exceeds the retraining
drift.  Where a point estimate is negative it is by less than the drift, so
it is not evidence of an improvement.  The conclusion is that raising the
correlation order above 4 does not improve the recipe, and that the
reported kappa = 4 / 3,000-step recipe is not merely the best of the four
originally screened cells.

The ensembles are reported separately because they are a different
quantity.  Over the same ten splits:

| cell | SAMPL6 ensemble RMSE | SAMPL9 ensemble RMSE |
|---|---|---|
| archived kappa = 4 | 0.2788 | 0.8969 |
| kappa = 5 | 0.2704 | 0.9205 |
| kappa = 6 | 0.2519 | 0.9094 |

The kappa = 6 ensemble is the lowest SAMPL6 value in the campaign, below
the archived kappa = 4 ensemble.  This is a property of the averaged
ensemble and not of the individual models: the per-split kappa = 6 errors
are not lower than the kappa = 4 errors on any split on average, so the
lower ensemble error reflects reduced spread between the ten models rather
than better single models.  Restricting the comparison to the five
protocol-identical splits (where the kappa = 4 re-run gives the ensemble
drift directly) the kappa = 6 ensemble difference is -0.0282 against an
ensemble drift of -0.0037, so it is larger than the drift; a paired
molecule-level bootstrap (5,000 resamples) puts the difference at -0.0282
with a 95% interval of [-0.0692, +0.0273], which still includes zero.
The kappa = 6 ensemble is therefore an interesting observation rather than
a demonstrated improvement, and it is not used to change any reported
selection.

The kappa = 5 sweep was measured on two cards.  Split 4 was measured on
both, and the largest difference between the two measurements of the same
split is 0.0011 in OPERA RMSE and 0.0221 in SAMPL6 RMSE, against per-split
drifts of 0.065 and 0.192.  The card contributes less than the retraining
drift, so the mixed-card cell does not affect the comparison.
