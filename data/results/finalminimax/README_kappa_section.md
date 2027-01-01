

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

* a full retrain of kappa = 4 (10 splits), which reproduces the pipeline's
  own spread, and
* an archived reproduction of the kappa = 4 recipe, which reproduces it
  inside a different software environment.

Both land in the same place: a kappa = 4 re-run moves the mean OPERA RMSE by
about +0.02 (SD 0.03, largest single-split shift 0.06).  The 6.25e-03
"reproducibility scale" quoted elsewhere in this file is a different and much
smaller quantity: it is the spread of the *tree fit* on the *same*
descriptors, not the spread of the *training* run.  It therefore cannot serve
as the resolution limit for comparing two trained cells, and the kappa
extension uses the retraining drift instead.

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
