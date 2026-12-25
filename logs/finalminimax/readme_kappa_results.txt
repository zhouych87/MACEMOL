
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
