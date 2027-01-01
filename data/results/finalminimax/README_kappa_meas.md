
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
