# Slurm job to script map

`logs/finalminimax/slurm-*.out` are the raw standard outputs of the GPU jobs. The job-to-script
correspondence was established in two independent ways: (a) the job table in
`logs/finalminimax/README.md`; (b) the intersection between the checkpoint file names and output file
names mentioned inside each log and the checkpoint manifests. The table below is **measured from the
log contents**; a few jobs are failed or cancelled submissions and are marked as such.

| Job | Nature | Evidence |
|---|---|---|
| 8414 | kappa=4 / 900 steps, ten-split backbone training | job table in the README; the log writes `v7d_corr4_900_summary.csv` |
| 8415 | descriptor-extraction trial run, subsequently cancelled | the last line of the log reads `JOB 8415 ON node21 CANCELLED` |
| 8417 | tree/readout sweep on the kappa=4 / 900-step checkpoints | job table in the README; the checkpoints extracted in the log are the same ones as in `ckpt_corr4_900.txt` |
| 8479 | tree/readout sweep on the archived kappa=3 / 900-step checkpoints | job table in the README; the checkpoints extracted in the log belong to the archived corr=3 set |
| 8680 | correlation order 4 memory probe | the log writes `probe_corr4_summary.csv` |
| 8681 | correlation order 5 memory probe | the log writes `probe_corr5_summary.csv` |
| 8682 | correlation order 6 memory probe | the log writes `probe_corr6_summary.csv` |
| 8683 | kappa=5 / 3000-step backbone training (part of the splits) | the checkpoints written by the log intersect `ckpt_corr5_3000*.txt` in 4 entries |
| 8684 | kappa=6 / 3000-step backbone training | the log writes `v7d_corr6_3000_summary.csv`; all 10 of its checkpoints match `ckpt_corr6_3000.txt` |
| 8685 | GPU allocation failure | the log reads `No devices were found` / `cuda_available = False` |
| 8686 | backbone training of the protocol-identical kappa=4 re-run (the drift yardstick) | the checkpoints written by the log intersect `ckpt_corr4ref_3000.txt` in 5 entries |
| 8952 | failed at submission | `error: unrecognized arguments: --splits 4 5 6 7 8 9` |
| 8953 | failed at submission | `error: unrecognized arguments: --splits 5 6 7 8 9` |
| 8954 | kappa=5 backbone continuation (from split 4/9) | the log writes `v7d_corr5_3000_results.jsonl` |
| 8955 | kappa=4 reference re-run continuation | the log writes `v7d_corr4ref_3000_results.jsonl` |
| 8956 | completion of the kappa=5 backbone training | the log writes `v7d_corr5_3000_results.jsonl` and `_summary.csv` |
| 8957 | completion of the kappa=4 reference re-run | the log writes `v7d_corr4ref_3000_results.jsonl` and `_summary.csv` |
| 9041 | node GPU unavailable | the log reads `No devices were found` |
| 9042 | kappa=6 tree/readout sweep | the log writes `ckpt_corr6_3000.txt` (10 entries) and rejects checkpoints of a different correlation order |
| 9121 | kappa=5 tree/readout sweep | the log writes `ckpt_corr5_3000.txt` (10 entries) |
| 9122 | tree/readout sweep of the kappa=4 reference re-run | the log writes `ckpt_corr4ref_3000.txt` (7 entries) |
| 9126 | kappa=5 tree/readout sweep (part A) | the log writes `ckpt_corr5_3000_partA.txt` (10 entries) |
| 9127 | kappa=5 tree/readout sweep (part B) | the log writes `ckpt_corr5_3000_partB.txt` (10 entries) |
| 9128 | merge and summary of the two kappa=5 sweep parts | the log writes `hpo_tree_corr5_3000_merged_results.jsonl` |

> Note: jobs 8683 and 8686 record the checkpoint file names written during their own execution, so their
> intersection with the final manifests is partial. The complete lists for the relevant cells are the
> `ckpt_corr5_3000.txt` and `ckpt_corr4ref_3000.txt` files together with their provenance files.

> Jobs 8416 and 8485 belong to the phys9 physical-weight comparator experiment and are **not
> published with this repository**, in keeping with the agreement to ship the core experiments only.
> Their original logs remain on the compute node at
> `node18:/home/share/zhouych/macemol/logp/finalminimax/`.
