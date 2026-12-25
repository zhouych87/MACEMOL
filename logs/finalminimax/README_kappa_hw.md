
### Hardware of the extension

The extension cells and the kappa = 4 re-run were not all trained on the
same card, and the sweep is inference-only, so the card matters for the
training and not for the measurement:

| cell | training card | splits |
|---|---|---|
| archived kappa = 4, 3,000 steps | RTX 4090 (48 GB) | 0-9 |
| kappa = 4 re-run (reference) | V100-SXM2-16 GB (0-4), RTX 3080 (10 GB) (5-9) | 0-9, of which 0-4 are protocol-identical |
| kappa = 5, 3,000 steps | V100-PCIE-32 GB (0-3), RTX 3090 (24 GB) (4-9) | 0-9 |
| kappa = 6, 3,000 steps | V100-SXM2-32 GB | 0-9 |

The kappa = 4 re-run therefore measures the total shift caused by training
the identical recipe again on another card, which is exactly the yardstick
the new cells have to clear, because they were trained on other cards too.
