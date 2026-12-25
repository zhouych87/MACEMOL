#!/usr/bin/env bash
# ---------------------------------------------------------------------
# logP prediction with the MACE-like descriptor (GPU server)
#
# 1) Environment (once):
#      conda create -n mace python=3.11 -y && conda activate mace
#      pip install torch --index-url https://download.pytorch.org/whl/cu121
#      pip install -r requirements.txt
#    Optional GPU accelerations:
#      pip install cuequivariance-torch torch-cluster
#
# 2) Quick check (about a minute):
#      python train_logp_v3.py --limit 200 --steps 10
#
# 3) Full run:
#      bash run.sh
# ---------------------------------------------------------------------
set -euo pipefail

# Main experiment: correlation=3, 4 layers, 900 pretraining steps,
# 3 conformers per molecule. --device auto picks the GPU when present;
# add --backend cueq if cuequivariance-torch is installed.
python -u train_logp_v3.py \
    --device cuda \
    --backend e3nn \
    --steps 900 \
    --batch 32 \
    --layers 4 \
    --conformers 3 \
    --atom-budget 2500

# Baseline for comparison (default descriptor, random weights):
# python -u train_logp.py --device auto

# v2 experiment (single conformer, 3 layers):
# python -u train_logp_v2.py --device auto --steps 250
