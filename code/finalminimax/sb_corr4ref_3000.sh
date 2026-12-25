#!/bin/bash
#############################################
#SBATCH -J fm_corr4_3000
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX3080:1
# node19 also advertises gpu:RTX3080:1 but its device handle is broken
# ("No devices were found", CUDA unknown error), so jobs sent there die
# before training starts; keep it out of the allocation.
#SBATCH --exclude=node19
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=40:00:00

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### correlation order 4, 3000 pretraining steps, ten splits #####
##### Same driver, protocol, split seeds, init seeds and atom budget as #####
##### the archived kappa=4 / 3000-step cell (v7d_corr4_results.jsonl), #####
##### so that the correlation order is the only difference.            #####
python -u train_eval_v7d_10split.py --device cuda --backend e3nn \
    --steps 3000 --n-splits 10 --correlation 4 \
    --results v7d_corr4ref_3000_results.jsonl \
    --summary v7d_corr4ref_3000_summary.csv

date