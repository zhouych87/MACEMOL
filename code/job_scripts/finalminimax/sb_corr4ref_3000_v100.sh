#!/bin/bash
#############################################
#SBATCH -J fm_corr4ref_3000
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G16:1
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

##### Hardware-matched reference re-run of the reported kappa=4 / 3000-step #####
##### recipe, on the same GPU family as the kappa=5 and kappa=6 runs, so #####
##### that the correlation order is the only intended difference.        #####
python -u train_eval_v7d_10split.py --device cuda --backend e3nn \
    --steps 3000 --n-splits 10 --correlation 4 \
    --results v7d_corr4ref_3000_results.jsonl \
    --summary v7d_corr4ref_3000_summary.csv

date