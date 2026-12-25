#!/bin/bash
#############################################
#SBATCH -J fm_corr4_900
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=30:00:00

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### Missing cell of the kappa x steps factorial: corr=4, 900 steps, 10 splits #####
##### Same protocol/splits/seeds as v7d_10split_randinit (corr=3, 900 steps) #####
##### Slurm job 8414.  Resources below match the submitted job exactly. #####
python -u train_eval_v7d_10split.py --device cuda --backend e3nn \
    --steps 900 --n-splits 10 --correlation 4 \
    --results v7d_corr4_900_results.jsonl \
    --summary v7d_corr4_900_summary.csv

date
