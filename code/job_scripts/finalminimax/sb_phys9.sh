#!/bin/bash
#############################################
#SBATCH -J fm_phys9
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

##### Complete the nine-physical-weight experiment from 7 to 10 splits #####
##### (splits 0-6 are already in phys9_results.jsonl, copied here) #####
##### Slurm job 8416.  Originally requested as gpu:V100G32, re-queued to the   #####
##### cluster's only RTX4090 (48 GB) and chained with --dependency=afterok:8414  #####
##### so that the training job releases the card first; the header below matches  #####
##### what the scheduler actually ran. #####
python -u phys9_10split.py --device cuda \
    --splits 7 8 9 \
    --results phys9_results.jsonl

date
