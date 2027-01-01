#!/bin/bash
#SBATCH -J fm_summary_kappa
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --exclude=node19
#SBATCH --dependency=afterok:9121:9122

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

##### Re-run the authoritative summary once both sweeps are finished.  #####
##### It applies the pre-declared 2x2 selection rule (unchanged) and adds #####
##### the correlation-order extension and the drift-based verdict.        #####
python -u select_final_recipe.py

date
