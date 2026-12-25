#!/bin/bash
#############################################
#SBATCH -J fm_merge_summary_c5
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=node19
#SBATCH --dependency=afterok:9121:9122:9124

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

##### Step 1: merge the two kappa=5 sweep files.  The homogeneous file ######
##### wins; the mixed fallback is used only if job 9121 did not finish.  ####
##### The merge also cross-checks the two cards on the overlapping splits. ##
python -u merge_c5.py --wait 1800 --poll 60 --stop-job 9121

##### Step 2: re-run the authoritative summary with the merged kappa=5 cell. #
##### The selection rule is untouched; only the extension is added.        #
python -u select_final_recipe.py

date
