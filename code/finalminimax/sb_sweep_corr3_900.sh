#!/bin/bash
#############################################
#SBATCH -J fm_sweep_c3_900
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX3080:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --time=12:00:00

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### Tree/readout sweep on the archived corr=3 / 900-step checkpoints #####
##### (v7d_10split_randinit run, 11 Oct) so that the campaign configuration #####
##### is evaluated with exactly the same regressor as the final recipe.     #####
##### The checkpoint list is rebuilt by make_ckpt_list_fixed.py, which ties  #####
##### every checkpoint to the archived run that produced it; the earlier      #####
##### calendar-date grouping had mixed in one 3000-step checkpoint.          #####
python -u tree_sweep_finalminimax.py --device cuda \
    --ckpt-list ckpt_corr3_900.txt --splits 0 1 2 3 4 5 6 7 8 9 \
    --corr 3 --steps 900 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results hpo_tree_corr3_900_results.jsonl

date
