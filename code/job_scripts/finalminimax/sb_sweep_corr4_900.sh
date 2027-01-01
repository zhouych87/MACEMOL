#!/bin/bash
#############################################
#SBATCH -J fm_sweep_c4_900
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX3090:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --time=12:00:00

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### Tree/readout sweep on the new corr=4 / 900-step checkpoints #####
##### Paired against hpo_tree_joint_results.jsonl (corr=4 / 3000 steps) #####
##### Slurm job 8417.  Requested as gpu:RTX4090, re-queued by the admin to  #####
##### gpu:RTX3090 with 12 CPUs / 12 h and chained with --dependency=afterok:8414 #####
##### (the sweep needs the trained checkpoints of job 8414); the header below  #####
##### matches what the scheduler actually ran.                             #####
#####                                                                      #####
##### The checkpoint list is NOT built with a plain ls.  The corr=3 / 900-step  #####
##### list was first built by calendar date and silently mixed one 3000-step  #####
##### model into it, which moved the mean of a whole cell of the factorial.   #####
##### make_ckpt_list_corr4_900.py opens every candidate, keeps only the      #####
##### corr=4 checkpoints written by job 8414 (mtime >= 1796630000, i.e. the    #####
##### start of that job), requires exactly one checkpoint per split 0-9, and  #####
##### aborts the job otherwise.  It also writes the provenance record.         #####
python -u make_ckpt_list_corr4_900.py --corr 4 --min-mtime 1796630000 \
    --out ckpt_corr4_900.txt --provenance ckpt_corr4_900_provenance.json

python -u tree_sweep_finalminimax.py --device cuda \
    --ckpt-list ckpt_corr4_900.txt --splits 0 1 2 3 4 5 6 7 8 9 \
    --corr 4 --steps 900 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results hpo_tree_corr4_900_results.jsonl

date
