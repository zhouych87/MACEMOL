#!/bin/bash
#############################################
#SBATCH -J fm_sweep_c4_3000
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G16:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### Tree/readout sweep on the new corr=4 / 3000-step checkpoints #####
##### (the correlation-order extension; inference-only, so the GPU model #####
##### does not affect the numbers).                                     #####
##### The checkpoint list is built with make_ckpt_list_by_identity.py,   #####
##### which pins every entry to the full run identity via the md5 of      #####
##### config_key(cfg)|split|init|steps|k|corr.  The checkpoint blob does #####
##### NOT store the pretraining step count, so an identity that does not #####
##### match the file name would otherwise let a 900-step or 30-step      #####
##### checkpoint of the same correlation enter the list unnoticed.        #####
python -u make_ckpt_list_by_identity.py --dir . --corr 4 --steps 3000 \
    --out ckpt_corr4_3000.txt \
    --provenance ckpt_corr4_3000_provenance.json

python -u tree_sweep_finalminimax.py --device cuda \
    --ckpt-list ckpt_corr4_3000.txt --splits 0 1 2 3 4 5 6 7 8 9 \
    --corr 4 --steps 3000 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results hpo_tree_corr4_3000_results.jsonl

date