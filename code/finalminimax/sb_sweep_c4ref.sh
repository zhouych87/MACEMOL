#!/bin/bash
#############################################
#SBATCH -J fm_sweep_c4ref
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=node19

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### Tree/readout sweep on the kappa=4 / 3000-step REFERENCE re-run  #####
##### This is the hardware-matched kappa=4 re-run.  It is used only to  #####
##### measure how far the pipeline reproduces itself (retraining drift),#####
##### never as a candidate recipe.                                     #####
##### Splits 5-9 are excluded on purpose: the re-run of splits 5-7 ran  #####
##### on an RTX 3080 and silently dropped oversized molecules (563 /  #####
##### 967 / 310 drops), so those splits are not protocol-identical to   #####
##### the archived cell; splits 8-9 run on the same card and are        #####
##### excluded for the same reason.  Splits 0-4 lost 4/10/5/5/1         #####
##### molecules (<1% of the 3000 training steps) and are protocol-     #####
##### identical.                                                       #####
##### The command line is identical to the kappa=5 and kappa=6 sweeps,  #####
##### so all three cells are measured with the same ruler.              #####
python -u make_ckpt_list_by_identity.py --dir . --corr 4 --steps 3000 \
    --expect-splits 0 1 2 3 4 5 6 \
    --out ckpt_corr4ref_3000.txt \
    --provenance ckpt_corr4ref_3000_provenance.json

python -u tree_sweep_finalminimax.py --device cuda \
    --ckpt-list ckpt_corr4ref_3000.txt --splits 0 1 2 3 4 \
    --corr 4 --steps 3000 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results hpo_tree_corr4ref_3000_results.jsonl

date
