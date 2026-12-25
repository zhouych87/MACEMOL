#!/bin/bash
#############################################
#SBATCH -J fm_sweep_c5_a
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G16:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --exclude=node19

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### kappa=5 / 3000-step tree sweep, splits 0-4, on a V100.  ##############
##### The checkpoint list is built by identity, so this job cannot pick ####
##### up a checkpoint of another correlation order or pretraining budget. #
##### Its output file is separate from the other half's, so the two jobs  ##
##### cannot interleave writes.                                            ##
python -u make_ckpt_list_by_identity.py --dir . --corr 5 --steps 3000 \
    --out ckpt_corr5_3000_partA.txt \
    --provenance ckpt_corr5_3000_partA_provenance.json

python -u tree_sweep_finalminimax.py --device cuda \
    --ckpt-list ckpt_corr5_3000_partA.txt --splits 0 1 2 3 4 \
    --corr 5 --steps 3000 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results hpo_tree_corr5_3000_partA_results.jsonl

date
