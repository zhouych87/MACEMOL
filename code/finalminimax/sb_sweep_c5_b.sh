#!/bin/bash
#############################################
#SBATCH -J fm_sweep_c5_b
#SBATCH -p gpu
#SBATCH --gres=gpu:RTX4090:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --exclude=node19
#SBATCH --dependency=afterok:9122

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

##### kappa=5 / 3000-step tree sweep, splits 4-9, on the RTX 4090.  #######
##### Split 4 is measured here as well as in the V100 job, so the two      #
##### halves overlap on one split and the contribution of the card to the #
##### sweep numbers can be measured directly instead of assumed.          ##
python -u make_ckpt_list_by_identity.py --dir . --corr 5 --steps 3000 \
    --out ckpt_corr5_3000_partB.txt \
    --provenance ckpt_corr5_3000_partB_provenance.json

python -u tree_sweep_finalminimax.py --device cuda \
    --ckpt-list ckpt_corr5_3000_partB.txt --splits 4 5 6 7 8 9 \
    --corr 5 --steps 3000 \
    --trees xgb_l2n2400 xgb_lr02n1200 xgb_base \
    --results hpo_tree_corr5_3000_partB_results.jsonl

date
