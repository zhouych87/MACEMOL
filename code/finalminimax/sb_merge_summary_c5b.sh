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

hostname
date

source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso

cd /home/share/zhouych/macemol/logp/finalminimax

##### Step 1: merge the two kappa=5 halves into the canonical file.  ######
##### The merge validates every record and reports the overlap between the ##
##### halves, i.e. the same split measured on two cards.                  ##
python -u merge_c5.py \
    --work-dir /home/share/zhouych/macemol/logp/finalminimax \
    --first hpo_tree_corr5_3000_partA_results.jsonl \
    --second hpo_tree_corr5_3000_partB_results.jsonl \
    --canonical hpo_tree_corr5_3000_results.jsonl \
    --merged-out hpo_tree_corr5_3000_merged_results.jsonl \
    --prov-out hpo_tree_corr5_3000_merge_provenance.json \
    --raw-backup hpo_tree_corr5_3000_partA_raw.jsonl \
    --write-canonical --wait 600 --poll 60

##### Step 2: re-run the authoritative summary with the merged cell.  ######
##### The pre-declared 2x2 selection rule is untouched; only the         ##
##### correlation-order extension is added.                               ##
python -u select_final_recipe.py

date
