#!/bin/bash
#############################
#SBATCH -J opt3d_v2_eval
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G32:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -o /home/share/zhouych/macemol/logp/opt3d/hpo_v2_eval-%j.sout
#SBATCH -e /home/share/zhouych/macemol/logp/opt3d/hpo_v2_eval-%j.serr
#############################

# 依赖全部 HPO 分片完成后：合并结果 + 对 v2 检查点做 SAMPL6/9 评测。
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

PY=/home/share/software/miniconda3/bin/python3
ROOT=/home/share/zhouych/macemol/logp/opt3d
cd "$ROOT"

$PY -u merge_hpo_v2.py
$PY -u eval_sampl.py --prefix v2_ \
    --results sampl_eval_v2_arms.jsonl \
    --summary sampl_eval_v2_arms_summary.csv \
    --hpo-results hpo_v2_results.jsonl \
    --baseline-file ""

echo "[$(date)] v2 merge + SAMPL eval finished"
