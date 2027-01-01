#!/bin/bash
#############################
#SBATCH -J opt3d_v2_hpo
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G32:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH -o /home/share/zhouych/macemol/logp/opt3d/hpo_v2-%x-%j.sout
#SBATCH -e /home/share/zhouych/macemol/logp/opt3d/hpo_v2-%x-%j.serr
#############################

# libset_v3 权重下的 OPT3D HPO 分片作业。
# 通过 --export 传入 SHARD（结果文件后缀）与 ARMS_LIST（实验臂列表）。
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/share/software/miniconda3/bin/python3
ROOT=/home/share/zhouych/macemol/logp/opt3d
cd "$ROOT"

$PY -u run_hpo.py --device cuda --n-splits 10 --tag-prefix v2_ \
    --arms "$ARMS_LIST" \
    --results "hpo_v2_${SHARD}.jsonl" \
    --summary "hpo_v2_${SHARD}_summary.csv"

echo "[$(date)] shard ${SHARD} finished"
