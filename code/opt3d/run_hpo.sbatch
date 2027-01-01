#!/bin/bash
#############################
#SBATCH -J opt3d_hpo1
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G32:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH -o /home/share/zhouych/macemol/logp/opt3d/hpo_stage1-%j.sout
#SBATCH -e /home/share/zhouych/macemol/logp/opt3d/hpo_stage1-%j.serr
#############################

# 单轴超参数实验；每个实验臂均运行 OPERA 10 次划分。
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/share/software/miniconda3/bin/python3
ROOT=/home/share/zhouych/macemol/logp/opt3d
cd "$ROOT"

$PY -u run_hpo.py --device cuda --n-splits 10

echo "[$(date)] OPT3D HPO 单轴实验完成"
