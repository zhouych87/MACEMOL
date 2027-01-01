#!/bin/bash
#############################
#SBATCH -J opt3d_logp
#SBATCH -p gpu
#SBATCH --gres=gpu:V100G32:1
#SBATCH --qos=normal
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH -o /home/share/zhouych/macemol/logp/opt3d/opt3d-%j.sout
#SBATCH -e /home/share/zhouych/macemol/logp/opt3d/opt3d-%j.serr
#############################

# V100G32、24 CPU、不设置时间限制；断点续跑已完成的划分。
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/home/share/software/miniconda3/bin/python3
ROOT=/home/share/zhouych/macemol/logp/opt3d
cd "$ROOT"

$PY -u train_eval.py --device cuda --workers 24 --n-splits 10

echo "[$(date)] OPT3D OPERA + SAMPL6/9 完成"
