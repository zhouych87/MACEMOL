#!/bin/bash
# Assemble the finalminimax workspace: exact copies of the modules that produced
# the archived results, plus the data files, via symlinks.
set -e
cd /home/share/zhouych/macemol/logp/finalminimax

# modules (byte-identical copies of the archived ones)
for f in MACE_Mol.py train_logp.py train_logp_v3.py train_logp_v4.py \
         train_logp_v7c.py eval_v7c_sampl.py phys9_10split.py; do
    cp -p ../$f .
done

# data (symlinks, read-only use)
for f in opera.csv conformers_opera_k3.npz SAMPL6_molecules.csv \
         SAMPL9_molecules.csv hpo_tree_joint_results.jsonl; do
    ln -sf ../$f .
done

# results carried over from the archived run
cp -p ../phys9_results.jsonl .

mkdir -p ckpt_corr3_900 ckpt_corr4_900 models
ls -la
