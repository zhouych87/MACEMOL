# -*- coding: utf-8 -*-
"""Export the new supplementary data files for the v18 tables.

  S16_kappa_steps_factorial.csv  -- per-split records of the four
     (kappa x pretraining-steps) cells under the final regressor and the
     gated readout, plus the three readout variants per cell.
  S17_phys9_10split.csv          -- per-split records of the nine
     atom-wise physical-weight experiment, paired with the selected recipe.
"""
import csv
import json
import statistics as st
from pathlib import Path

import os
DATA_DIR = Path(os.environ.get('MACEMOL_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data')))
RESULTS_ROOT = Path(os.environ.get('MACEMOL_RESULTS_ROOT', str(DATA_DIR / 'results')))
HERE = Path(os.environ.get('MACEMOL_RESULTS_DIR', str(RESULTS_ROOT / 'finalminimax')))
SRC = RESULTS_ROOT
OUT = Path(os.environ.get('MACEMOL_EXPORT_DIR', str(DATA_DIR / 'supplementary_csv')))
OUT.mkdir(parents=True, exist_ok=True)

CELL_FILES = {
    'corr3_steps900': HERE / 'hpo_tree_corr3_900_results.jsonl',
    'corr3_steps3000': SRC / 'hpo_tree_r2_results.jsonl',
    'corr4_steps900': HERE / 'hpo_tree_corr4_900_results.jsonl',
    'corr4_steps3000': SRC / 'hpo_tree_joint_results.jsonl',
}
TREE = 'xgb_l2n2400'
VARIANTS = ('pretrained/gated', 'pretrained/all-concat', 'pretrained/norm+att')


def load(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    summary = json.loads((HERE / 'finalminimax_summary.json').read_text(encoding='utf-8'))
    chosen = summary['selection']['chosen'] if summary.get('selection') else 'corr4_steps3000'

    # ---------------- S16: the factorial -------------------------------
    rows = []
    for cell, path in CELL_FILES.items():
        for r in load(path):
            if r['tree'] != TREE:
                continue
            rows.append({
                'cell': cell,
                'kappa': summary['cells'][cell]['kappa'],
                'pretraining_steps': summary['cells'][cell]['pretraining_steps'],
                'readout': r['variant'],
                'split_seed': r['split_seed'],
                'opera_rmse': format(r['opera_rmse'], '.6f'),
                'opera_r2': format(r['opera_r2'], '.6f'),
                'sampl6_rmse': format(r['sampl']['SAMPL6']['rmse'], '.6f'),
                'sampl6_r2': format(r['sampl']['SAMPL6']['r2'], '.6f'),
                'sampl9_rmse': format(r['sampl']['SAMPL9']['rmse'], '.6f'),
                'sampl9_r2': format(r['sampl']['SAMPL9']['r2'], '.6f'),
                'source_file': Path(path).name,
            })
    f16 = OUT / 'S16_kappa_steps_factorial.csv'
    if rows:
        with open(f16, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print('wrote', f16, len(rows), 'rows')

    # ---------------- S17: the physical-weight experiment ---------------
    phys9 = load(HERE / 'phys9_results.jsonl')
    base = {}
    for r in load(CELL_FILES[chosen]):
        if r['tree'] == TREE and r['variant'] == 'pretrained/gated':
            base[r['split_seed']] = r
    rows17 = []
    for r in sorted(phys9, key=lambda x: x['split_seed']):
        if 'error' in r:
            continue
        s = r['split_seed']
        b = base.get(s)
        row = {
            'split_seed': s,
            'phys9_opera_rmse': format(r['opera']['xgb']['rmse'], '.6f'),
            'phys9_sampl6_rmse': format(r['sampl']['SAMPL6']['rmse'], '.6f'),
            'phys9_sampl9_rmse': format(r['sampl']['SAMPL9']['rmse'], '.6f'),
            'baseline_cell': chosen,
        }
        if b is not None:
            row['baseline_opera_rmse'] = format(b['opera_rmse'], '.6f')
            row['baseline_sampl6_rmse'] = format(b['sampl']['SAMPL6']['rmse'], '.6f')
            row['baseline_sampl9_rmse'] = format(b['sampl']['SAMPL9']['rmse'], '.6f')
            row['delta_opera'] = format(r['opera']['xgb']['rmse'] - b['opera_rmse'], '.6f')
            row['delta_sampl6'] = format(r['sampl']['SAMPL6']['rmse'] - b['sampl']['SAMPL6']['rmse'], '.6f')
            row['delta_sampl9'] = format(r['sampl']['SAMPL9']['rmse'] - b['sampl']['SAMPL9']['rmse'], '.6f')
        rows17.append(row)
    f17 = OUT / 'S17_phys9_10split.csv'
    if rows17:
        with open(f17, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows17[0]))
            w.writeheader()
            w.writerows(rows17)
        print('wrote', f17, len(rows17), 'rows')


if __name__ == '__main__':
    main()
