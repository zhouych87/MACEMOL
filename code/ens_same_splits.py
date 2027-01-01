"""Ensemble comparison restricted to the same split set, so that the
kappa=4 drift in the ensemble is measured on the same splits as the
kappa=5 / kappa=6 ensembles.
"""
import os
import json, math, statistics as st, csv
from pathlib import Path

DATA_DIR = Path(os.environ.get('MACEMOL_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data')))
base = Path(os.environ.get('MACEMOL_RESULTS_ROOT', str(DATA_DIR / 'results')))
TREE, READ = 'xgb_l2n2400', 'pretrained/gated'

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def by_split(recs):
    return {r['split_seed']: r for r in recs
            if r['tree'] == TREE and r['variant'] == READ}

def truth(name):
    rows = list(csv.DictReader(open(DATA_DIR / (name + '_molecules.csv'))))
    key = 'log_P' if 'log_P' in rows[0] else list(rows[0].keys())[2]
    return [float(r[key]) for r in rows]

def ens(m, ds, y, splits):
    preds = [m[s]['sampl'][ds]['pred'] for s in splits]
    n = len(preds)
    mean_pred = [sum(p[i] for p in preds) / n for i in range(len(y))]
    err = [mean_pred[i] - y[i] for i in range(len(y))]
    ss_res = sum(e * e for e in err)
    mean_y = sum(y) / len(y)
    ss_tot = sum((v - mean_y) ** 2 for v in y)
    return math.sqrt(ss_res / len(err)), 1 - ss_res / ss_tot

cells = {
    'archived_corr4': base / 'hpo_tree_joint_results.jsonl',
    'corr4ref': base / 'finalminimax' / 'hpo_tree_corr4ref_3000_results.jsonl',
    'corr5': base / 'finalminimax' / 'hpo_tree_corr5_3000_results.jsonl',
    'corr6': base / 'finalminimax' / 'hpo_tree_corr6_3000_results.jsonl',
}
maps = {k: by_split(load(v)) for k, v in cells.items()}
for k, m in maps.items():
    print(k, 'splits', sorted(m))

DRIFT = [0, 1, 2, 3, 4]
ALL = list(range(10))
for ds in ('SAMPL6', 'SAMPL9'):
    y = truth(ds)
    print()
    print('=== ensemble %s on the SAME ten splits (all cells) ===' % ds)
    for k in ('archived_corr4', 'corr5', 'corr6'):
        rm, r2 = ens(maps[k], ds, y, ALL)
        print('  %-16s RMSE=%.4f R2=%.4f' % (k, rm, r2))
    print('  -- same five protocol-identical splits only (drift reference set) --')
    for k in ('archived_corr4', 'corr4ref', 'corr5', 'corr6'):
        rm, r2 = ens(maps[k], ds, y, DRIFT)
        print('  %-16s RMSE=%.4f R2=%.4f' % (k, rm, r2))
    a = ens(maps['archived_corr4'], ds, y, DRIFT)[0]
    b = ens(maps['corr4ref'], ds, y, DRIFT)[0]
    print('  ensemble drift (corr4ref - archived) on splits 0-4: %+.4f' % (b - a))
    for k in ('corr5', 'corr6'):
        c = ens(maps[k], ds, y, DRIFT)[0]
        print('  %s - archived on splits 0-4: %+.4f   (drift band %+.4f)'
              % (k, c - a, b - a))
