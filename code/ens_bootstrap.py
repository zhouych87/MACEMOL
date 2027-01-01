"""Paired bootstrap over molecules for the ensemble RMSE difference
(kappa=6 or kappa=5 minus the archived kappa=4 ensemble), on the ten
splits and on the five protocol-identical drift splits separately.

The bootstrap resamples molecules, not splits, so it answers: given these
fixed model sets, is the molecule-level RMSE difference larger than zero?
It does not replace the split-level retraining-drift band, which is the
pre-declared criterion; it is reported alongside it.
"""
import os
import json, math, csv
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

def mean_pred(m, ds, splits):
    preds = [m[s]['sampl'][ds]['pred'] for s in splits]
    n = len(preds)
    return [sum(p[i] for p in preds) / n for i in range(len(preds[0]))]

def rmse(pred, y):
    return math.sqrt(sum((pred[i] - y[i]) ** 2 for i in range(len(y))) / len(y))

cells = {
    'archived_corr4': base / 'hpo_tree_joint_results.jsonl',
    'corr4ref': base / 'finalminimax' / 'hpo_tree_corr4ref_3000_results.jsonl',
    'corr5': base / 'finalminimax' / 'hpo_tree_corr5_3000_results.jsonl',
    'corr6': base / 'finalminimax' / 'hpo_tree_corr6_3000_results.jsonl',
}
maps = {k: by_split(load(v)) for k, v in cells.items()}

rng = __import__('random').Random(12345)
B = 5000

for ds in ('SAMPL6', 'SAMPL9'):
    y = truth(ds)
    n = len(y)
    print()
    print('=== %s ensemble, paired molecule bootstrap (%d resamples) ===' % (ds, B))
    for splits, label in ((list(range(10)), 'ten splits'), ([0, 1, 2, 3, 4], 'five drift splits')):
        pa = mean_pred(maps['archived_corr4'], ds, splits)
        pr = mean_pred(maps['corr4ref'], ds, splits) if 'corr4ref' in maps and len(maps['corr4ref']) >= max(splits) else None
        print(' -- %s --' % label)
        base_rmse = rmse(pa, y)
        print('    archived_corr4 RMSE=%.4f' % base_rmse)
        for k in ('corr4ref', 'corr5', 'corr6'):
            m = maps[k]
            if not all(s in m for s in splits):
                continue
            pb = mean_pred(m, ds, splits)
            d = rmse(pb, y) - base_rmse
            diffs = []
            for _ in range(B):
                idx = [rng.randrange(n) for _ in range(n)]
                ya = [y[i] for i in idx]
                diffs.append(rmse([pb[i] for i in idx], ya) - rmse([pa[i] for i in idx], ya))
            diffs.sort()
            lo = diffs[int(0.025 * B)]
            hi = diffs[int(0.975 * B)]
            frac_neg = sum(1 for x in diffs if x < 0) / float(B)
            print('    %-12s RMSE=%.4f  diff=%+.4f  ci95=[%+.4f, %+.4f]  P(diff<0)=%.3f'
                  % (k, rmse(pb, y), d, lo, hi, frac_neg))
