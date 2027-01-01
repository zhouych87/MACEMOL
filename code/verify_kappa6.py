"""Independent recomputation of the kappa=6 vs kappa=4 paired comparison.

Reads the raw sweep records only (no intermediate summary file), so it is an
independent check of the numbers produced by select_final_recipe.py.
"""
import os
import json, math, statistics as st
from pathlib import Path

DATA_DIR = Path(os.environ.get('MACEMOL_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data')))
base = Path(os.environ.get('MACEMOL_RESULTS_ROOT', str(DATA_DIR / 'results')))
TREE, READ = 'xgb_l2n2400', 'pretrained/gated'

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

def by_split(recs):
    return {r['split_seed']: r for r in recs
            if r['tree'] == TREE and r['variant'] == READ}

def op(r):
    return r['opera_rmse']

def s6(r):
    return r['sampl']['SAMPL6']['rmse']

def s9(r):
    return r['sampl']['SAMPL9']['rmse']

def wilcoxon(v):
    try:
        from scipy import stats as sps
        return float(sps.wilcoxon(v, alternative='two-sided').pvalue)
    except Exception as exc:
        return 'unavailable: %s' % exc

def ci95(v):
    n = len(v)
    m = st.mean(v)
    if n < 2:
        return [m, m]
    se = st.stdev(v) / math.sqrt(n)
    return [m - 1.96 * se, m + 1.96 * se]

cells = {
    'archived_corr4_3000': base / 'hpo_tree_joint_results.jsonl',
    'corr6_3000': base / 'finalminimax' / 'hpo_tree_corr6_3000_results.jsonl',
}
maps = {k: by_split(load(v)) for k, v in cells.items()}
for k, m in maps.items():
    print(k, 'splits', sorted(m), 'n=%d' % len(m))

a = maps['corr6_3000']
b = maps['archived_corr4_3000']
common = sorted(set(a) & set(b))
print()
print('paired differences (kappa=6 minus archived kappa=4), n=%d' % len(common))
for name, fn in (('OPERA', op), ('SAMPL6', s6), ('SAMPL9', s9)):
    v = [fn(a[s]) - fn(b[s]) for s in common]
    print('  %-6s mean=%+.4f sd=%.4f ci95=[%+.4f, %+.4f] wilcoxon_p=%.4g'
          % (name, st.mean(v), st.stdev(v), ci95(v)[0], ci95(v)[1], wilcoxon_p(v) if False else wilcoxon(v)))
print()
print('per split:')
print('  split | dOPERA   | dSAMPL6 | dSAMPL9')
for s in common:
    print('  %5d | %+8.4f | %+8.4f | %+8.4f'
          % (s, op(a[s]) - op(b[s]), s6(a[s]) - s6(b[s]), s9(a[s]) - s9(b[s])))

# ensemble over the ten splits, from the raw records
def truth(name):
    import csv as csv
    rows = list(csv.DictReader(open(DATA_DIR / (name + '_molecules.csv'))))
    key = 'log_P' if 'log_P' in rows[0] else list(rows[0].keys())[2]
    return [float(r[key]) for r in rows]

def ens(m, ds, y):
    preds = [m[s]['sampl'][ds]['pred'] for s in sorted(m)]
    n = len(preds)
    mean_pred = [sum(p[i] for p in preds) / n for i in range(len(y))]
    err = [mean_pred[i] - y[i] for i in range(len(y))]
    ss_res = sum(e * e for e in err)
    mean_y = sum(y) / len(y)
    ss_tot = sum((v - mean_y) ** 2 for v in y)
    return math.sqrt(ss_res / len(err)), 1 - ss_res / ss_tot

print()
for ds in ('SAMPL6', 'SAMPL9'):
    y = truth(ds)
    for k, m in maps.items():
        rm, r2 = ens(m, ds, y)
        print('ensemble %-6s %-22s RMSE=%.4f R2=%.4f' % (ds, k, rm, r2))
