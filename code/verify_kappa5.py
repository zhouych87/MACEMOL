"""Independent recomputation of the kappa=5 vs kappa=4 paired comparison
and of the kappa=4 retraining-drift band, straight from the raw sweep
records (no intermediate summary file), so it does not inherit any of the
logic in select_final_recipe.py.

Inputs (all under the remote logp root):
  archived kappa=4 / 3000 sweep   hpo_tree_joint_results.jsonl
  kappa=5 / 3000 merged sweep     finalminimax/hpo_tree_corr5_3000_results.jsonl
  kappa=4 reference re-run sweep  finalminimax/hpo_tree_corr4ref_3000_results.jsonl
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
    'corr5_3000': base / 'finalminimax' / 'hpo_tree_corr5_3000_results.jsonl',
    'corr4ref_3000': base / 'finalminimax' / 'hpo_tree_corr4ref_3000_results.jsonl',
}
maps = {}
for k, v in cells.items():
    if v.exists():
        maps[k] = by_split(load(v))
    else:
        print('MISSING', v)
        maps[k] = {}
    print(k, 'splits', sorted(maps[k]), 'n=%d' % len(maps[k]))

FNS = (('OPERA', op), ('SAMPL6', s6), ('SAMPL9', s9))

def paired(a, b, label):
    common = sorted(set(a) & set(b))
    print()
    print('%s (n=%d, splits %s)' % (label, len(common), common))
    if not common:
        return {}
    out = {}
    for name, fn in FNS:
        v = [fn(a[s]) - fn(b[s]) for s in common]
        ci = ci95(v)
        p = wilcoxon(v)
        out[name] = dict(mean=st.mean(v), mean_abs=st.mean([abs(x) for x in v]),
                         sd=st.stdev(v) if len(v) > 1 else 0.0,
                         ci95=ci, wilcoxon_p=p)
        print('  %-6s mean=%+.4f mean_abs=%.4f sd=%.4f ci95=[%+.4f, %+.4f] wilcoxon_p=%.4g'
              % (name, st.mean(v), st.mean([abs(x) for x in v]),
                 st.stdev(v) if len(v) > 1 else 0.0, ci[0], ci[1], p))
    return out

drift = paired(maps.get('corr4ref_3000', {}), maps.get('archived_corr4_3000', {}),
               'DRIFT: kappa=4 re-run minus archived kappa=4 (same ruler)')
k5 = paired(maps.get('corr5_3000', {}), maps.get('archived_corr4_3000', {}),
            'kappa=5 minus archived kappa=4')

print()
print('=== two-condition call for kappa=5 (significant AND beyond drift) ===')
for name, _ in FNS:
    m = k5.get(name)
    b = drift.get(name)
    if not m or not b:
        print('  %-6s cannot be judged yet' % name)
        continue
    sig = m['wilcoxon_p'] != 'unavailable' and m['wilcoxon_p'] < 0.05
    beyond = abs(m['mean']) > b['mean_abs']
    if sig and beyond and m['mean'] < 0:
        call = 'improved beyond the retraining drift'
    elif sig and beyond:
        call = 'worsened beyond the retraining drift'
    elif sig:
        call = 'significant but within the retraining drift'
    elif beyond and m['mean'] < 0:
        call = 'larger than the retraining drift but not significant'
    else:
        call = 'not separated from kappa=4'
    print('  %-6s mean=%+.4f p=%.4g band=%.4f sig=%s beyond=%s -> %s'
          % (name, m['mean'], m['wilcoxon_p'], b['mean_abs'], sig, beyond, call))

# ensemble over the splits of each cell
def truth(name):
    import csv as csv
    rows = list(csv.DictReader(open(DATA_DIR / (name + '_molecules.csv'))))
    key = 'log_P' if 'log_P' in rows[0] else list(rows[0].keys())[2]
    return [float(r[key]) for r in rows]

def ens(m, ds, y):
    splits = sorted(m)
    preds = [m[s]['sampl'][ds]['pred'] for s in splits]
    n = len(preds)
    mean_pred = [sum(p[i] for p in preds) / n for i in range(len(y))]
    err = [mean_pred[i] - y[i] for i in range(len(y))]
    ss_res = sum(e * e for e in err)
    mean_y = sum(y) / len(y)
    ss_tot = sum((v - mean_y) ** 2 for v in y)
    return math.sqrt(ss_res / len(err)), 1 - ss_res / ss_tot

print()
print('=== ensemble over the splits of each cell ===')
for ds in ('SAMPL6', 'SAMPL9'):
    y = truth(ds)
    for k in ('archived_corr4_3000', 'corr5_3000', 'corr4ref_3000'):
        m = maps.get(k) or {}
        if not m:
            continue
        rm, r2 = ens(m, ds, y)
        print('  %-6s %-22s RMSE=%.4f R2=%.4f (n=%d splits)' % (ds, k, rm, r2, len(m)))

print()
print('=== per-split detail, kappa=5 minus archived kappa=4 ===')
a = maps.get('corr5_3000', {})
b = maps.get('archived_corr4_3000', {})
print('  split | dOPERA   | dSAMPL6 | dSAMPL9')
for s in sorted(set(a) & set(b)):
    print('  %5d | %+8.4f | %+8.4f | %+8.4f'
          % (s, op(a[s]) - op(b[s]), s6(a[s]) - s6(b[s]), s9(a[s]) - s9(b[s])))
