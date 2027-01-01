import os
import json, math, csv, random
from pathlib import Path

DATA_DIR = Path(os.environ.get('MACEMOL_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data')))
base = Path(os.environ.get('MACEMOL_RESULTS_ROOT', str(DATA_DIR / 'results')))
FIN = base / 'finalminimax'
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
    'corr4ref': FIN / 'hpo_tree_corr4ref_3000_results.jsonl',
    'corr5': FIN / 'hpo_tree_corr5_3000_results.jsonl',
    'corr6': FIN / 'hpo_tree_corr6_3000_results.jsonl',
}
maps = {k: by_split(load(v)) for k, v in cells.items()}

rng = random.Random(12345)
B = 5000
out = {'ensembles': {}, 'bootstrap': {}, 'per_split': {}}

for ds in ('SAMPL6', 'SAMPL9'):
    y = truth(ds)
    n = len(y)
    e = {}
    for label, splits in (('ten', list(range(10))), ('drift5', [0, 1, 2, 3, 4])):
        for k, m in maps.items():
            if not all(s in m for s in splits):
                continue
            e[k + '_' + label] = rmse(mean_pred(m, ds, splits), y)
    out['ensembles'][ds] = e
    b = {}
    pa = mean_pred(maps['archived_corr4'], ds, list(range(10)))
    for label, splits in (('ten', list(range(10))), ('drift5', [0, 1, 2, 3, 4])):
        pa = mean_pred(maps['archived_corr4'], ds, splits)
        base_r = rmse(pa, y)
        for k in ('corr4ref', 'corr5', 'corr6'):
            m = maps[k]
            if not all(s in m for s in splits):
                continue
            pb = mean_pred(m, ds, splits)
            diffs = []
            for _ in range(B):
                idx = [rng.randrange(n) for _ in range(n)]
                ya = [y[i] for i in idx]
                diffs.append(rmse([pb[i] for i in idx], ya) - rmse([pa[i] for i in idx], ya))
            diffs.sort()
            b[k + '_' + label] = dict(
                rmse=rmse(pb, y), base_rmse=base_r,
                diff=rmse(pb, y) - base_r,
                ci95=[diffs[int(0.025 * B)], diffs[int(0.975 * B)]],
                p_diff_lt0=sum(1 for x in diffs if x < 0) / float(B),
                n_resamples=B)
    out['bootstrap'][ds] = b

# per-split rows for the two extension cells and the reference
for k in ('corr5', 'corr6', 'corr4ref'):
    rows = []
    for s in sorted(maps[k]):
        r = maps[k][s]
        a = maps['archived_corr4'].get(s)
        rows.append(dict(
            split=s,
            opera=r['opera_rmse'],
            s6=r['sampl']['SAMPL6']['rmse'],
            s9=r['sampl']['SAMPL9']['rmse'],
            d_opera=(r['opera_rmse'] - a['opera_rmse']) if a else None,
            d_s6=(r['sampl']['SAMPL6']['rmse'] - a['sampl']['SAMPL6']['rmse']) if a else None,
            d_s9=(r['sampl']['SAMPL9']['rmse'] - a['sampl']['SAMPL9']['rmse']) if a else None))
    out['per_split'][k] = rows

prov = json.load(open(FIN / 'hpo_tree_corr5_3000_merge_provenance.json'))
out['cross_check'] = prov.get('overlap_cross_check', {}).get('max_abs_diff')
out['merge_source'] = prov.get('source')
out['drift_splits'] = sorted(maps['corr4ref'])
json.dump(out, open(FIN / 'kappa_extra_numbers.json', 'w'), indent=1)
print('wrote kappa_extra_numbers.json')
print(json.dumps(out['ensembles'], indent=1))
print(json.dumps(out['cross_check'], indent=1))
