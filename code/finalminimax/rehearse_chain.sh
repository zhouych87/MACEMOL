#!/bin/bash
set -e
BASE=/tmp/rehearse
rm -rf "$BASE" 2>/dev/null || true
mkdir -p "$BASE/finalminimax"

REAL=/home/share/zhouych/macemol/logp

# ---- the archive and the physical-weight arm are the real ones ----------
for f in opera.csv SAMPL6_molecules.csv SAMPL9_molecules.csv \
         hpo_tree_joint_results.jsonl hpo_tree_r2_results.jsonl \
         v7d_10split_randinit_results.jsonl v7d_corr4_results.jsonl ; do
  ln -s "$REAL/$f" "$BASE/$f"
done

H=$BASE/finalminimax
for f in hpo_tree_corr3_900_results.jsonl hpo_tree_corr4_900_results.jsonl \
         hpo_tree_corr3_900_results.STALE_wrongsplit0.jsonl \
         phys9_results.jsonl ; do
  [ -e "$REAL/finalminimax/$f" ] && ln -s "$REAL/finalminimax/$f" "$H/$f" || true
done

# ---- a patched copy of the summary script, rooted at the rehearsal dir ---
python3 - <<'PY'
import re, shutil
src = '/home/share/zhouych/macemol/logp/finalminimax/select_final_recipe.py'
dst = '/tmp/rehearse/finalminimax/select_final_recipe.py'
text = open(src).read()
text = text.replace(
    "HERE = Path('/home/share/zhouych/macemol/logp/finalminimax')",
    "HERE = Path('/tmp/rehearse/finalminimax')")
open(dst, 'w').write(text)
print('patched copy written')
PY

# ---- synthetic extension cells ------------------------------------------
python3 - <<'PY'
import json, random
from pathlib import Path
H = Path('/tmp/rehearse/finalminimax')
TREES = ('xgb_l2n2400', 'xgb_lr02n1200', 'xgb_base')
VARIANTS = ('pretrained/gated', 'pretrained/all-concat', 'pretrained/norm+att')
rng = random.Random(7)

def sweep_cell(path, base_opera, base_s6, base_s9, noise):
    recs = []
    for s in range(10):
        for t in TREES:
            for v in VARIANTS:
                recs.append({
                    'split_seed': s, 'tree': t, 'kind': 'xgb', 'variant': v,
                    'opera_rmse': base_opera + rng.gauss(0, noise),
                    'opera_r2': 0.95,
                    'sampl': {'SAMPL6': {'rmse': base_s6 + rng.gauss(0, noise),
                                         'r2': 0.83,
                                         'pred': [rng.gauss(0, 1) for _ in range(11)]},
                              'SAMPL9': {'rmse': base_s9 + rng.gauss(0, noise),
                                         'r2': 0.84,
                                         'pred': [rng.gauss(0, 1) for _ in range(17)]}},
                    'time_s': 20.0})
    with open(path, 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    print('wrote', path.name, len(recs))

# kappa=6: slightly worse OPERA than kappa=4, inside the drift band
sweep_cell(H / 'hpo_tree_corr6_3000_results.jsonl', 0.446, 0.29, 0.92, 0.04)
# kappa=5: a little better, also inside the drift band
sweep_cell(H / 'hpo_tree_corr5_3000_results.jsonl', 0.405, 0.30, 0.90, 0.04)
# the kappa=4 reference re-run: protocol-identical splits 0-4 only
sweep_cell(H / 'hpo_tree_corr4ref_3000_results.jsonl', 0.445, 0.31, 0.93, 0.04)
recs = [json.loads(l) for l in open(H / 'hpo_tree_corr4ref_3000_results.jsonl')]
keep = [r for r in recs if r['split_seed'] in (0, 1, 2, 3, 4)]
with open(H / 'hpo_tree_corr4ref_3000_results.jsonl', 'w') as f:
    for r in keep:
        f.write(json.dumps(r) + '\n')
print('reference cell trimmed to splits 0-4:', len(keep))

# the OOM reports: the reference cell lost molecules on splits 5-9
json.dump({'drops_per_split': {'0': 4, '1': 10, '2': 5, '3': 5, '4': 1,
                               '5': 563, '6': 967, '7': 880,
                               '8': 902, '9': 245},
           'total_drops': 3582, 'gpus': {}},
          open(H / 'oom_drops_corr4ref.json', 'w'), indent=2)
for name in ('corr5', 'corr6'):
    json.dump({'drops_per_split': {str(i): 0 for i in range(10)},
               'total_drops': 0, 'gpus': {}},
              open(H / ('oom_drops_%s.json' % name), 'w'), indent=2)

# the kappa=4 training records of the re-run, for the training-record drift
train = []
for s in range(10):
    train.append({'split_seed': s, 'init_seed': s + 1, 'steps': 3000, 'k': 3,
                  'cfg': {'hidden_irreps': '128x0e + 128x1o + 128x2e',
                          'n_radial': 16, 'radial_hidden': 256, 'cutoff': 3.5,
                          'radial_basis': 'bessel', 'pooling': 'gated',
                          'correlation': 4},
                  'variant': 'pretrained/all-concat', 'budget': 272,
                  'pretrain_ok': True, 'readouts': ['norm', 'gated', 'attention'],
                  'opera': {'pretrained/gated': {'xgb': {'rmse': 0.42 + rng.gauss(0, 0.03),
                                                         'mae': 0.3, 'r2': 0.94},
                                                'rf': {'rmse': 0.45, 'mae': 0.33, 'r2': 0.93}},
                            'pretrained/all-concat': {'xgb': {'rmse': 0.43, 'mae': 0.31, 'r2': 0.94}},
                            'pretrained/norm+att': {'xgb': {'rmse': 0.43, 'mae': 0.31, 'r2': 0.94}}},
                  'sampl': {'SAMPL6': {'gated': {'XGB': {'rmse': 0.30 + rng.gauss(0, 0.02)}}},
                            'SAMPL9': {'gated': {'XGB': {'rmse': 0.91 + rng.gauss(0, 0.02)}}}}})
with open(H / 'v7d_corr4ref_3000_results.jsonl', 'w') as f:
    for r in train:
        f.write(json.dumps(r) + '\n')
print('wrote training records for the reference cell:', len(train))
PY

echo
echo "=== run the patched summary on the rehearsal data ==="
source ~/.bashrc
conda activate /home/share/zhouych/cof/maceiso
cd /tmp/rehearse/finalminimax
python -u select_final_recipe.py --out /tmp/rehearse/finalminimax/rehearsal_summary.json 2>&1 | tail -n 12

echo
echo "=== the verdict the chain produced ==="
python3 - <<'PY'
import json
d = json.load(open('/tmp/rehearse/finalminimax/rehearsal_summary.json'))
v = d.get('kappa_verdict', {})
print('rule:', v.get('rule'))
for k in ('drift_same_ruler', 'drift_training_records'):
    x = v.get(k)
    if x:
        print(k, '->', json.dumps({kk: vv for kk, vv in x.items()
                                    if kk not in ('per_split',)}, indent=1)[:700])
for cell, e in v.get('cells', {}).items():
    print('---', cell, e.get('status', 'ok'), 'n=', e.get('n'), 'overall=', e.get('overall'))
    for k, m in e.get('metrics', {}).items():
        print('    ', k, 'mean=%.4f' % (m.get('mean') or 0), 'p=', m.get('wilcoxon_p'),
              'band=', m.get('drift_band'), 'beyond=', m.get('beyond_drift'),
              '->', m.get('call'))
ke = d.get('kappa_extension', {})
print('kappa_extension cells:', {c: (e.get('status', 'ok'), e.get('n')) for c, e in ke.get('cells', {}).items()})
print('has vs_archived_on_drift_splits for corr5:',
      'vs_archived_on_drift_splits' in ke.get('cells', {}).get('corr5_steps3000', {}))
PY
