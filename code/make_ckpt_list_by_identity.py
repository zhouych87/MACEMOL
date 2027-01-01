#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a checkpoint list that is pinned to the complete run identity.

Why this exists
---------------
The checkpoint blob stores cfg, heads, model, readouts, split_seed, y_mean
and y_std -- it does NOT store the number of pretraining steps.  The file
NAME, however, is the md5 of the full run identity:

    md5(config_key(cfg) + '|split=' S | '|init=' I | '|steps=' N
        + '|k=' K | '|corr=' C)[:8]

so the name can be recomputed and compared against the file on disk.  That
turns 'same correlation order, possibly a different pretraining budget'
from an assumption into a checkable statement.  The earlier corr=3 /
900-step list was built by calendar-date grouping and silently mixed one
3,000-step checkpoint into a 900-step list, which moved the mean of a whole
cell; a list that cannot tell the two budgets apart can repeat that failure.

Checks performed
  1. the blob carries cfg.correlation;
  2. cfg.correlation == --corr;
  3. the file name equals the name recomputed for the requested run
     identity (pretraining steps, conformers, split seed, init seed);
  4. exactly one checkpoint per expected split, and no extra split;
  5. optional --min-mtime bound, so a stale file from an earlier campaign
     cannot enter the list.

Usage
  python make_ckpt_list_by_identity.py --dir DIR --corr N --steps 3000 \
         --out ckpt_corrN_3000.txt --provenance ckpt_corrN_3000_provenance.json
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MACEMOL_DATA_DIR", str(HERE.parent / "data")))
if not (DATA_DIR / "opera.csv").exists():
    DATA_DIR = HERE
CACHE_DIR = Path(os.environ.get("MACEMOL_CACHE_DIR", str(DATA_DIR / "cache")))
sys.path.insert(0, str(HERE))

import torch

from train_logp_v7c import config_key


def expected_name(cfg, split, init, steps, k, corr):
    key = (config_key(cfg) + f'|split={split}|init={init}'
           f'|steps={steps}|k={k}|corr={corr}')
    return 'best_model_v7d_' + hashlib.md5(key.encode()).hexdigest()[:8] + '.pt'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=str(HERE),
                    help='directory holding the checkpoints')
    ap.add_argument('--glob', default='best_model_v7d_*.pt')
    ap.add_argument('--corr', type=int, required=True)
    ap.add_argument('--steps', type=int, required=True,
                    help='the pretraining budget the list must match')
    ap.add_argument('--conformers', type=int, default=3)
    ap.add_argument('--init-offset', type=int, default=1,
                    help='init seed = split seed + this offset')
    ap.add_argument('--expect-splits', type=int, nargs='+',
                    default=list(range(10)))
    ap.add_argument('--out', required=True)
    ap.add_argument('--provenance', required=True)
    ap.add_argument('--min-mtime', type=float, default=0.0)
    args = ap.parse_args()

    src = Path(args.dir)
    picked, rejected = {}, []
    for fp in sorted(src.glob(args.glob)):
        mt = os.path.getmtime(fp)
        if mt < args.min_mtime:
            rejected.append(dict(file=fp.name, reason='older than --min-mtime'))
            continue
        blob = torch.load(fp, map_location='cpu', weights_only=False)
        cfg = blob.get('cfg') or {}
        ss = blob.get('split_seed')
        corr = cfg.get('correlation')
        if ss is None or corr is None:
            rejected.append(dict(file=fp.name,
                                 reason='no split_seed/correlation in blob'))
            continue
        if int(corr) != args.corr:
            rejected.append(dict(file=fp.name,
                                 reason='correlation=%s != %d' % (corr, args.corr)))
            continue
        want = expected_name(cfg, int(ss), int(ss) + args.init_offset,
                             args.steps, args.conformers, args.corr)
        if fp.name != want:
            rejected.append(dict(
                file=fp.name,
                reason=('name does not match the requested run identity '
                        '(expected %s for steps=%d k=%d corr=%d)'
                        % (want, args.steps, args.conformers, args.corr))))
            continue
        if int(ss) in picked:
            rejected.append(dict(file=fp.name, reason='duplicate split %d' % int(ss)))
            continue
        picked[int(ss)] = dict(path=str(fp), file=fp.name, split=int(ss),
                               corr=int(corr), steps=args.steps,
                               mtime=time.strftime('%Y-%m-%d %H:%M:%S',
                                                 time.localtime(mt)))

    want_splits = set(args.expect_splits)
    have = set(picked)
    if have != want_splits:
        sys.stderr.write('FATAL: split set mismatch\n')
        sys.stderr.write('  missing: %s\n' % sorted(want_splits - have))
        sys.stderr.write('  extra:   %s\n' % sorted(have - want_splits))
        sys.stderr.write('  rejected: %s\n' % json.dumps(rejected, indent=2))
        raise SystemExit(1)

    ordered = [picked[s]['path'] for s in args.expect_splits]
    with open(args.out, 'w') as f:
        f.write('\n'.join(ordered) + '\n')

    prov = dict(campaign='corr=%d / %d steps, splits %s'
                % (args.corr, args.steps, args.expect_splits),
                generated=time.strftime('%Y-%m-%d %H:%M:%S'),
                source_dir=str(src), min_mtime=args.min_mtime,
                identity='name = md5(config_key(cfg)|split|init|steps|k|corr)[:8]',
                entries=[picked[s] for s in args.expect_splits],
                rejected=rejected)
    with open(args.provenance, 'w') as f:
        json.dump(prov, f, indent=2)
    print('wrote %s (%d entries) and %s'
          % (args.out, len(ordered), args.provenance))
    for r in rejected:
        print('  rejected:', r['file'], '--', r['reason'])


if __name__ == '__main__':
    main()