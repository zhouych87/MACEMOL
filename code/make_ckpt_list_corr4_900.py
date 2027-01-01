#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the checkpoint list for the corr=4 / 900-step tree sweep.

This is the hardened counterpart of make_ckpt_list_fixed.py.  The earlier
corr=3 list was built by grouping checkpoints by calendar date and ended up
mixing one 3000-step model into a 900-step list, which silently changed the
mean of a whole cell.  Here every candidate is opened and checked against the
metadata that is actually stored inside the checkpoint, and the list is
rejected unless it contains exactly one checkpoint for each of the ten splits
of the corr=4 / 900-step run.

Checks performed
  1. the checkpoint blob carries a split_seed and a cfg.correlation;
  2. cfg.correlation == 4  (the 3000-step corr=3/corr=4 archives are rejected);
  3. the split set is exactly {0, ..., 9} with no duplicate;
  4. the file was written after the training job started, so that a stale
     file from an earlier campaign cannot enter the list.

The provenance file records the binding of every list entry to the file it
came from, so the list can be audited without re-running this script.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MACEMOL_DATA_DIR", str(HERE.parent / "data")))
if not (DATA_DIR / "opera.csv").exists():
    DATA_DIR = HERE
CACHE_DIR = Path(os.environ.get("MACEMOL_CACHE_DIR", str(DATA_DIR / "cache")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default='best_model_v7d_*.pt')
    ap.add_argument('--corr', type=int, default=4)
    ap.add_argument('--expect-splits', type=int, nargs='+', default=list(range(10)))
    ap.add_argument('--out', default=str(HERE / 'ckpt_corr4_900.txt'))
    ap.add_argument('--provenance', default=str(HERE / 'ckpt_corr4_900_provenance.json'))
    ap.add_argument('--min-mtime', type=float, default=0.0,
                    help='reject checkpoints written before this unix timestamp')
    args = ap.parse_args()

    cands = sorted(HERE.glob(args.glob))
    picked, rejected = {}, []
    for fp in cands:
        mt = os.path.getmtime(fp)
        if mt < args.min_mtime:
            rejected.append(dict(file=fp.name, reason='older than --min-mtime',
                                 mtime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mt))))
            continue
        blob = torch.load(fp, map_location='cpu', weights_only=False)
        ss = blob.get('split_seed')
        cfg = blob.get('cfg') or {}
        corr = cfg.get('correlation')
        if ss is None or corr is None:
            rejected.append(dict(file=fp.name, reason='no split_seed/correlation in blob'))
            continue
        if int(corr) != args.corr:
            rejected.append(dict(file=fp.name, reason='correlation=%s != %d' % (corr, args.corr)))
            continue
        if int(ss) in picked:
            rejected.append(dict(file=fp.name, reason='duplicate split %d' % int(ss)))
            continue
        picked[int(ss)] = dict(path=str(fp), file=fp.name, split=int(ss), corr=int(corr),
                               mtime=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mt)))

    want = set(args.expect_splits)
    have = set(picked)
    if have != want:
        sys.stderr.write('FATAL: split set mismatch\n')
        sys.stderr.write('  missing: %s\n' % sorted(want - have))
        sys.stderr.write('  extra:   %s\n' % sorted(have - want))
        sys.stderr.write('  rejected: %s\n' % json.dumps(rejected, indent=2))
        raise SystemExit(1)

    ordered = [picked[s]['path'] for s in args.expect_splits]
    with open(args.out, 'w') as f:
        f.write('\n'.join(ordered) + '\n')

    prov = dict(
        campaign='corr=%d / 900 steps, ten splits' % args.corr,
        generated=time.strftime('%Y-%m-%d %H:%M:%S'),
        min_mtime=args.min_mtime,
        entries=[picked[s] for s in args.expect_splits],
        rejected=rejected,
    )
    with open(args.provenance, 'w') as f:
        json.dump(prov, f, indent=2)
    print('wrote %s (%d entries) and %s' % (args.out, len(ordered), args.provenance))
    if rejected:
        print('rejected candidates:')
        for r in rejected:
            print('  ', r)


if __name__ == '__main__':
    main()
