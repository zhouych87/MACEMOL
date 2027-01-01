from pathlib import Path
# -*- coding: utf-8 -*-
"""Rebuild the frozen-checkpoint list for the archived corr=3 / 900-step run.

Provenance rule (fixed after the first attempt picked a wrong checkpoint):
a checkpoint may only enter the list if ALL of the following hold.

  1. its config matches the campaign configuration
     (correlation 3, cutoff 3.5, n_radial 16, radial_hidden 256, gated
     pooling, bessel radial basis);
  2. it belongs to the run that produced
     ../v7d_10split_randinit_results.jsonl -- identified by a time window
     that ends shortly before that results file was written;
  3. the run covers splits 0..9 exactly once;
  4. all its checkpoints share one file-size class, which confirms that the
     whole run has one model configuration.

The file size encodes the model configuration (the correlation order), not the
pretraining budget: the corr=3 and corr=4 families differ by 4,648 bytes,
while the 900-step and the 3000-step corr=3 models have the same size. The
pretraining budget of the selected run is witnessed instead by the wall-clock
time per split in the archived summary CSV (about 2,660 s for the 900-step
runs against about 6,200 s for the 3000-step run) and by the numerical
reproduction check in select_final_recipe.py.

The previously used list was built by grouping on the calendar date only.
The 900-step run and the first split of the 3000-step run both fall on
2026-10-11, and the 3000-step checkpoint happened to sort first, so split 0
of the "900-step" cell was actually a 3000-step model.
"""
import collections
import datetime
import glob
import json
import os
import sys

import torch

SRC = os.environ.get('CKPT_SRC_DIR', str(Path(__file__).resolve().parent.parent / 'data' / 'checkpoints'))
ROOT = os.environ.get('MACEMOL_RESULTS_ROOT', str(Path(__file__).resolve().parent.parent / 'data' / 'results'))
OUT = ROOT + '/finalminimax/ckpt_corr3_900.txt'

WANT = dict(correlation=3, cutoff=3.5, n_radial=16, radial_hidden=256,
            pooling='gated', radial_basis='bessel')

RESULTS = {
    'v7d_10split_results.jsonl':            '900-step run, fixed initialisation',
    'v7d_10split_randinit_results.jsonl':    '900-step run, backbone re-initialised per run',
    'v7d_steps3000_10split_results.jsonl':   '3000-step run',
}


def mtime(path):
    return os.path.getmtime(path)


def fmt(ts):
    return datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d %H:%M')


def main():
    files = sorted(glob.glob(SRC + '/best_model_v7d_*.pt'))
    print('found %d checkpoints' % len(files))

    # ---- 1. read metadata and group by file size class ----------------------
    info = []
    for f in files:
        b = torch.load(f, map_location='cpu', weights_only=False)
        cfg = b['cfg']
        ok = all(cfg.get(k) == v for k, v in WANT.items())
        info.append(dict(path=f, name=os.path.basename(f),
                         size=os.path.getsize(f), mtime=mtime(f),
                         split=int(b['split_seed']),
                         corr=int(cfg['correlation']),
                         pooling=cfg.get('pooling'), cfg_ok=ok))

    by_size = collections.defaultdict(list)
    for r in info:
        by_size[r['size']].append(r)
    print()
    print('=== file-size classes ===')
    for size, rs in sorted(by_size.items(), key=lambda kv: -len(kv[1])):
        corrs = sorted(set(r['corr'] for r in rs))
        print('  %d bytes  n=%-3d corr=%s  mtime %s .. %s'
              % (size, len(rs), corrs, fmt(min(r['mtime'] for r in rs)),
                 fmt(max(r['mtime'] for r in rs))))

    # ---- 2. locate the archived results files ------------------------------
    print()
    print('=== archived result files ===')
    anchors = {}
    for name, desc in RESULTS.items():
        p = os.path.join(ROOT, name)
        if not os.path.exists(p):
            print('  MISSING', name)
            continue
        anchors[name] = mtime(p)
        print('  %-38s %s   (%s)' % (name, fmt(mtime(p)), desc))

    # ---- 3. split the checkpoints into runs by time gaps --------------------
    matched = sorted([r for r in info if r['cfg_ok']],
                     key=lambda r: r['mtime'])
    runs = []
    cur = []
    for r in matched:
        if cur and (r['mtime'] - cur[-1]['mtime']) > 4 * 3600:
            runs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        runs.append(cur)

    print()
    print('=== runs (gap > 4 h separates runs) ===')
    for i, run in enumerate(runs):
        splits = sorted(r['split'] for r in run)
        sizes = sorted(set(r['size'] for r in run))
        anchor = None
        for name, ts in anchors.items():
            if min(r['mtime'] for r in run) - 6 * 3600 <= ts <= max(r['mtime'] for r in run) + 6 * 3600:
                anchor = name
        print('  run %d  n=%-3d splits=%s  size=%s  %s .. %s  near=%s'
              % (i, len(run), splits, sizes,
                 fmt(min(r['mtime'] for r in run)), fmt(max(r['mtime'] for r in run)),
                 anchor))

    # ---- 4. pick the run that produced the randinit results ----------------
    target = 'v7d_10split_randinit_results.jsonl'
    if target not in anchors:
        raise SystemExit('cannot anchor on ' + target)
    ts_anchor = anchors[target]

    chosen = None
    for run in runs:
        if not any(r['mtime'] < ts_anchor for r in run):
            continue
        end = max(r['mtime'] for r in run)
        if 0 <= ts_anchor - end <= 2 * 3600:
            chosen = run
            break
    if chosen is None:
        raise SystemExit('no run found for ' + target)

    splits = sorted(r['split'] for r in chosen)
    if splits != list(range(10)):
        raise SystemExit('run does not cover splits 0..9: %s' % splits)
    sizes = set(r['size'] for r in chosen)
    if len(sizes) != 1:
        raise SystemExit('run mixes file-size classes: %s' % sizes)

    by_split = {}
    for r in chosen:
        by_split.setdefault(r['split'], r)
    if sorted(by_split) != list(range(10)):
        raise SystemExit('duplicate splits: %s' % sorted(by_split))

    print()
    print('=== selected 900-step randinit run ===')
    for s in sorted(by_split):
        r = by_split[s]
        print('  split %-2d  %s  %d bytes  %s' % (s, r['name'], r['size'], fmt(r['mtime'])))

    with open(OUT, 'w') as fh:
        for s in sorted(by_split):
            fh.write(by_split[s]['path'] + chr(10))
    print()
    print('wrote', OUT, len(by_split), 'checkpoints')

    meta = dict(selected_run=dict(
        anchor=target,
        anchor_mtime=fmt(ts_anchor),
        size_class=sorted(sizes)[0],
        splits=sorted(by_split),
        files={str(s): by_split[s]['path'] for s in sorted(by_split)}))
    with open(ROOT + '/finalminimax/ckpt_corr3_900_provenance.json', 'w') as fh:
        json.dump(meta, fh, indent=2)
    print('wrote ckpt_corr3_900_provenance.json')


if __name__ == '__main__':
    main()
