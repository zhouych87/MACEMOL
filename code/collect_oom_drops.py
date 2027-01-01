#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Count, per split, the molecules dropped from a training step because the
GPU ran out of memory -- across all the job logs that belong to one cell.

Why this matters
---------------
The training driver retries a batch without the offending molecule when a
single molecule does not fit on the device.  How many molecules fit depends
on the memory of the GPU the run happened to land on, so a run on a smaller
card is NOT protocol-identical to a run on a larger one, even with the same
split, seed, atom budget and step count.  The per-split drop counts make
that visible and let an analysis restrict a comparison to the splits that
were trained without any drop.

A cell may have been produced by several jobs (a continuation job resumes
from the results file and therefore logs only the splits it trained), so the
logs are merged: for each split the count comes from the last log that
trained it.

Usage
  python collect_oom_drops.py slurm-8683.out slurm-8956.out \
         --out oom_drops_corr5.json
"""
import argparse
import json
import re
from pathlib import Path

SPLIT_RE = re.compile(r'### split (\d+)/')
GPU_RE = re.compile(r'^GPU: (.+)$')
DROP = 'still OOMs during training'


def scan(path):
    counts = {}
    gpu = None
    cur = None
    for line in open(path, errors='ignore'):
        m = SPLIT_RE.search(line)
        if m:
            cur = int(m.group(1))
            counts.setdefault(cur, 0)
            continue
        if gpu is None:
            g = GPU_RE.match(line.strip())
            if g:
                gpu = g.group(1).strip()
        if cur is not None and DROP in line:
            counts[cur] += 1
    return counts, gpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('logs', nargs='+')
    ap.add_argument('--out')
    args = ap.parse_args()

    merged = {}
    source = {}
    gpus = {}
    for path in args.logs:
        counts, gpu = scan(path)
        for s, c in counts.items():
            merged[s] = c
            source[str(s)] = Path(path).name
        if gpu:
            gpus[Path(path).name] = gpu
    out = dict(logs=[Path(p).name for p in args.logs],
               gpus=gpus,
               drops_per_split={str(k): merged[k] for k in sorted(merged)},
               split_source=source,
               clean_splits=[k for k in sorted(merged) if merged[k] == 0],
               contaminated_splits=[k for k in sorted(merged) if merged[k] > 0],
               total_drops=sum(merged.values()))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
        print('wrote', args.out, '| drops', out['total_drops'],
              '| clean', out['clean_splits'], '| contaminated', out['contaminated_splits'])
    else:
        print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()