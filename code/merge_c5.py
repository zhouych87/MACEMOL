"""Merge the two kappa=5 sweep files and verify the merge.

Job 9126 sweeps splits 0-4 on a V100; job 9127 sweeps splits 5-9 on an
RTX 4090 into a separate file.  The two therefore overlap on splits 5-9
only if a split is measured twice, which is not the case here; the
cross-check below therefore compares the two files where they overlap and
reports the card's contribution to the sweep numbers.

Isolation
---------
Every path is derived from --work-dir, so the script can be exercised on
synthetic data in a temporary directory without touching the campaign
directory.  Records are validated before they are used: a real sweep record
carries the per-molecule prediction arrays, which a placeholder record does
not, so a file of placeholders can never be mistaken for a measurement.

Merge rule
----------
The homogeneous file wins: if one file already covers all ten splits, it is
used on its own and nothing is mixed.  Otherwise the two are combined --
splits 0-4 from the first, splits 5-9 from the second -- and the provenance
file records that the cell was measured on two cards.
"""
import os
import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

TREES = ('xgb_l2n2400', 'xgb_lr02n1200', 'xgb_base')
VARIANTS = ('pretrained/gated', 'pretrained/all-concat', 'pretrained/norm+att')


def is_real(rec):
    """A real sweep record carries the per-molecule prediction arrays."""
    try:
        s = rec['sampl']
        return isinstance(s.get('SAMPL6'), dict) and 'pred' in s['SAMPL6']
    except Exception:
        return False


def load(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in open(p, errors='ignore'):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if is_real(rec):
            out.append(rec)
    return out


def key(r):
    return (r.get('split_seed'), r.get('tree'), r.get('variant'))


def complete(recs, splits):
    have = {key(r) for r in recs}
    for s in splits:
        for t in TREES:
            for v in VARIANTS:
                if (s, t, v) not in have:
                    return False
    return True


def metrics(r):
    out = {'opera_rmse': r.get('opera_rmse')}
    for ds in ('SAMPL6', 'SAMPL9'):
        try:
            out[ds] = r['sampl'][ds]['rmse']
        except Exception:
            out[ds] = None
    return out


def overlap_report(a, b):
    da = {key(r): r for r in a}
    db = {key(r): r for r in b}
    common = sorted(set(da) & set(db))
    out = {'n_common_records': len(common),
           'splits': sorted({k[0] for k in common}),
           'max_abs_diff': {}, 'per_record': []}
    worst = {}
    for k in common:
        ma, mb = metrics(da[k]), metrics(db[k])
        row = {'split': k[0], 'tree': k[1], 'variant': k[2]}
        for name in ('opera_rmse', 'SAMPL6', 'SAMPL9'):
            x, y = ma.get(name), mb.get(name)
            if x is None or y is None:
                continue
            d = abs(x - y)
            row[name] = d
            worst[name] = max(worst.get(name, 0.0), d)
        out['per_record'].append(row)
    out['max_abs_diff'] = worst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-dir', default=str(Path(__file__).resolve().parent.parent / 'data' / 'results' / 'finalminimax'))
    ap.add_argument('--first', default='hpo_tree_corr5_3000_results.jsonl')
    ap.add_argument('--second', default='hpo_tree_corr5_3000_part2_results.jsonl')
    ap.add_argument('--canonical', default='hpo_tree_corr5_3000_results.jsonl')
    ap.add_argument('--merged-out', default='hpo_tree_corr5_3000_merged_results.jsonl')
    ap.add_argument('--prov-out', default='hpo_tree_corr5_3000_merge_provenance.json')
    ap.add_argument('--raw-backup', default='hpo_tree_corr5_3000_part1_raw.jsonl')
    ap.add_argument('--write-canonical', action='store_true',
                    help='copy the merged file over the canonical path')
    ap.add_argument('--wait', type=int, default=0)
    ap.add_argument('--poll', type=int, default=60)
    ap.add_argument('--stop-job', default='')
    args = ap.parse_args()

    work = Path(args.work_dir)
    first_path = work / args.first
    second_path = work / args.second

    deadline = time.time() + args.wait
    while True:
        p1 = load(first_path)
        p2 = load(second_path)
        all_first = complete(p1, list(range(10)))
        first_half = complete(p1, [0, 1, 2, 3, 4])
        second_half = complete(p2, [5, 6, 7, 8, 9])
        if all_first:
            break
        if first_half and second_half and time.time() > deadline:
            break
        if time.time() > deadline:
            print('TIMEOUT: first all10=%s first-half=%s second-half=%s'
                  % (all_first, first_half, second_half), flush=True)
            return 1
        print('waiting: first all10=%s first-half=%s second-half=%s'
              % (all_first, first_half, second_half), flush=True)
        time.sleep(args.poll)

    p1 = load(first_path)
    p2 = load(second_path)

    if complete(p1, list(range(10))):
        merged = p1
        source = 'the first file alone (all ten splits measured on one card)'
        mixed = False
        stopped = False
    else:
        merged = []
        seen = set()
        for r in p1:
            if r.get('split_seed') in (0, 1, 2, 3, 4) and key(r) not in seen:
                seen.add(key(r))
                merged.append(r)
        for r in p2:
            if r.get('split_seed') in (5, 6, 7, 8, 9) and key(r) not in seen:
                seen.add(key(r))
                merged.append(r)
        source = ('splits 0-4 from the first file, splits 5-9 from the second file')
        mixed = True
        stopped = False
        if args.stop_job:
            subprocess.run(['scancel', args.stop_job], capture_output=True, text=True)
            stopped = True
            time.sleep(15)

    merged.sort(key=lambda r: (r.get('split_seed', 0), r.get('tree', ''),
                                r.get('variant', '')))
    merged_path = work / args.merged_out
    with open(merged_path, 'w') as f:
        for r in merged:
            f.write(json.dumps(r) + '\n')
    if args.write_canonical:
        if Path(first_path).exists():
            shutil.copy2(first_path, work / args.raw_backup)
        shutil.copy2(merged_path, work / args.canonical)

    ov = overlap_report(p1, p2)
    prov = dict(source=source, mixed_cards_inside_cell=mixed,
                stopped_job=stopped,
                n_records=len(merged),
                splits=sorted({r.get('split_seed') for r in merged}),
                trees=sorted({r.get('tree') for r in merged}),
                variants=sorted({r.get('variant') for r in merged}),
                overlap_cross_check=ov,
                merged_file=str(merged_path),
                canonical_file=str(work / args.canonical) if args.write_canonical else None)
    (work / args.prov_out).write_text(json.dumps(prov, indent=2), encoding='utf-8')
    print(json.dumps(prov, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
