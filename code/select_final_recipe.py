# -*- coding: utf-8 -*-
"""Final recipe selection for the MACEMOL logP manuscript.

Reads the four cells of the (kappa x pretraining-steps) factorial, applies the
pre-declared selection criterion, cross-checks the new corr=3/900 sweep against
the archived randinit run, and writes the phys9 ten-split paired statistics
against the selected recipe.

Selection criterion (fixed before any of the four cells was inspected):
  * the candidate recipe is one of the four (kappa, pretraining-steps) cells;
  * it is scored with the final downstream regressor (XGB, 2400 trees, lr 0.01,
    depth 7, subsample/colsample 0.8) and the gated readout, over all ten
    retraining splits;
  * the primary score is the mean OPERA test RMSE (the training distribution);
  * ties within one pooled standard deviation are broken by the mean SAMPL6
    RMSE and then by the mean SAMPL9 RMSE;
  * the mean-prediction (ensemble) metrics are reported for every cell but do
    not decide the winner.
"""
import os
import argparse
import json
import math
import statistics as st
from pathlib import Path

DATA_DIR = Path(os.environ.get('MACEMOL_DATA_DIR', str(Path(__file__).resolve().parent.parent / 'data')))
if not (DATA_DIR / 'opera.csv').exists():
    DATA_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = Path(os.environ.get('MACEMOL_RESULTS_ROOT', str(DATA_DIR / 'results')))
HERE = Path(os.environ.get('MACEMOL_RESULTS_DIR', str(RESULTS_ROOT / 'finalminimax')))
SRC = RESULTS_ROOT

FINAL_TREE = 'xgb_l2n2400'
FINAL_READOUT = 'pretrained/gated'
# the physical-weight experiment was first run over splits 0-6; splits 7-9
# were added later, so the two groups are compared explicitly
ORIGINAL_SPLITS = 7
TREES = ('xgb_l2n2400', 'xgb_lr02n1200', 'xgb_base')
READOUTS = ('pretrained/gated', 'pretrained/all-concat', 'pretrained/norm+att')

CELL_FILES = {
    'corr3_steps900':  (HERE / 'hpo_tree_corr3_900_results.jsonl', 'new sweep on archived corr=3 / 900-step checkpoints'),
    'corr3_steps3000': (SRC / 'hpo_tree_r2_results.jsonl',      'archived corr=3 / 3000-step sweep'),
    'corr4_steps900':  (HERE / 'hpo_tree_corr4_900_results.jsonl', 'new sweep on new corr=4 / 900-step checkpoints'),
    'corr4_steps3000': (SRC / 'hpo_tree_joint_results.jsonl',    'archived corr=4 / 3000-step sweep (reported recipe)'),
}

# Cells of the correlation-order extension (kappa = 5, kappa = 6 and a
# hardware-matched kappa = 4 reference re-run).  The selection rule above
# was fixed before any cell was inspected and covers the 2 x 2 factorial
# only; these cells are therefore reported as a separate extension and
# never enter the selection.
EXT_CELL_FILES = {
    'corr4ref_steps3000': (HERE / 'hpo_tree_corr4ref_3000_results.jsonl',
                            'new sweep on the kappa=4 / 3000-step reference re-run'),
    'corr5_steps3000': (HERE / 'hpo_tree_corr5_3000_results.jsonl',
                         'new sweep on the new kappa=5 / 3000-step checkpoints'),
    'corr6_steps3000': (HERE / 'hpo_tree_corr6_3000_results.jsonl',
                         'new sweep on the new kappa=6 / 3000-step checkpoints'),
}
CELL_LABEL = {
    'corr3_steps900':  ('kappa=3', '900'),
    'corr3_steps3000': ('kappa=3', '3000'),
    'corr4_steps900':  ('kappa=4', '900'),
    'corr4_steps3000': ('kappa=4', '3000'),
}


def load(path):
    recs = []
    p = Path(path)
    if not p.exists():
        return recs
    for line in open(p):
        line = line.strip()
        if line:
            recs.append(json.loads(line))
    return recs


def ms(vals):
    return dict(n=len(vals), mean=st.mean(vals), sd=st.stdev(vals) if len(vals) > 1 else 0.0)


def pick(recs, tree, variant):
    return [r for r in recs if r['tree'] == tree and r['variant'] == variant]


def sweep(recs, tree, variant):
    rs = pick(recs, tree, variant)
    if not rs:
        return None
    return dict(
        splits=sorted(r['split_seed'] for r in rs),
        opera_rmse=ms([r['opera_rmse'] for r in rs]),
        opera_r2=ms([r['opera_r2'] for r in rs]),
        s6_rmse=ms([r['sampl']['SAMPL6']['rmse'] for r in rs]),
        s6_r2=ms([r['sampl']['SAMPL6']['r2'] for r in rs]),
        s9_rmse=ms([r['sampl']['SAMPL9']['rmse'] for r in rs]),
        s9_r2=ms([r['sampl']['SAMPL9']['r2'] for r in rs]),
    )


def sampl_truth():
    import csv as _csv
    out = {}
    for name in ('SAMPL6', 'SAMPL9'):
        rows = list(_csv.DictReader(open(DATA_DIR / (name + '_molecules.csv'))))
        key = 'log_P' if 'log_P' in rows[0] else list(rows[0].keys())[2]
        out[name] = [float(r[key]) for r in rows]
    return out


def ensemble(rs, dataset, ytrue):
    preds = [r['sampl'][dataset]['pred'] for r in rs]
    n = len(preds)
    mean_pred = [sum(p[i] for p in preds) / n for i in range(len(ytrue))]
    err = [mean_pred[i] - ytrue[i] for i in range(len(ytrue))]
    ss_res = sum(e * e for e in err)
    mean_y = sum(ytrue) / len(ytrue)
    ss_tot = sum((y - mean_y) ** 2 for y in ytrue)
    return dict(rmse=math.sqrt(ss_res / len(err)),
                mae=sum(abs(e) for e in err) / len(err),
                r2=1 - ss_res / ss_tot, n_splits=n)


def check_equivalence(new_recs):
    """The new corr=3/900 sweep must reproduce the archived randinit run.

    The archived training driver fitted XGB with n_estimators=600, lr=0.05,
    depth=7, subsample/colsample 0.8 -- identical to the xgb_base entry of the
    sweep.  Comparing split by split therefore tests that the checkpoint list
    really points at the archived 900-step models and that the descriptor
    pipeline is unchanged.
    """
    arch = load(SRC / 'v7d_10split_randinit_results.jsonl')
    out = {'compared_splits': [], 'max_abs_diff': 0.0, 'reproducibility_scale': None,
           'wrong_checkpoint_contrast': None, 'discrimination_ratio': None,
           'wrong_checkpoint_source': None, 'note': None}
    for r in arch:
        s = r['split_seed']
        for variant in ('pretrained/gated', 'pretrained/all-concat', 'pretrained/norm+att'):
            new = [x for x in new_recs if x['split_seed'] == s and x['tree'] == 'xgb_base'
                   and x['variant'] == variant]
            if not new:
                continue
            old = r['opera'][variant]['xgb']['rmse']
            d = abs(new[0]['opera_rmse'] - old)
            out['max_abs_diff'] = max(out['max_abs_diff'], d)
            out['compared_splits'].append(dict(split=s, variant=variant,
                                               archived=old, new=new[0]['opera_rmse'],
                                               abs_diff=d))
    if out['compared_splits']:
        out['reproducibility_scale'] = out['max_abs_diff']

    # contrast against the superseded run that used the wrong checkpoint
    stale_path = HERE / 'hpo_tree_corr3_900_results.STALE_wrongsplit0.jsonl'
    stale = load(stale_path)
    for r in stale:
        s = r['split_seed']
        for variant in ('pretrained/gated', 'pretrained/all-concat', 'pretrained/norm+att'):
            new = [x for x in new_recs if x['split_seed'] == s and x['tree'] == 'xgb_base'
                   and x['variant'] == variant]
            if not new:
                continue
            d = abs(r['opera_rmse'] - new[0]['opera_rmse'])
            if out['wrong_checkpoint_contrast'] is None or d > out['wrong_checkpoint_contrast']:
                out['wrong_checkpoint_contrast'] = d
    if stale:
        out['wrong_checkpoint_source'] = stale_path.name
    if out['wrong_checkpoint_contrast'] and out['reproducibility_scale']:
        out['discrimination_ratio'] = (out['wrong_checkpoint_contrast']
                                       / out['reproducibility_scale'])
        out['note'] = ('the checkpoint-provenance error shifts the OPERA RMSE about '
                       '%.1f times more than a re-run of the identical configuration, '
                       'so the corrected checkpoint list is the right one'
                       % out['discrimination_ratio'])
    return out


def ci95(vals):
    """95% normal-approximation confidence interval of the mean."""
    n = len(vals)
    mean = st.mean(vals)
    if n < 2:
        return [mean, mean]
    se = st.stdev(vals) / math.sqrt(n)
    return [mean - 1.96 * se, mean + 1.96 * se]


def wilcoxon_p(vals):
    try:
        from scipy import stats as sps
        return float(sps.wilcoxon(vals, alternative='two-sided').pvalue)
    except Exception:
        return None


# Per-cell record of the molecules that had to be dropped from a training
# step because the GPU ran out of memory (written by collect_oom_drops.py).
OOM_DROP_FILES = {
    'corr4ref_steps3000': HERE / 'oom_drops_corr4ref.json',
    'corr5_steps3000': HERE / 'oom_drops_corr5.json',
    'corr6_steps3000': HERE / 'oom_drops_corr6.json',
}
# A split is called usable when fewer than this fraction of its training
# steps lost a molecule.  The threshold is far below the run-to-run
# variability of the pipeline itself, so a usable split is treated as
# protocol-identical to a run on a larger card.
OOM_USABLE_FRACTION = 0.01
NOMINAL_STEPS = 3000


def oom_report(cell):
    """Molecules dropped for lack of GPU memory, per split, for one cell.

    The training driver retries a batch without the offending molecule when
    a single molecule does not fit on the device, so how many molecules fit
    depends on the card the run happened to land on.  A run on a smaller
    card is therefore not protocol-identical to a run on a larger one even
    with the same split, seed, atom budget and step count.
    """
    path = OOM_DROP_FILES.get(cell)
    if not path or not path.exists():
        return None
    d = json.loads(path.read_text(encoding='utf-8'))
    drops = d.get('drops_per_split', {})
    limit = OOM_USABLE_FRACTION * NOMINAL_STEPS
    usable = [int(s) for s, c in drops.items() if c <= limit]
    return dict(source=str(path), gpus=d.get('gpus'),
                drops_per_split=drops, total_drops=d.get('total_drops'),
                usable_threshold_drops=limit,
                usable_splits=usable,
                contaminated_splits=[int(s) for s, c in drops.items()
                                     if c > limit])


def by_split(recs):
    """Map split seed -> record for the final tree and readout."""
    return {r['split_seed']: r for r in pick(recs, FINAL_TREE, FINAL_READOUT)}


def paired_delta(a, b):
    """Paired differences a - b over the common splits."""
    common = sorted(set(a) & set(b))
    out = []
    for s in common:
        out.append(dict(
            split=s,
            d_opera=a[s]['opera_rmse'] - b[s]['opera_rmse'],
            d_s6=a[s]['sampl']['SAMPL6']['rmse'] - b[s]['sampl']['SAMPL6']['rmse'],
            d_s9=a[s]['sampl']['SAMPL9']['rmse'] - b[s]['sampl']['SAMPL9']['rmse']))
    return out, common


def effect_label(mean, p):
    """Qualitative label of a paired effect, used to compare subsets.

    'improved' / 'worsened' require a significant difference (Wilcoxon
    p < 0.05) in the corresponding direction; anything else is 'unchanged'.
    """
    sig = (p is not None and p < 0.05)
    if mean > 0:
        return 'worsened' if sig else 'unchanged'
    if mean < 0:
        return 'improved' if sig else 'unchanged'
    return 'unchanged'


def _ensembles(rs, truth):
    """Mean-prediction ensemble metrics of one cell, same code as the 2x2 cells."""
    out = {}
    for ds in ('SAMPL6', 'SAMPL9'):
        try:
            out[ds] = ensemble(list(rs.values()), ds, truth[ds])
        except Exception as exc:  # noqa: BLE001
            out[ds] = dict(error=str(exc))
    return out


def kappa_extension(cells):
    """Paired comparison of the higher-correlation cells against kappa = 4.

    The pre-declared selection rule covers the 2 x 2 factorial only, so the
    higher-correlation cells are reported here as a separate extension and
    never enter the selection.  Two kappa = 4 references are used: the
    archived cell (the reported recipe) and a re-run of the same recipe,
    which measures how far the pipeline reproduces itself.  The re-run was
    not executed on the card of the archived cell, so its difference from
    the archived cell contains a hardware contribution as well; since the
    new cells are also trained on other cards, that is the quantity the
    comparison has to be read against.
    """
    refs = {}
    for name, path in (
            ('archived_corr4_steps3000', SRC / 'hpo_tree_joint_results.jsonl'),
            ('reference_corr4_steps3000', HERE / 'hpo_tree_corr4ref_3000_results.jsonl')):
        recs = load(path)
        if recs:
            refs[name] = by_split(recs)
    if not refs:
        return dict(status='no kappa=4 reference available')
    truth = sampl_truth()
    out = {'references': {}, 'cells': {}}
    for name, rs in refs.items():
        out['references'][name] = dict(
            n=len(rs),
            ensemble_split_count=len(rs),
            opera=ms([r['opera_rmse'] for r in rs.values()]),
            s6=ms([r['sampl']['SAMPL6']['rmse'] for r in rs.values()]),
            s9=ms([r['sampl']['SAMPL9']['rmse'] for r in rs.values()]),
            ensemble=_ensembles(rs, truth))
    for cell, (path, prov) in EXT_CELL_FILES.items():
        recs = load(path)
        if not recs:
            continue
        cs = by_split(recs)
        # The kappa=4 reference re-run is measured on the splits on which it
        # is protocol-identical to the archived cell; it can never reach ten
        # splits, because the splits that were trained on the smaller card
        # lost molecules to the out-of-memory retry and are excluded.  It is
        # therefore reported as a partial reference, not as an incomplete
        # candidate.
        if len(cs) != 10 and cell != 'corr4ref_steps3000':
            out['cells'][cell] = dict(status='incomplete', n=len(cs),
                                      source=str(path), provenance=prov)
            continue
        entry = dict(source=str(path), provenance=prov, n=len(cs),
                     splits=sorted(cs),
                     ensemble_split_count=len(cs),
                     opera=ms([r['opera_rmse'] for r in cs.values()]),
                     s6=ms([r['sampl']['SAMPL6']['rmse'] for r in cs.values()]),
                     s9=ms([r['sampl']['SAMPL9']['rmse'] for r in cs.values()]),
                     ensemble=_ensembles(cs, truth),
                     oom_drops=oom_report(cell),
                     vs={})
        for rname, rs in refs.items():
            # The reference cell compared with itself is a tautology.
            if cell == 'corr4ref_steps3000' and rname == 'reference_corr4_steps3000':
                continue
            d, common = paired_delta(cs, rs)
            vs = {}
            for key in ('d_opera', 'd_s6', 'd_s9'):
                v = [x[key] for x in d]
                pv = wilcoxon_p(v)
                vs[key] = dict(n=len(v), mean=st.mean(v),
                               sd=st.stdev(v) if len(v) > 1 else 0.0,
                               ci95=ci95(v), wilcoxon_p=pv,
                               label=effect_label(st.mean(v), pv))
            entry['vs'][rname] = dict(splits=common, **vs)
        # The same comparison restricted to the splits on which the kappa=4
        # re-run is protocol-identical, so that the difference between the
        # cells and the yardstick (the retraining drift of kappa=4 itself)
        # are measured on exactly the same splits.
        rep0 = oom_report('corr4ref_steps3000')
        usable0 = set(rep0['usable_splits']) if rep0 else set()
        if usable0:
            sub = {s: r for s, r in cs.items() if s in usable0}
            d2, common2 = paired_delta(sub, refs['archived_corr4_steps3000'])
            if d2:
                entry['vs_archived_on_drift_splits'] = dict(
                    splits=common2,
                    **{k: dict(n=len(d2),
                               mean=st.mean([x[k] for x in d2]),
                               wilcoxon_p=wilcoxon_p([x[k] for x in d2]))
                       for k in ('d_opera', 'd_s6', 'd_s9')})
        out['cells'][cell] = entry
    # --- retraining drift measured on the training records themselves ------
    # The reference sweep does not exist until the reference cell is trained
    # and swept, but the training records do, and they carry the same metric
    # on both sides (the gated readout fitted with XGB on the OPERA split).
    ref_train = HERE / 'v7d_corr4ref_3000_results.jsonl'
    arch_train = SRC / 'v7d_corr4_results.jsonl'
    if ref_train.exists() and arch_train.exists():
        rep = oom_report('corr4ref_steps3000')
        usable = set(rep['usable_splits']) if rep else None
        all_ref = {r['split_seed']: r for r in load(ref_train)
                   if 'error' not in r}
        ta = {s: r for s, r in all_ref.items()
              if usable is None or s in usable}
        tb = {r['split_seed']: r for r in load(arch_train) if 'error' not in r}
        if ta and tb:
            def _tm(r):
                return (((r.get('opera') or {}).get('pretrained/gated') or {})
                        .get('xgb') or {}).get('rmse')
            common = sorted(set(ta) & set(tb))
            vals = [(_tm(ta[s]), _tm(tb[s])) for s in common]
            vals = [(x, y) for x, y in vals if x is not None and y is not None]
            if vals:
                d_opera = [x - y for x, y in vals]
                out['corr4_retrain_drift_training'] = dict(
                    metric='OPERA RMSE, gated readout, XGB, training record',
                    splits=[s for (s, _) in zip(common, vals)],
                    n=len(vals),
                    mean_d_opera=st.mean(d_opera),
                    sd=st.stdev(d_opera) if len(d_opera) > 1 else 0.0,
                    max_abs=max(abs(x) for x in d_opera),
                    per_split=[dict(split=s, reference=x, archived=y,
                                    delta=x - y) for s, (x, y) in zip(common, vals)],
                    excluded_splits=(sorted(set(all_ref) - set(ta))
                                    if usable is not None else []),
                    excluded_drop_counts=({s: (rep['drops_per_split'].get(str(s))
                                               if rep else None)
                                          for s in sorted(set(all_ref) - set(ta))}
                                         if usable is not None else {}),
                    oom_drops=rep)

    if len(refs) == 2:
        a = refs['reference_corr4_steps3000']
        b = refs['archived_corr4_steps3000']
        rep = oom_report('corr4ref_steps3000')
        usable = set(rep['usable_splits']) if rep else None
        dropped = sorted(set(a) - usable) if usable is not None else []
        if usable is not None:
            a = {s: r for s, r in a.items() if s in usable}
        d, common = paired_delta(a, b)
        drift = {}
        for key in ('d_opera', 'd_s6', 'd_s9'):
            v = [x[key] for x in d]
            drift[key] = dict(n=len(v), mean=st.mean(v),
                              # The typical size of the difference a re-run
                              # produces.  The signed mean alone is not usable
                              # as a yardstick: the per-split drifts of a
                              # metric can cancel and leave a mean near zero.
                              mean_abs=sum(abs(x) for x in v) / len(v),
                              sd=st.stdev(v) if len(v) > 1 else 0.0,
                              max_abs=max(abs(x) for x in v), ci95=ci95(v),
                              wilcoxon_p=wilcoxon_p(v))
        out['corr4_retrain_drift'] = dict(
            splits=common,
            excluded_splits=dropped,
            exclusion_reason=('splits whose training dropped oversized '
                               'molecules for lack of GPU memory, so they are '
                               'not protocol-identical to the archived cell'),
            oom_drops=rep, **drift)
    return out


def kappa_verdict(ext):
    """Decide whether a higher correlation order is actually better than kappa=4.

    Two conditions must both hold before a difference is called an
    improvement:

      1. it is statistically separated from the archived kappa=4 cell
         (Wilcoxon p < 0.05 on the paired per-split differences), and
      2. its magnitude is larger than the retraining drift of kappa=4
         itself, i.e. larger than the difference the pipeline produces when
         the SAME recipe is trained a second time.

    Condition 2 is what makes the statement a statement about kappa rather
    than about the run: the drift is measured with the same regressor and
    the same readout, on the same splits, as the comparison it judges.
    """
    out = {'rule': ('a difference counts only if it is significant '
                    '(Wilcoxon p < 0.05) AND larger in magnitude than the '
                    'kappa=4 retraining drift measured with the same '
                    'regressor and readout on the same splits'),
           'cells': {}}
    drift = ext.get('corr4_retrain_drift')
    drift_train = ext.get('corr4_retrain_drift_training')
    if drift:
        out['drift_same_ruler'] = {
            'metric': ('the kappa=4 re-run minus the archived kappa=4 cell, '
                       'same regressor and readout, same splits'),
            'splits': drift.get('splits'),
            'excluded_splits': drift.get('excluded_splits'),
            **{k: drift.get(k) for k in ('d_opera', 'd_s6', 'd_s9')},
        }
    if drift_train:
        out['drift_training_records'] = {
            'metric': drift_train.get('metric'),
            'splits': drift_train.get('splits'),
            'n': drift_train.get('n'),
            'mean_d_opera': drift_train.get('mean_d_opera'),
            'sd': drift_train.get('sd'),
            'max_abs': drift_train.get('max_abs'),
            'excluded_splits': drift_train.get('excluded_splits'),
        }
    for cell, e in ext.get('cells', {}).items():
        if cell == 'corr4ref_steps3000':
            continue
        if e.get('status') == 'incomplete':
            out['cells'][cell] = dict(status='incomplete', n=e.get('n'))
            continue
        vs_full = e.get('vs', {}).get('archived_corr4_steps3000')
        vs_sub = e.get('vs_archived_on_drift_splits')
        vs = vs_full or vs_sub
        if not vs:
            continue
        entry = {'n': vs.get('n'), 'splits': vs.get('splits'), 'metrics': {}}
        for key, label in (('d_opera', 'OPERA'), ('d_s6', 'SAMPL6'),
                           ('d_s9', 'SAMPL9')):
            d = vs.get(key)
            if not d:
                continue
            band = None
            band_mean = None
            band_source = None
            if drift and drift.get(key):
                # The yardstick is the typical size of the difference the
                # pipeline produces when the SAME recipe is trained again.
                # It is the mean absolute drift, not the signed mean: the
                # per-split drifts of a metric can cancel, and a signed
                # mean near zero would wrongly make every difference look
                # larger than the drift.
                band_mean = drift[key].get('mean_abs')
                if band_mean is None:
                    band_mean = drift[key].get('mean')
                    band_mean = abs(band_mean) if band_mean is not None else None
                band = band_mean
                band_source = ('same-ruler sweep drift (mean absolute shift of '
                               'the kappa=4 re-run against the archived '
                               'kappa=4 cell)')
            elif key == 'd_opera' and drift_train:
                band_mean = drift_train.get('mean_d_opera')
                band = abs(band_mean) if band_mean is not None else None
                band_source = 'training-record drift (fallback; the sweep-level drift is not available yet)'
            # Both the significance test and the magnitude use the
            # paired differences over every common split of the cell and the
            # archived kappa=4 cell, which is the same basis as every other
            # paired comparison in this campaign.  The drift is only the
            # threshold the magnitude has to clear; it is measured on the
            # splits where the kappa=4 re-run is protocol-identical, and the
            # comparison restricted to those splits is reported alongside as
            # a diagnostic.
            mean = d.get('mean')
            p = d.get('wilcoxon_p')
            if vs_full and vs_full.get(key):
                mean = vs_full[key].get('mean')
                p = vs_full[key].get('wilcoxon_p')
            mean_for_band = mean
            mean_on_drift_splits = None
            if vs_sub and vs_sub.get(key):
                mean_on_drift_splits = vs_sub[key].get('mean')
            sig = p is not None and p < 0.05
            beyond = None
            if band is not None and mean_for_band is not None:
                beyond = abs(mean_for_band) > band
            if sig and beyond and mean_for_band < 0:
                call = 'improved beyond the retraining drift'
            elif sig and beyond and mean_for_band > 0:
                call = 'worsened beyond the retraining drift'
            elif sig and not beyond:
                call = 'significant but within the retraining drift'
            elif beyond and mean_for_band < 0:
                call = 'larger than the retraining drift but not significant'
            else:
                call = 'not separated from kappa=4'
            entry['metrics'][key] = dict(
                dataset=label, mean=mean, wilcoxon_p=p,
                mean_on_drift_splits=mean_on_drift_splits,
                drift_band=band, drift_band_mean=band_mean,
                drift_band_source=band_source,
                drift_band_max_abs=(drift.get(key, {}) or {}).get('max_abs')
                if drift else None,
                significant=sig, beyond_drift=beyond, call=call)
        calls = [m['call'] for m in entry['metrics'].values()]
        entry['overall'] = (
            'better than kappa=4' if calls
            and all(c.startswith('improved') for c in calls)
            else 'worse than kappa=4' if calls
            and all(c.startswith('worsened') for c in calls)
            else 'not separated from kappa=4')
        out['cells'][cell] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'finalminimax_summary.json'))
    ap.add_argument('--allow-missing', action='store_true',
                    help='write the summary even if some cells are incomplete')
    args = ap.parse_args()

    truth = sampl_truth()
    cells = {}
    for name, (path, prov) in CELL_FILES.items():
        recs = load(path)
        cells[name] = dict(records=recs, path=str(path), provenance=prov)

    out = {'truth': truth, 'criterion': {
        'regressor': FINAL_TREE, 'readout': FINAL_READOUT,
        'primary': 'mean OPERA test RMSE over ten retraining splits',
        'tiebreak': 'within one pooled SD: SAMPL6 mean RMSE, then SAMPL9 mean RMSE',
        'note': 'mean-prediction (ensemble) metrics are reported but do not decide the winner',
    }, 'cells': {}}

    for name, c in cells.items():
        recs = c['records']
        entry = {'source': c['path'], 'provenance': c['provenance'],
                 'n_records': len(recs), 'kappa': CELL_LABEL[name][0],
                 'pretraining_steps': int(CELL_LABEL[name][1]), 'trees': {}}
        for tree in TREES:
            for variant in READOUTS:
                s = sweep(recs, tree, variant)
                if s:
                    entry['trees']['%s|%s' % (tree, variant)] = s
        out['cells'][name] = entry

    # ---- ensemble (mean prediction over the ten splits) for every complete cell
    out['ensembles'] = {}
    for name, c in cells.items():
        rs = pick(c['records'], FINAL_TREE, FINAL_READOUT)
        if len(rs) == 10:
            out['ensembles'][name] = {
                'SAMPL6': ensemble(rs, 'SAMPL6', truth['SAMPL6']),
                'SAMPL9': ensemble(rs, 'SAMPL9', truth['SAMPL9']),
            }

    # ---- equivalence check of the new corr=3/900 sweep
    out['equivalence_corr3_900'] = check_equivalence(cells['corr3_steps900']['records'])

    # ---- selection
    ranked = []
    for name, c in cells.items():
        rs = pick(c['records'], FINAL_TREE, FINAL_READOUT)
        if len(rs) != 10:
            continue
        ranked.append(dict(
            cell=name,
            opera=st.mean([r['opera_rmse'] for r in rs]),
            opera_sd=st.stdev([r['opera_rmse'] for r in rs]),
            s6=st.mean([r['sampl']['SAMPL6']['rmse'] for r in rs]),
            s9=st.mean([r['sampl']['SAMPL9']['rmse'] for r in rs]),
            n=len(rs)))
    out['ranking'] = ranked
    selection = None
    if ranked:
        best = sorted(ranked, key=lambda r: (r['opera'], r['s6'], r['s9']))[0]
        # apply the one-pooled-SD tie-break rule against every other cell
        pool = []
        for r in ranked:
            pool.append(r['opera_sd'] ** 2 * (r['n'] - 1))
        pooled_sd = math.sqrt(sum(pool) / sum((r['n'] - 1) for r in ranked))
        tied = [r for r in ranked if r['opera'] <= best['opera'] + pooled_sd]
        chosen = sorted(tied, key=lambda r: (r['s6'], r['s9'], r['opera']))[0]
        selection = dict(chosen=chosen['cell'], primary_best=best['cell'],
                         pooled_sd=pooled_sd, tied_cells=[r['cell'] for r in tied],
                         rule='lowest mean OPERA RMSE; ties within one pooled SD broken by SAMPL6 then SAMPL9')
    out['selection'] = selection

    # ---- paired comparison of every cell against the selected recipe
    out['paired_vs_selected'] = {}
    if selection:
        sel = selection['chosen']
        sel_recs = cells[sel]['records']
        selmap = {r['split_seed']: r for r in pick(sel_recs, FINAL_TREE, FINAL_READOUT)}
        for name, c in cells.items():
            if name == sel:
                continue
            pairs = []
            for r in pick(c['records'], FINAL_TREE, FINAL_READOUT):
                s = r['split_seed']
                b = selmap.get(s)
                if b is None:
                    continue
                pairs.append(dict(
                    split=s,
                    d_opera=r['opera_rmse'] - b['opera_rmse'],
                    d_s6=r['sampl']['SAMPL6']['rmse'] - b['sampl']['SAMPL6']['rmse'],
                    d_s9=r['sampl']['SAMPL9']['rmse'] - b['sampl']['SAMPL9']['rmse']))
            if not pairs:
                continue
            entry = dict(n=len(pairs))
            for key in ('d_opera', 'd_s6', 'd_s9'):
                v = [p[key] for p in pairs]
                entry[key] = ms(v)
                entry[key + '_wilcoxon_p'] = wilcoxon_p(v)
                entry[key + '_ci95'] = ci95(v)
            out['paired_vs_selected'][name] = entry

    # ---- phys9 ten splits, paired against the selected recipe
    phys9 = load(HERE / 'phys9_results.jsonl')
    base_recs = cells[selection['chosen']]['records'] if selection else cells['corr4_steps3000']['records']
    base = {r['split_seed']: r for r in pick(base_recs, FINAL_TREE, FINAL_READOUT)}
    paired = []
    for r in phys9:
        s = r['split_seed']
        if 'error' in r or s not in base:
            continue
        b = base[s]
        paired.append(dict(
            split=s,
            phys9_opera=r['opera']['xgb']['rmse'], base_opera=b['opera_rmse'],
            d_opera=r['opera']['xgb']['rmse'] - b['opera_rmse'],
            phys9_s6=r['sampl']['SAMPL6']['rmse'], base_s6=b['sampl']['SAMPL6']['rmse'],
            d_s6=r['sampl']['SAMPL6']['rmse'] - b['sampl']['SAMPL6']['rmse'],
            phys9_s9=r['sampl']['SAMPL9']['rmse'], base_s9=b['sampl']['SAMPL9']['rmse'],
            d_s9=r['sampl']['SAMPL9']['rmse'] - b['sampl']['SAMPL9']['rmse']))
    out['phys9'] = dict(n_records=len(phys9),
                        splits=sorted(r['split_seed'] for r in phys9),
                        baseline=selection['chosen'] if selection else 'corr4_steps3000',
                        paired=paired)
    if paired:
        for key in ('d_opera', 'd_s6', 'd_s9'):
            v = [p[key] for p in paired]
            out['phys9'][key] = ms(v)
            out['phys9'][key + '_wilcoxon_p'] = wilcoxon_p(v)
        # absolute performance of the physical-weight arm (mean +- SD over splits)
        for key in ('d_opera', 'd_s6', 'd_s9'):
            v = [p[key] for p in paired]
            out['phys9'][key + '_ci95'] = ci95(v)
        out['phys9']['abs'] = {
            'opera': ms([p['phys9_opera'] for p in paired]),
            's6': ms([p['phys9_s6'] for p in paired]),
            's9': ms([p['phys9_s9'] for p in paired]),
            'base_opera': ms([p['base_opera'] for p in paired]),
            'base_s6': ms([p['base_s6'] for p in paired]),
            'base_s9': ms([p['base_s9'] for p in paired]),
        }
        out['phys9']['per_split'] = [
            dict(split=p['split'], opera=p['phys9_opera'], s6=p['phys9_s6'],
                 s9=p['phys9_s9'], base_opera=p['base_opera'],
                 base_s6=p['base_s6'], base_s9=p['base_s9'],
                 d_opera=p['d_opera'], d_s6=p['d_s6'], d_s9=p['d_s9'])
            for p in paired]
        # --- subset check: the original seven splits vs the three added ones ---
        # The first seven splits were completed in the original run and the
        # last three were added later, so the manuscript compares the two
        # groups.  The comparison is computed here rather than written by hand
        # so that the sentence cannot contradict the archived statistics.
        old = [p for p in paired if p['split'] < ORIGINAL_SPLITS]
        if len(old) >= 3 and len(old) < len(paired):
            sub = dict(n=len(old), splits=sorted(p['split'] for p in old))
            for key in ('d_opera', 'd_s6', 'd_s9'):
                v = [p[key] for p in old]
                sub[key] = ms(v)
                sub[key + '_wilcoxon_p'] = wilcoxon_p(v)
                sub[key + '_label'] = effect_label(
                    sub[key]['mean'], sub[key + '_wilcoxon_p'])
                out['phys9'][key + '_label'] = effect_label(
                    out['phys9'][key]['mean'],
                    out['phys9'][key + '_wilcoxon_p'])
            sub['labels'] = {k: sub[k + '_label'] for k in
                             ('d_opera', 'd_s6', 'd_s9')}
            sub['labels_full'] = {k: out['phys9'][k + '_label'] for k in
                                  ('d_opera', 'd_s6', 'd_s9')}
            sub['same_qualitative_outcome'] = (
                sub['labels'] == sub['labels_full'])
            out['phys9']['subset_first7'] = sub

    # ---- correlation-order extension (reported separately, never selected on)
    out['kappa_extension'] = kappa_extension(cells)
    out['kappa_verdict'] = kappa_verdict(out['kappa_extension'])

    incomplete = [n for n, c in cells.items()
                  if len(pick(c['records'], FINAL_TREE, FINAL_READOUT)) != 10]
    out['incomplete_cells'] = incomplete

    Path(args.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('wrote', args.out)
    print()
    print('%-16s %6s %6s %6s %6s %6s %6s %6s' % ('cell', 'n', 'OPERA', 'sd', 'S6', 'S9', 'ensS6', 'ensS9'))
    for name, c in cells.items():
        rs = pick(c['records'], FINAL_TREE, FINAL_READOUT)
        if not rs:
            print('%-16s (no records)' % name)
            continue
        op = st.mean([r['opera_rmse'] for r in rs])
        ops = st.stdev([r['opera_rmse'] for r in rs]) if len(rs) > 1 else 0.0
        s6 = st.mean([r['sampl']['SAMPL6']['rmse'] for r in rs])
        s9 = st.mean([r['sampl']['SAMPL9']['rmse'] for r in rs])
        ens = out['ensembles'].get(name)
        e6 = format(ens['SAMPL6']['rmse'], '.4f') if ens else '-'
        e9 = format(ens['SAMPL9']['rmse'], '.4f') if ens else '-'
        print('%-16s %6d %6.4f %6.4f %6.4f %6.4f %6s %6s' % (name, len(rs), op, ops, s6, s9, e6, e9))
    print()
    print('equivalence corr3/900 vs archived randinit:',
          'reproducibility scale =',
          format(out['equivalence_corr3_900']['reproducibility_scale'] or 0.0, '.2e'),
          'over', len(out['equivalence_corr3_900']['compared_splits']), 'comparisons;',
          'wrong-checkpoint contrast =',
          format(out['equivalence_corr3_900']['wrong_checkpoint_contrast'] or 0.0, '.2e'),
          '; discrimination ratio =',
          format(out['equivalence_corr3_900']['discrimination_ratio'] or 0.0, '.1f'))
    print('selection:', json.dumps(out['selection']))
    print('phys9:', out['phys9']['n_records'], 'records, splits', out['phys9']['splits'],
          'baseline', out['phys9']['baseline'])
    if incomplete and not args.allow_missing:
        print('WARNING: incomplete cells:', incomplete)


if __name__ == '__main__':
    main()
