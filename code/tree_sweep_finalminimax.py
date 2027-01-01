# -*- coding: utf-8 -*-
"""Tree/readout sweep over an explicit list of frozen checkpoints (finalminimax).

Same protocol as hpo_tree_sweep.py (identical descriptor extraction, tree
configs and record format); the only change is that checkpoints are located by
an explicit file list and identified from the metadata stored inside each
checkpoint, instead of by a hash of the configuration.
"""
import os
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MACEMOL_DATA_DIR", str(HERE.parent / "data")))
if not (DATA_DIR / "opera.csv").exists():
    DATA_DIR = HERE
CACHE_DIR = Path(os.environ.get("MACEMOL_CACHE_DIR", str(DATA_DIR / "cache")))
sys.path.insert(0, str(HERE / "libs"))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from MACE_Mol import MACE_Mol
from train_logp_v4 import pick_device, regression_metrics, release_cuda
from train_logp_v7c import (
    _sanitize_desc,
    config_key,
    extract_descriptors,
    scale_atom_budget_v6,
)
from eval_v7c_sampl import variant_features
from train_eval_v7d_10split import CFG, VARIANTS, build_ctx, build_splits

XGB_CFGS = {
    "xgb_base": dict(n_estimators=600, learning_rate=0.05, max_depth=7,
                     subsample=0.8, colsample_bytree=0.8),
    "xgb_n300": dict(n_estimators=300, learning_rate=0.05, max_depth=7,
                     subsample=0.8, colsample_bytree=0.8),
    "xgb_n1200": dict(n_estimators=1200, learning_rate=0.05, max_depth=7,
                      subsample=0.8, colsample_bytree=0.8),
    "xgb_lr02n1200": dict(n_estimators=1200, learning_rate=0.02, max_depth=7,
                          subsample=0.8, colsample_bytree=0.8),
    "xgb_lr10": dict(n_estimators=600, learning_rate=0.1, max_depth=7,
                     subsample=0.8, colsample_bytree=0.8),
    "xgb_d5": dict(n_estimators=600, learning_rate=0.05, max_depth=5,
                   subsample=0.8, colsample_bytree=0.8),
    "xgb_d9": dict(n_estimators=600, learning_rate=0.05, max_depth=9,
                   subsample=0.8, colsample_bytree=0.8),
    "xgb_ss10": dict(n_estimators=600, learning_rate=0.05, max_depth=7,
                     subsample=1.0, colsample_bytree=0.8),
    "xgb_cs10": dict(n_estimators=600, learning_rate=0.05, max_depth=7,
                     subsample=0.8, colsample_bytree=1.0),
    "xgb_mcw5": dict(n_estimators=600, learning_rate=0.05, max_depth=7,
                     subsample=0.8, colsample_bytree=0.8, min_child_weight=5),
    "xgb_reg": dict(n_estimators=600, learning_rate=0.05, max_depth=7,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                    reg_alpha=0.1),
    "xgb_l2n2400": dict(n_estimators=2400, learning_rate=0.01, max_depth=7,
                        subsample=0.8, colsample_bytree=0.8),
    "xgb_d9n1200": dict(n_estimators=1200, learning_rate=0.02, max_depth=9,
                        subsample=0.8, colsample_bytree=0.8),
    "xgb_reg2": dict(n_estimators=1200, learning_rate=0.02, max_depth=7,
                     subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                     reg_alpha=0.1),
}
RF_CFGS = {
    "rf_base": dict(n_estimators=300),
    "rf_n1000": dict(n_estimators=1000),
    "rf_d40": dict(n_estimators=300, max_depth=40),
    "rf_leaf2": dict(n_estimators=300, min_samples_leaf=2),
}
ALL_CFGS = {**XGB_CFGS, **RF_CFGS}


def load_model(cfg, ckpt, device):
    model = MACE_Mol(
        hidden_irreps=cfg["hidden_irreps"],
        l_max=2,
        n_radial=cfg["n_radial"],
        n_layers=4,
        cutoff=cfg["cutoff"],
        radial_hidden=cfg["radial_hidden"],
        radial_basis=cfg["radial_basis"],
        pooling=cfg["pooling"],
        correlation=cfg["correlation"],
        backend="e3nn",
    ).to(device)
    model.load_state_dict(ckpt["model"])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-list", required=True,
                    help="text file with one checkpoint path per line")
    ap.add_argument("--splits", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--corr", type=int, default=3)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--conformers", type=int, default=3)
    ap.add_argument("--atom-budget", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--trees", nargs="*",
                    default=["xgb_l2n2400", "xgb_lr02n1200", "xgb_base"],
                    choices=list(ALL_CFGS))
    ap.add_argument("--results", required=True)
    args = ap.parse_args()

    CFG["cutoff"] = 3.5
    CFG["correlation"] = args.corr
    device = pick_device(args.device)

    ctx_args = SimpleNamespace(
        csv=str(DATA_DIR / "opera.csv"), limit=0, conformers=args.conformers,
        atom_budget=args.atom_budget, backend="e3nn",
        device=args.device, steps=args.steps,
    )
    ctx = build_ctx(ctx_args)

    wanted = set(args.splits)
    files = [l.strip() for l in open(args.ckpt_list) if l.strip()]
    picked = {}
    for fp in files:
        blob = torch.load(fp, map_location="cpu", weights_only=False)
        ss = int(blob["split_seed"])
        corr = int(blob["cfg"]["correlation"])
        if corr != args.corr or ss not in wanted:
            print("skip (corr=%d split=%d): %s" % (corr, ss, fp), flush=True)
            continue
        if ss in picked:
            print("duplicate split %d, keeping %s" % (ss, picked[ss]), flush=True)
            continue
        picked[ss] = fp
    missing = sorted(wanted - set(picked))
    if missing:
        raise SystemExit("missing checkpoints for splits: %s" % missing)

    records = []
    for s in args.splits:
        t0 = time.time()
        ckpt_path = picked[s]
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = blob["cfg"]
        readouts = list(blob["readouts"])
        model = load_model(cfg, blob, device)
        budget = scale_atom_budget_v6(
            model, ctx.groups, cfg["cutoff"], args.atom_budget,
            ctx.e_ref, ctx.wn_ref,
        )
        train_idx, test_idx, _, _ = build_splits(len(ctx.groups), s)

        print("\n=== split %d: extracting descriptors (%s) ==="
              % (s, Path(ckpt_path).name), flush=True)
        desc = extract_descriptors(
            model, ctx.groups, ctx.k, device, readouts,
            average=True, atom_budget=budget,
        )
        _sanitize_desc(desc, "OPERA split %d" % s)
        sdesc = {}
        for name, sdata in ctx.sampl.items():
            release_cuda(device)
            d = extract_descriptors(
                model, sdata["groups"], ctx.k, device, readouts,
                average=True, atom_budget=budget,
            )
            _sanitize_desc(d, name)
            sdesc[name] = d
        del model, blob
        torch.cuda.empty_cache()

        for tname in args.trees:
            kind = "rf" if tname.startswith("rf") else "xgb"
            params = ALL_CFGS[tname]
            for v in VARIANTS:
                tv = time.time()
                X = variant_features(desc, v)
                if kind == "rf":
                    from sklearn.ensemble import RandomForestRegressor
                    mdl = RandomForestRegressor(random_state=args.seed,
                                                n_jobs=-1, **params)
                else:
                    from xgboost import XGBRegressor
                    mdl = XGBRegressor(random_state=args.seed, n_jobs=-1,
                                       **params)
                mdl.fit(X[train_idx], ctx.y[train_idx])
                yp = mdl.predict(X[test_idx])
                opera = regression_metrics(ctx.y[test_idx], yp)
                rec = {
                    "split_seed": s, "tree": tname, "kind": kind,
                    "variant": v,
                    "opera_rmse": opera["rmse"], "opera_r2": opera["r2"],
                    "sampl": {},
                }
                for name, sdata in ctx.sampl.items():
                    Xs = variant_features(sdesc[name], v)
                    sp = mdl.predict(Xs)
                    sm = regression_metrics(sdata["y"], sp)
                    rec["sampl"][name] = {
                        "rmse": sm["rmse"], "r2": sm["r2"],
                        "pred": [round(float(t), 4) for t in sp],
                    }
                rec["time_s"] = time.time() - tv
                records.append(rec)
                with open(args.results, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                vname = v.split("/", 1)[1]
                print("  %-14s %-11s: OPERA %.4f | S6 %.4f | S9 %.4f (%.0fs)"
                      % (tname, vname, opera["rmse"],
                         rec["sampl"]["SAMPL6"]["rmse"],
                         rec["sampl"]["SAMPL9"]["rmse"], rec["time_s"]),
                      flush=True)
        del desc, sdesc
        print("split %d done in %.0fs" % (s, time.time() - t0), flush=True)

    agg = {}
    for r in records:
        agg.setdefault((r["tree"], r["variant"]), []).append(r)
    rows = []
    for (tname, v), rs in agg.items():
        n = len(rs)
        rows.append((
            sum(x["opera_rmse"] for x in rs) / n,
            sum(x["sampl"]["SAMPL6"]["rmse"] for x in rs) / n,
            sum(x["sampl"]["SAMPL9"]["rmse"] for x in rs) / n,
            tname, v.split("/", 1)[1], n,
        ))
    rows.sort()
    print("\n" + "=" * 80)
    print("%14s %11s %7s %7s %7s %2s" % ("tree", "variant", "OPERA", "S6", "S9", "n"))
    print("-" * 80)
    for opera, s6, s9, tname, vname, n in rows:
        print("%14s %11s %7.4f %7.4f %7.4f %2d" % (tname, vname, opera, s6, s9, n))
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
