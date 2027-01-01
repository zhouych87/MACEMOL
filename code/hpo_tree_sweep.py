"""Stage-1 HPO: tree-layer hyperparameter sweep on frozen v7d descriptors.

The 10 NN checkpoints (3000 steps, k=3) are fixed; only the RF/XGB layer
is retuned. Descriptors are re-extracted once per split from the saved
checkpoints, then every tree config is fit offline on CPU.

Selection metric: OPERA test RMSE (in-domain). SAMPL6/9 are reported
per config for paired comparison -- never used for selection.

Usage:
  python -u hpo_tree_sweep.py --splits 0 1 2 [--trees xgb_base rf_base]
"""

import os
import argparse
import hashlib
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
    # round-2: pushed along the round-1 winner direction
    # (xgb_lr02n1200: lr 0.02 / 1200 trees / depth 7)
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
    ap.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--conformers", type=int, default=3)
    ap.add_argument("--atom-budget", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--corr", type=int, default=3,
                    help="correlation of the frozen checkpoints")
    ap.add_argument("--trees", nargs="*", default=list(ALL_CFGS),
                    choices=list(ALL_CFGS))
    ap.add_argument("--results",
                    default=str(HERE / "hpo_tree_results.jsonl"))
    args = ap.parse_args()

    CFG["cutoff"] = 3.5          # the frozen checkpoints' config
    CFG["correlation"] = args.corr
    device = pick_device(args.device)

    ctx_args = SimpleNamespace(
        csv=args.csv, limit=args.limit, conformers=args.conformers,
        atom_budget=args.atom_budget, backend="e3nn",
        device=args.device, steps=3000,
    )
    ctx = build_ctx(ctx_args)

    records = []
    for s in args.splits:
        t0 = time.time()
        ckpt = ctx.here / (
            "best_model_v7d_"
            + hashlib.md5(
                (config_key(CFG)
                 + f"|split={s}|init={s + 1}|steps=3000"
                 + (f"|k=3|corr={args.corr}" if args.corr != 3 else "")
                ).encode()
            ).hexdigest()[:8]
            + ".pt"
        )
        if not ckpt.exists():
            print(f"split {s}: {ckpt.name} missing, skipped", flush=True)
            continue
        blob = torch.load(ckpt, map_location="cpu")
        cfg = blob["cfg"]
        readouts = list(blob["readouts"])
        model = load_model(cfg, blob, device)
        budget = scale_atom_budget_v6(
            model, ctx.groups, cfg["cutoff"], args.atom_budget,
            ctx.e_ref, ctx.wn_ref,
        )
        train_idx, test_idx, _, _ = build_splits(len(ctx.groups), s)

        print(f"\n=== split {s}: extracting descriptors "
              f"({ckpt.name}) ===", flush=True)
        desc = extract_descriptors(
            model, ctx.groups, ctx.k, device, readouts,
            average=True, atom_budget=budget,
        )
        _sanitize_desc(desc, f"OPERA split {s}")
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
                    mdl = RandomForestRegressor(
                        random_state=args.seed, n_jobs=-1, **params)
                else:
                    from xgboost import XGBRegressor
                    mdl = XGBRegressor(
                        random_state=args.seed, n_jobs=-1, **params)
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
                print(f"  {tname:14s} {vname:11s}: "
                      f"OPERA {opera['rmse']:.4f} | "
                      f"S6 {rec['sampl']['SAMPL6']['rmse']:.4f} | "
                      f"S9 {rec['sampl']['SAMPL9']['rmse']:.4f} "
                      f"({rec['time_s']:.0f}s)", flush=True)
        del desc, sdesc
        print(f"split {s} done in {time.time() - t0:.0f}s", flush=True)

    # ---- summary: mean over splits per (tree, variant) ----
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
    print(f"\n{'=' * 80}")
    print(f"{'tree':>14} {'variant':>11} {'OPERA':>7} {'S6':>7} {'S9':>7} {'n':>2}")
    print("-" * 80)
    for opera, s6, s9, tname, vname, n in rows:
        print(f"{tname:>14} {vname:>11} {opera:>7.4f} {s6:>7.4f} "
              f"{s9:>7.4f} {n:>2}")
    print(f"{'=' * 80}", flush=True)


if __name__ == "__main__":
    main()
