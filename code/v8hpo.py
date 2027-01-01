"""v8 structural HPO: hidden_irreps x n_radial x cutoff grid.

Everything else is fixed to the current best recipe
`corr4_ckpt|xgb_l2n2400|gated` (see model_results_summary.csv):
  n_layers 4, radial_hidden 256, radial_basis bessel, pooling gated,
  correlation 4, pretraining 3000 steps (Adam cosine 1e-3 -> 1e-5,
  batch 32, early stop patience 6 evals), k=3 conformers, weight init
  seed = split_seed + 1, descriptor variant = gated, tree = XGBRegressor
  (n_estimators 2400, lr 0.01, depth 7, subsample 0.8, colsample 0.8,
  random_state 0).

Grid (18 configs):
  hidden_irreps : 128x0e+128x1o+128x2e, 256x0e+256x1o+256x2e
  n_radial      : 16, 32, 64
  cutoff        : 3.5, 4.0, 5.0

Protocol (project HPO convention): 3-split screening first (splits 0-2,
paired against the corr4|xgb_l2n2400|gated baseline on the same splits),
the winner is then completed to 10 splits with --only + --splits 0..9.

Outputs
-------
    v8hpo_results.jsonl   one record per (config, split); finished
                          records are skipped on rerun (resume)

Usage
-----
    python -u v8hpo.py --device cuda --backend e3nn
    python -u v8hpo.py --only 256ch_nr32_cut4.0 --splits 0 1 2 3 4 5 6 7 8 9
"""

import os
import argparse
import hashlib
import json
import sys
import time
import traceback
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
from train_logp_v4 import regression_metrics, release_cuda
from train_logp_v7c import (
    ATOM_CAP,
    LogPHeadsV6,
    _sanitize_desc,
    config_key,
    extract_descriptors,
    pretrain,
    readouts_for,
    scale_atom_budget_v6,
)
from train_eval_v7d_10split import build_ctx, build_splits

# ---------------------------------------------------------------------
# grid + fixed recipe (must match corr4_ckpt|xgb_l2n2400|gated)
# ---------------------------------------------------------------------

GRID = {
    "hidden_irreps": [
        "128x0e + 128x1o + 128x2e",
        "256x0e + 256x1o + 256x2e",
    ],
    "n_radial": [16, 32, 64, 128],
    "cutoff": [3.5, 4.0, 5.0],
}

FIXED = {
    "n_layers": 4,
    "radial_hidden": 256,
    "radial_basis": "bessel",
    "pooling": "gated",
    "correlation": 4,
}

XGB_PARAMS = dict(
    n_estimators=2400,
    learning_rate=0.01,
    max_depth=7,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=0,
    n_jobs=-1,
)

VARIANT = "gated"          # descriptor variant of the baseline recipe


def cfg_id(hidden_irreps, n_radial, cutoff):
    n_ch = int(hidden_irreps.split("x")[0])
    return f"{n_ch}ch_nr{n_radial}_cut{cutoff}"


def full_cfg(hidden_irreps, n_radial, cutoff):
    return {
        "hidden_irreps": hidden_irreps,
        "n_radial": n_radial,
        "radial_hidden": FIXED["radial_hidden"],
        "cutoff": cutoff,
        "radial_basis": FIXED["radial_basis"],
        "pooling": FIXED["pooling"],
        "correlation": FIXED["correlation"],
    }


def fit_xgb(X_train, y_train):
    from xgboost import XGBRegressor

    mdl = XGBRegressor(**XGB_PARAMS)
    mdl.fit(X_train, y_train)
    return mdl


def run_config_split(cid, cfg, split_seed, ctx, args):
    """Full pipeline for one (config, split). Raises on failure."""

    t0 = time.time()
    init_seed = split_seed + 1
    torch.manual_seed(init_seed)

    train_idx, test_idx, fit_idx, val_idx = build_splits(
        len(ctx.groups), split_seed
    )
    print(f"\n{'=' * 68}")
    print(f"### {cid} | split {split_seed}: "
          f"train {len(train_idx)} / test {len(test_idx)}")
    print("=" * 68, flush=True)

    model = MACE_Mol(
        hidden_irreps=cfg["hidden_irreps"],
        l_max=2,
        n_radial=cfg["n_radial"],
        n_layers=FIXED["n_layers"],
        cutoff=cfg["cutoff"],
        radial_hidden=FIXED["radial_hidden"],
        radial_basis=FIXED["radial_basis"],
        pooling=FIXED["pooling"],
        correlation=FIXED["correlation"],
        backend=args.backend,
    ).to(ctx.device)

    readouts = readouts_for(FIXED["pooling"])
    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeadsV6(readouts, n_norm, n_scalar).to(ctx.device)

    budget = scale_atom_budget_v6(
        model, ctx.groups, cfg["cutoff"], args.atom_budget,
        ctx.e_ref, ctx.wn_ref,
    )

    n_ch = int(cfg["hidden_irreps"].split("x")[0])
    cap = ATOM_CAP.get(n_ch)
    fit_use, val_use = fit_idx, val_idx
    if cap is not None:
        fit_use = np.array(
            [i for i in fit_idx
             if ctx.groups[i][0][0].shape[0] <= cap], dtype=int)
        val_use = np.array(
            [i for i in val_idx
             if ctx.groups[i][0][0].shape[0] <= cap], dtype=int)
        n_drop = ((len(fit_idx) - len(fit_use))
                  + (len(val_idx) - len(val_use)))
        print(f"  atom cap {cap} ({n_ch} channels): {n_drop} "
              f"oversized molecule(s) excluded from NN pretraining",
              flush=True)

    y_mean, y_std, pretrain_ok = pretrain(
        model, heads, readouts, ctx.groups, ctx.y, ctx.k,
        fit_use, val_use, args.steps, args.batch,
        ctx.device, budget,
    )
    if not pretrain_ok:
        print("  WARNING: pretraining failed in all attempts; "
              "continuing with current weights", flush=True)

    # checkpoint (allows offline tree refits later without retraining)
    ckpt = ctx.here / (
        "best_model_v8_"
        + hashlib.md5(
            (config_key(cfg)
             + f"|split={split_seed}|init={init_seed}"
             f"|steps={args.steps}|k={ctx.k}").encode()
        ).hexdigest()[:8]
        + ".pt"
    )
    torch.save(
        {
            "model": model.state_dict(),
            "heads": heads.state_dict(),
            "readouts": list(readouts),
            "y_mean": y_mean,
            "y_std": y_std,
            "cfg": cfg,
            "split_seed": split_seed,
        },
        ckpt,
    )

    # descriptors: OPERA + SAMPL6/9, gated variant only
    desc = extract_descriptors(
        model, ctx.groups, ctx.k, ctx.device, readouts,
        average=True, atom_budget=budget,
    )
    _sanitize_desc(desc, f"OPERA {cid} split {split_seed}")
    X = desc[VARIANT]

    xgb = fit_xgb(X[train_idx], ctx.y[train_idx])
    opera = regression_metrics(ctx.y[test_idx], xgb.predict(X[test_idx]))
    print(f"  OPERA test {VARIANT:11s}: "
          f"XGB RMSE {opera['rmse']:.4f}  MAE {opera['mae']:.4f}  "
          f"R2 {opera['r2']:.4f}", flush=True)

    sampl_out = {}
    for name, sdata in ctx.sampl.items():
        release_cuda(ctx.device)
        sd = extract_descriptors(
            model, sdata["groups"], ctx.k, ctx.device, readouts,
            average=True, atom_budget=budget,
        )
        _sanitize_desc(sd, name)
        yp = xgb.predict(sd[VARIANT])
        m = {"y": [float(t) for t in sdata["y"]]}
        m["XGB"] = regression_metrics(sdata["y"], yp)
        m["XGB_pred"] = [round(float(t), 4) for t in yp]
        sampl_out[name] = m
        print(f"  {name}: XGB RMSE {m['XGB']['rmse']:.4f}  "
              f"MAE {m['XGB']['mae']:.4f}  R2 {m['XGB']['r2']:.4f}",
              flush=True)

    release_cuda(ctx.device)
    return {
        "cfg_id": cid,
        "cfg": cfg,
        "split_seed": split_seed,
        "init_seed": init_seed,
        "steps": args.steps,
        "k": ctx.k,
        "variant": VARIANT,
        "xgb_params": {kk: vv for kk, vv in XGB_PARAMS.items()},
        "budget": budget,
        "pretrain_ok": bool(pretrain_ok),
        "opera": opera,
        "sampl": sampl_out,
        "ckpt": ckpt.name,
        "time_s": time.time() - t0,
    }


def summarize(records):
    """Mean OPERA/SAMPL per config + paired delta vs the baseline
    (corr4_ckpt|xgb_l2n2400|gated, hpo_tree_joint_results.jsonl)."""

    base = {}
    bfile = HERE / "hpo_tree_joint_results.jsonl"
    if bfile.exists():
        for line in open(bfile):
            r = json.loads(line)
            if (r["tree"] == "xgb_l2n2400"
                    and r["variant"] == f"pretrained/{VARIANT}"):
                base[r["split_seed"]] = r

    agg = {}
    for r in records:
        agg.setdefault(r["cfg_id"], []).append(r)

    rows = []
    for cid, rs in agg.items():
        o = [x["opera"]["rmse"] for x in rs]
        s6 = [x["sampl"]["SAMPL6"]["XGB"]["rmse"] for x in rs]
        s9 = [x["sampl"]["SAMPL9"]["XGB"]["rmse"] for x in rs]
        do = [x["opera"]["rmse"] - base[x["split_seed"]]["opera_rmse"]
              for x in rs if x["split_seed"] in base]
        rows.append((np.mean(o), cid, np.mean(s6), np.mean(s9),
                     np.mean(do) if do else float("nan")))

    rows.sort()
    print(f"\n{'=' * 78}")
    print(f"{'config':22s} {'OPERA':>8s} {'S6':>8s} {'S9':>8s} "
          f"{'dOPERA':>8s} (paired vs corr4|xgb_l2n2400|gated)")
    print("-" * 78)
    for o, cid, s6, s9, do in rows:
        print(f"{cid:22s} {o:8.4f} {s6:8.4f} {s9:8.4f} {do:+8.4f}")
    print("=" * 78, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--layers", type=int, default=FIXED["n_layers"])
    ap.add_argument("--conformers", type=int, default=3)
    ap.add_argument("--atom-budget", type=int, default=2500)
    ap.add_argument("--only", nargs="+", default=[],
                    help="run only configs whose id contains one of these "
                         "substrings (any match)")
    ap.add_argument("--results", default=str(HERE / "v8hpo_results.jsonl"))
    ap.add_argument("--backend", default="e3nn")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    ctx_args = SimpleNamespace(
        csv=args.csv, limit=args.limit, conformers=args.conformers,
        atom_budget=args.atom_budget, backend=args.backend,
        device=args.device, steps=args.steps,
    )
    ctx = build_ctx(ctx_args)

    # resume: finished (config, split) pairs
    done = set()
    results_path = Path(args.results)
    if results_path.exists():
        for line in open(results_path):
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" not in r:
                done.add((r["cfg_id"], r["split_seed"]))

    combos = [
        (ir, nr, cut)
        for ir in GRID["hidden_irreps"]
        for nr in GRID["n_radial"]
        for cut in GRID["cutoff"]
    ]
    if args.only:
        combos = [c for c in combos
                  if any(o in cfg_id(*c) for o in args.only)]
        if not combos:
            sys.exit(f"--only {args.only!r} matches no config")

    for ir, nr, cut in combos:
        cid = cfg_id(ir, nr, cut)
        cfg = full_cfg(ir, nr, cut)
        for s in args.splits:
            if (cid, s) in done:
                print(f"skip {cid} split {s} (done)", flush=True)
                continue
            rec = None
            try:
                rec = run_config_split(cid, cfg, s, ctx, args)
            except Exception:
                print(f"ERROR {cid} split {s}:\n"
                      + traceback.format_exc(), flush=True)
                rec = {"cfg_id": cid, "cfg": cfg, "split_seed": s,
                       "error": traceback.format_exc(limit=3)}
            with open(results_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    # summary over all successful records
    records = []
    if results_path.exists():
        for line in open(results_path):
            if line.strip():
                r = json.loads(line)
                if "error" not in r:
                    records.append(r)
    if records:
        summarize(records)


if __name__ == "__main__":
    main()
