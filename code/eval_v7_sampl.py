"""
Evaluate the best v7 grid-search model on SAMPL6 and SAMPL9.

Pipeline
--------
1. read the best config from the final summary of macev7-3717.sout
   (the "BEST config: {...}" line; falls back to v7_hpo_summary.json
   if the sout is missing) and the best seed run for it from
   v7_hpo_results.jsonl,
2. rebuild the MACE_Mol model with the best config, load the saved
   checkpoint (best_model_v7_{hash}.pt),
3. re-extract OPERA descriptors (K-conformer averaged, the same
   readout combination the best XGB variant used), re-fit RF + XGB
   on the OPERA training split (9:1 split as in v7), sanity-check
   against the metrics recorded in the HPO results,
4. embed the SAMPL6 / SAMPL9 molecules (k=3 conformers), extract
   the same descriptors, predict with the re-fitted tree models AND
   with the end-to-end heads, and report RMSE / MAE / R^2 + scatter
   plots.

Outputs
-------
    sampl{6,9}_v7_{XGB,RF}_pred.png
    v7_sampl_results.json
    console summary (incl. comparison with the v3 run)

Usage
-----
    python eval_v7_sampl.py --device cuda --backend e3nn
    python eval_v7_sampl.py --device cpu --limit 200   # smoke test
"""

import os
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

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
from train_logp import load_dataset, embed_3d
from train_logp_v3 import load_sAMPL
from train_logp_v4 import (
    REF_CUTOFF,
    build_or_load_cache,
    edges_per_atom,
    pick_device,
    plot_scatter,
    regression_metrics,
    release_cuda,
)
from train_logp_v7 import (
    LogPHeadsV6,
    config_key,
    extract_descriptors,
    predict_readouts,
    readouts_for,
    scale_atom_budget_v6,
)


def best_config_from_sout(path):
    """Parse 'BEST config: {...}' (+ the XGB reference line after it).

    Returns (cfg, ref) with ref = {'variant', 'rmse', 'r2', 'mae'}
    or (None, None) if the summary is not in the file.
    """

    text = path.read_text(encoding="utf-8", errors="replace")

    m = re.search(r"BEST config: (\{.*?\})\s*\n", text)
    if m is None:
        return None, None
    cfg = ast.literal_eval(m.group(1))

    ref = None
    m2 = re.search(
        r"XGB (\S+)\s+RMSE ([\d.]+).*?R\^2 ([\d.]+)\s+MAE ([\d.]+)",
        text[m.end():m.end() + 500],
    )
    if m2:
        ref = {
            "variant": m2.group(1),
            "rmse": float(m2.group(2)),
            "r2": float(m2.group(3)),
            "mae": float(m2.group(4)),
        }
    return cfg, ref


def variant_features(desc, variant):
    """Concatenate descriptor blocks following the HPO variant name.

    variant is "phase/name" with name in {norm, gated, attention,
    norm+att, all-concat}; all-concat concatenates every readout in
    the model's readout order (same as in train_logp_v7.run_config).
    """

    name = variant.split("/", 1)[1]
    if name == "all-concat":
        parts = list(desc.keys())
    elif name == "norm+att":
        parts = ["norm", "attention"]
    else:
        parts = [name]
    return np.concatenate([desc[p] for p in parts], axis=1)


def fit_models(X_train, y_train, seed=0):
    """RF + XGB with the same hyperparameters as the HPO pipeline
    (train_logp_v4.fit_trees). Returns the fitted models."""

    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor

    rf = RandomForestRegressor(
        n_estimators=300, random_state=seed, n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    xgb = XGBRegressor(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)

    return rf, xgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--test-size", type=float, default=0.1,
                        help="must match the v7 training split (0.1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--atom-budget", type=int, default=2500,
                        help="base budget; scaled per model like in "
                             "the v7 training (weight_numel / edge "
                             "density)")
    parser.add_argument("--backend", default="e3nn",
                        choices=["e3nn", "cueq"],
                        help="must match the backend the checkpoint "
                             "was trained with (e3nn for the "
                             "macev7-3717 run)")
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda if available), 'cuda', 'cpu'")
    parser.add_argument("--sout", default="macev7-3717.sout",
                        help="sout file holding the final v7 summary")
    args = parser.parse_args()

    k = args.conformers
    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # -------------------------------------------------------------
    # 1. best config from the sout summary (+ best run from jsonl)
    # -------------------------------------------------------------

    sout_path = HERE / args.sout
    best_cfg, sout_ref = (None, None)
    if sout_path.exists():
        best_cfg, sout_ref = best_config_from_sout(sout_path)
    if best_cfg is None:
        print(f"[fallback] no 'BEST config' in {sout_path.name}; "
              f"reading v7_hpo_summary.json", flush=True)
        with open(HERE / "v7_hpo_summary.json") as f:
            summary = json.load(f)
        best_cfg = summary["top15"][0]["cfg"]
    print(f"best config (from {sout_path.name}):\n{best_cfg}", flush=True)
    if sout_ref:
        print(f"sout reference: XGB {sout_ref['variant']}  "
              f"RMSE {sout_ref['rmse']:.4f}  R^2 {sout_ref['r2']:.4f}  "
              f"MAE {sout_ref['mae']:.4f}", flush=True)

    key = config_key(best_cfg)

    best_rec = None
    with open(HERE / "v7_hpo_results.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if config_key(rec["cfg"]) == key and "best_xgb" in rec:
                if (best_rec is None
                        or rec["best_xgb"]["rmse"]
                        < best_rec["best_xgb"]["rmse"]):
                    best_rec = rec
    assert best_rec is not None, "best config not found in results"

    seed_run = best_rec["init_seed"]
    variant = best_rec["best_xgb"]["variant"]
    opera_ref = best_rec["best_xgb"]
    print(f"best run: init_seed={seed_run}, variant={variant}, "
          f"OPERA test RMSE {opera_ref['rmse']:.4f} "
          f"R^2 {opera_ref['r2']:.4f} MAE {opera_ref['mae']:.4f}",
          flush=True)

    # -------------------------------------------------------------
    # 2. rebuild model + heads, load checkpoint
    # -------------------------------------------------------------

    ckpt_path = HERE / (
        "best_model_v7_"
        + hashlib.md5(
            (key + f"|seed={seed_run}").encode()
        ).hexdigest()[:8]
        + ".pt"
    )
    if not ckpt_path.exists():
        avail = sorted(p.name for p in HERE.glob("best_model_v7_*.pt"))
        raise FileNotFoundError(
            f"checkpoint {ckpt_path.name} not found "
            f"({len(avail)} best_model_v7_*.pt files present)"
        )
    print(f"loading checkpoint {ckpt_path.name} ...", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if config_key(ckpt["cfg"]) != key:
        print("WARNING: checkpoint cfg differs from the sout best "
              "cfg; rebuilding with the checkpoint cfg", flush=True)
        best_cfg = ckpt["cfg"]

    model = MACE_Mol(
        hidden_irreps=best_cfg["hidden_irreps"],
        l_max=2,
        n_radial=best_cfg["n_radial"],
        n_layers=args.layers,
        cutoff=best_cfg["cutoff"],
        radial_hidden=best_cfg["radial_hidden"],
        radial_basis=best_cfg["radial_basis"],
        pooling=best_cfg["pooling"],
        correlation=best_cfg["correlation"],
        backend=args.backend,
    ).to(device)

    readouts = tuple(ckpt.get("readouts")
                     or readouts_for(best_cfg["pooling"]))
    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeadsV6(readouts, n_norm, n_scalar).to(device)

    model.load_state_dict(ckpt["model"])
    heads.load_state_dict(ckpt["heads"])
    y_mean, y_std = ckpt["y_mean"], ckpt["y_std"]
    model.eval()
    heads.eval()
    print(f"checkpoint loaded (y_mean {y_mean:.4f}, "
          f"y_std {y_std:.4f})", flush=True)

    # -------------------------------------------------------------
    # 3. OPERA descriptors -> re-fit trees on the training split
    # -------------------------------------------------------------

    print("loading opera.csv ...", flush=True)
    smiles, y = load_dataset(Path(args.csv))
    if args.limit:
        smiles, y = smiles[:args.limit], y[:args.limit]

    groups, y = build_or_load_cache(
        smiles, y, k,
        cache_name=(f"conformers_opera_k{k}"
                    + (f"_limit{args.limit}" if args.limit else "")
                    + ".npz")
    )

    from sklearn.model_selection import train_test_split

    all_idx = np.arange(len(groups))
    train_idx, test_idx = train_test_split(
        all_idx, test_size=args.test_size, random_state=args.seed
    )

    # same budget scaling as in training (the best model is the
    # largest one; unscaled 2500 atoms/micro-batch would OOM)
    ref_model = MACE_Mol()   # 32x0e + 32x1o + 32x2e defaults
    wn_ref = ref_model.blocks[0].radial_to_weights[-1].out_features
    del ref_model
    e_ref = edges_per_atom(groups, REF_CUTOFF)
    budget = scale_atom_budget_v6(
        model, groups, best_cfg["cutoff"], args.atom_budget, e_ref,
        wn_ref,
    )

    print(f"extracting OPERA descriptors "
          f"(readouts {readouts}, {k} conformers averaged) ...",
          flush=True)
    desc_opera = extract_descriptors(
        model, groups, k, device, readouts, average=True,
        atom_budget=budget,
    )
    X_opera = variant_features(desc_opera, variant)
    print(f"OPERA feature matrix ({variant}): {X_opera.shape}",
          flush=True)

    print("re-fitting RF + XGB on the OPERA training split ...",
          flush=True)
    rf, xgb = fit_models(
        X_opera[train_idx], y[train_idx], seed=args.seed
    )

    # sanity check: OPERA test metrics must match the HPO record
    opera_rf = regression_metrics(
        y[test_idx], rf.predict(X_opera[test_idx])
    )
    opera_xgb = regression_metrics(
        y[test_idx], xgb.predict(X_opera[test_idx])
    )
    print(f"OPERA test (re-fitted): XGB RMSE {opera_xgb['rmse']:.4f} "
          f"R^2 {opera_xgb['r2']:.4f} | RF RMSE "
          f"{opera_rf['rmse']:.4f} R^2 {opera_rf['r2']:.4f}",
          flush=True)
    print(f"OPERA test (recorded) : XGB RMSE {opera_ref['rmse']:.4f} "
          f"R^2 {opera_ref['r2']:.4f}", flush=True)
    if abs(opera_xgb["rmse"] - opera_ref["rmse"]) > 0.02:
        print("WARNING: re-fitted OPERA RMSE differs from the "
              "recorded one by > 0.02; check --test-size / --seed / "
              "--backend / --layers against the v7 run", flush=True)

    # -------------------------------------------------------------
    # 4. SAMPL6 / SAMPL9 external tests
    # -------------------------------------------------------------

    results = {
        "cfg": best_cfg,
        "init_seed": seed_run,
        "variant": variant,
        "ckpt": ckpt_path.name,
        "budget": budget,
        "opera_ref": opera_ref,
        "opera_refit": {"xgb": opera_xgb, "rf": opera_rf},
        "sampl": {},
    }

    for name in ("SAMPL6", "SAMPL9"):
        csv_path = DATA_DIR / f"{name}_molecules.csv"
        if not csv_path.exists():
            print(f"{name}: {csv_path} not found, skipped",
                  flush=True)
            continue

        print(f"\n{'=' * 60}")
        print(f"external test: {name}")
        print("=" * 60, flush=True)

        rows = load_sAMPL(csv_path)
        print(f"{len(rows)} molecules loaded", flush=True)

        # embed k conformers (same scheme as the OPERA cache)
        sgroups, sy = [], []
        for smi, logp in rows:
            confs = []
            for c in range(k):
                out = embed_3d(smi, seed=42 + c)
                if out is None:
                    break
                confs.append(
                    (torch.from_numpy(out[0]).long(),
                     torch.from_numpy(out[1]))
                )
            if len(confs) == k:
                sgroups.append(confs)
                sy.append(logp)
            else:
                print(f"  WARNING: could not embed {smi}; skipped",
                      flush=True)
        sy = np.asarray(sy, dtype=np.float64)
        print(f"kept {len(sgroups)}/{len(rows)} molecules",
              flush=True)

        release_cuda(device)
        desc = extract_descriptors(
            model, sgroups, k, device, readouts, average=True,
            atom_budget=budget,
        )
        X = variant_features(desc, variant)

        out = {}
        for mlname, mdl in (("XGB", xgb), ("RF", rf)):
            y_pred = mdl.predict(X)
            m = regression_metrics(sy, y_pred)
            out[mlname] = m
            print(f"{mlname} ({variant}, {X.shape[1]} dims): "
                  f"RMSE {m['rmse']:.4f}  MAE {m['mae']:.4f}  "
                  f"R^2 {m['r2']:.4f}", flush=True)
            plot_scatter(
                sy, y_pred, m,
                f"{name}: {mlname} ({variant}) predicted vs "
                f"experimental logP (n={len(sy)})",
                HERE / f"{name.lower()}_v7_{mlname}_pred.png",
            )

        # end-to-end heads (K-conformer averaged, denormalized)
        head_pred = predict_readouts(
            model, heads, readouts, sgroups, list(range(len(sgroups))),
            k, device, atom_budget=budget,
        )
        for r, pred in head_pred.items():
            m = regression_metrics(
                sy, pred.numpy() * y_std + y_mean
            )
            out[f"e2e_{r}"] = m
            print(f"e2e head={r:9s}: RMSE {m['rmse']:.4f}  "
                  f"MAE {m['mae']:.4f}  R^2 {m['r2']:.4f}",
                  flush=True)

        results["sampl"][name] = out

    with open(HERE / "v7_sampl_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nresults saved: v7_sampl_results.json", flush=True)

    # -------------------------------------------------------------
    # comparison with the v3 run (32ch gaussian, cutoff 5, n_radial 8)
    # -------------------------------------------------------------

    print("\n" + "=" * 72)
    print("v7 best model vs v3 (old) on the external sets "
          "(XGB descriptor route / best e2e head)")
    print("-" * 72)
    v3_ref = {
        "SAMPL6": {"xgb": (0.5624, 0.2879), "e2e": (0.4491, 0.5461)},
        "SAMPL9": {"xgb": (1.0085, 0.7974), "e2e": (1.2574, 0.6850)},
    }
    for name in ("SAMPL6", "SAMPL9"):
        if name not in results["sampl"]:
            continue
        r = results["sampl"][name]
        xgb_m = r["XGB"]
        e2e = {kk: v for kk, v in r.items() if kk.startswith("e2e_")}
        best_e2e = min(e2e.values(), key=lambda m: m["rmse"]) \
            if e2e else None
        v3 = v3_ref.get(name)
        line = (f"{name}: v7 XGB {xgb_m['rmse']:.4f} "
                f"(R2 {xgb_m['r2']:.4f})")
        if best_e2e:
            line += (f" | v7 e2e {best_e2e['rmse']:.4f} "
                     f"(R2 {best_e2e['r2']:.4f})")
        if v3:
            line += (f"  ||  v3 XGB {v3['xgb'][0]:.4f} "
                     f"(R2 {v3['xgb'][1]:.4f}), "
                     f"e2e {v3['e2e'][0]:.4f} (R2 {v3['e2e'][1]:.4f})")
        print(line, flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
