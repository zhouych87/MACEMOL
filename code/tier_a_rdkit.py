"""
Tier A: RDKit physicochemical descriptors at the tree level.

Motivation
----------
~83% of the SAMPL6 squared error of corr4|xgb_l2n2400|gated comes
from six H-bond donor molecules that are systematically
underpredicted. The NN descriptors carry no explicit donor/polarity
signal, and the NN structure axes are exhausted (n_radial, cutoff,
channels, correlation, conformers). This experiment injects classic
2D descriptors at the TREE level -- no NN retraining needed -- on
the frozen corr4 checkpoints (3000 steps, k=3).

Pre-registered feature list (12, no fishing):
    MolWt, TPSA, NumHDonors, NumHAcceptors, MolLogP (Crippen),
    MolMR, NumRotatableBonds, RingCount, NumAromaticRings,
    FractionCSP3, NumHeteroatoms, formal charge sum

Three XGB variants per split (all xgb_l2n2400, frozen params):
    base          : MACE gated descriptors only (sanity: should
                    reproduce the hpo_tree_joint corr4 records)
    plus_rdkit    : [MACE gated | rdkit12] concatenated   (A1)
    delta_crippen : fit on y - MolLogP, predict pred + MolLogP
                    on the MACE gated features only       (A2)

Protocol: 10 splits, paired per split against `base`; OPERA test is
the primary criterion, SAMPL6/9 reported as paired differences only.

Descriptors are re-extracted once per split from the corr4
checkpoints (the same hash rule as hpo_tree_sweep --corr 4), so the
whole job is ~2h GPU + minutes of CPU tree fitting.

Usage
-----
    python -u tier_a_rdkit.py --device cuda
    python -u tier_a_rdkit.py --device cpu --limit 20 --splits 0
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
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski

from MACE_Mol import MACE_Mol
from train_logp import load_dataset
from train_logp_v3 import load_sAMPL
from train_logp_v4 import (
    pick_device,
    regression_metrics,
    release_cuda,
)
from train_logp_v7c import (
    _sanitize_desc,
    config_key,
    extract_descriptors,
    scale_atom_budget_v6,
)
from eval_v7c_sampl import variant_features
from train_eval_v7d_10split import CFG, build_ctx, build_splits
from phys9_10split import align_kept_smiles

VARIANT = "pretrained/gated"
XGB_PARAMS = {
    "n_estimators": 2400,
    "learning_rate": 0.01,
    "max_depth": 7,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 0,
}
RDKIT_NAMES = [
    "MolWt", "TPSA", "NumHDonors", "NumHAcceptors", "MolLogP",
    "MolMR", "NumRotatableBonds", "RingCount", "NumAromaticRings",
    "FractionCSP3", "NumHeteroatoms", "FormalCharge",
]
ILOGP = RDKIT_NAMES.index("MolLogP")


def rdkit_features(mols, tag):
    """(n_mols, 12) descriptor matrix; fails loudly on non-finite."""

    rows = []
    for mol in mols:
        rows.append([
            Descriptors.MolWt(mol),
            Descriptors.TPSA(mol),
            Lipinski.NumHDonors(mol),
            Lipinski.NumHAcceptors(mol),
            Descriptors.MolLogP(mol),
            Descriptors.MolMR(mol),
            Lipinski.NumRotatableBonds(mol),
            Lipinski.RingCount(mol),
            Lipinski.NumAromaticRings(mol),
            Descriptors.FractionCSP3(mol),
            Lipinski.NumHeteroatoms(mol),
            float(Chem.GetFormalCharge(mol)),
        ])
    X = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(X).all():
        raise RuntimeError(f"{tag}: non-finite RDKit feature")
    return X


def fit_xgb(X, y, seed=0):
    from xgboost import XGBRegressor

    p = dict(XGB_PARAMS)
    p["random_state"] = seed
    return XGBRegressor(
        n_jobs=24, tree_method="hist",
        objective="reg:squarederror", **p,
    ).fit(X, y)


def run_split(s, ctx, ckpt_dir, device, args):
    t0 = time.time()
    ckpt = ckpt_dir / (
        "best_model_v7d_"
        + hashlib.md5(
            (config_key(CFG)
             + f"|split={s}|init={s + 1}|steps=3000|k=3|corr=4"
             ).encode()
        ).hexdigest()[:8]
        + ".pt"
    )
    if not ckpt.exists():
        print(f"split {s}: {ckpt.name} missing, skipped", flush=True)
        return None
    blob = torch.load(ckpt, map_location="cpu")
    cfg = blob["cfg"]
    readouts = list(blob["readouts"])
    model = MACE_Mol(
        hidden_irreps=cfg["hidden_irreps"], l_max=2,
        n_radial=cfg["n_radial"], n_layers=4, cutoff=cfg["cutoff"],
        radial_hidden=cfg["radial_hidden"],
        radial_basis=cfg["radial_basis"], pooling=cfg["pooling"],
        correlation=cfg["correlation"], backend="e3nn",
    ).to(device)
    model.load_state_dict(blob["model"])
    budget = scale_atom_budget_v6(
        model, ctx.groups, cfg["cutoff"], args.atom_budget,
        ctx.e_ref, ctx.wn_ref,
    )
    train_idx, test_idx, _, _ = build_splits(len(ctx.groups), s)

    print(f"\n=== tier A split {s}: extracting ({ckpt.name})",
          flush=True)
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

    # mace gated features + rdkit features (aligned mols)
    Xm = variant_features(desc, VARIANT)
    opera_mols = align_kept_smiles(
        ctx.smiles, ctx.y_csv, ctx.groups, ctx.y, "OPERA"
    )
    R_op = rdkit_features(opera_mols, f"OPERA split {s}")
    s_rdkit = {}
    for name, sdata in ctx.sampl.items():
        rows = load_sAMPL(DATA_DIR / f"{name}_molecules.csv")
        mols = align_kept_smiles(
            [r[0] for r in rows], [r[1] for r in rows],
            sdata["groups"], sdata["y"], name,
        )
        s_rdkit[name] = rdkit_features(mols, name)
    X_plus = np.concatenate([Xm, R_op], axis=1)
    logp = R_op[:, ILOGP]

    def sampl_eval(mdl, Xs_map, logp_add=None):
        out = {}
        for name, sdata in ctx.sampl.items():
            yp = mdl.predict(Xs_map[name])
            if logp_add is not None:
                yp = yp + logp_add[name]
            m = regression_metrics(sdata["y"], yp)
            out[name] = {
                "rmse": m["rmse"], "r2": m["r2"],
                "pred": [round(float(t), 4) for t in yp],
            }
        return out

    Xs_mace, Xs_plus = {}, {}
    for name in ctx.sampl:
        Xs_mace[name] = variant_features(sdesc[name], VARIANT)
        Xs_plus[name] = np.concatenate(
            [Xs_mace[name], s_rdkit[name]], axis=1)
    logp_s = {n: s_rdkit[n][:, ILOGP] for n in ctx.sampl}

    models_out = {}

    # base: mace gated only
    mdl = fit_xgb(Xm[train_idx], ctx.y[train_idx], seed=args.seed)
    models_out["base"] = {
        "opera": regression_metrics(ctx.y[test_idx],
                                    mdl.predict(Xm[test_idx])),
        "sampl": sampl_eval(mdl, Xs_mace),
    }

    # A1 plus_rdkit
    mdl = fit_xgb(X_plus[train_idx], ctx.y[train_idx],
                  seed=args.seed)
    models_out["plus_rdkit"] = {
        "opera": regression_metrics(ctx.y[test_idx],
                                    mdl.predict(X_plus[test_idx])),
        "sampl": sampl_eval(mdl, Xs_plus),
    }

    # A2 delta_crippen: fit on y - MolLogP, add back at predict
    mdl = fit_xgb(Xm[train_idx],
                  ctx.y[train_idx] - logp[train_idx], seed=args.seed)
    models_out["delta_crippen"] = {
        "opera": regression_metrics(
            ctx.y[test_idx],
            mdl.predict(Xm[test_idx]) + logp[test_idx]),
        "sampl": sampl_eval(mdl, Xs_mace, logp_add=logp_s),
    }

    for v, m in models_out.items():
        print(f"  {v:13s} OPERA {m['opera']['rmse']:.4f}  "
              f"S6 {m['sampl']['SAMPL6']['rmse']:.4f}  "
              f"S9 {m['sampl']['SAMPL9']['rmse']:.4f}", flush=True)

    return {
        "cfg_id": "tier_a",
        "split_seed": s,
        "corr": 4,
        "tree": "xgb_l2n2400",
        "xgb_params": XGB_PARAMS,
        "variant": VARIANT,
        "rdkit_feats": RDKIT_NAMES,
        "models": models_out,
        "elapsed_s": round(time.time() - t0, 1),
    }


def summarize(results_path):
    recs = []
    for line in open(results_path):
        line = line.strip()
        if line:
            r = json.loads(line)
            if "error" not in r:
                recs.append(r)
    recs.sort(key=lambda r: r["split_seed"])
    if not recs:
        return

    print(f"\n{'=' * 68}\n### tier A summary ({len(recs)} splits)"
          f"\n{'=' * 68}")
    variants = ["base", "plus_rdkit", "delta_crippen"]
    keys = {"OPERA": ("opera", "rmse"),
            "SAMPL6": ("sampl", "SAMPL6"),
            "SAMPL9": ("sampl", "SAMPL9")}
    mean_rows = {}
    for v in variants:
        row = {}
        for label, (a, b) in keys.items():
            if label == "OPERA":
                vals = [r["models"][v]["opera"]["rmse"] for r in recs]
            else:
                vals = [r["models"][v]["sampl"][b]["rmse"]
                        for r in recs]
            row[label] = np.mean(vals)
        mean_rows[v] = row
        print(f"{v:13s} OPERA {row['OPERA']:.4f}  "
              f"S6 {row['SAMPL6']:.4f}  S9 {row['SAMPL9']:.4f}")

    base = {r["split_seed"]: r["models"]["base"] for r in recs}
    try:
        from scipy.stats import ttest_rel
    except ImportError:
        ttest_rel = None
    for v in variants[1:]:
        for label in ("OPERA", "SAMPL6", "SAMPL9"):
            a, b = [], []
            for r in recs:
                m = r["models"][v]
                mb = base[r["split_seed"]]
                if label == "OPERA":
                    a.append(m["opera"]["rmse"])
                    b.append(mb["opera"]["rmse"])
                else:
                    a.append(m["sampl"][label]["rmse"])
                    b.append(mb["sampl"][label]["rmse"])
            d = np.array(a) - np.array(b)
            tt = (f"p={ttest_rel(a, b).pvalue:.4f}"
                  if ttest_rel is not None else "")
            print(f"  {v} vs base {label:7s}: d {d.mean():+.4f} "
                  f"({int((d < 0).sum())}/{len(d)} better) {tt}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--splits", type=int, nargs="*",
                    default=list(range(10)))
    ap.add_argument("--conformers", type=int, default=3)
    ap.add_argument("--atom-budget", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--results",
                    default=str(HERE / "tier_a_results.jsonl"))
    args = ap.parse_args()

    CFG["cutoff"] = 3.5
    CFG["correlation"] = 4
    device = pick_device(args.device)

    ctx = build_ctx(SimpleNamespace(
        csv=args.csv, limit=args.limit, conformers=args.conformers,
        atom_budget=args.atom_budget, backend="e3nn",
        device=args.device, steps=3000,
    ))

    # keep the aligned csv rows on ctx for rdkit features
    smiles, y_csv = load_dataset(Path(args.csv))
    if args.limit:
        smiles, y_csv = smiles[:args.limit], y_csv[:args.limit]
    ctx.smiles, ctx.y_csv = smiles, y_csv

    done = set()
    if Path(args.results).exists():
        for line in open(args.results):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add(r["split_seed"])
    todo = [s for s in args.splits if s not in done]
    print(f"{len(done)} split(s) on disk; {len(todo)} to run",
          flush=True)

    for s in todo:
        try:
            rec = run_split(s, ctx, ctx.here, device, args)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            rec = {"cfg_id": "tier_a", "split_seed": s,
                   "error": str(e)}
        if rec is not None:
            with open(args.results, "a") as f:
                f.write(json.dumps(rec) + "\n")

    summarize(args.results)


if __name__ == "__main__":
    main()
