"""
phys9 experiment: OPT3D atomic weights as extra atom features.

Motivation
----------
~83% of the SAMPL6 squared error of the current best model
(corr4|xgb_l2n2400|gated, S6 RMSE 0.307) comes from six H-bond donor
molecules that are systematically underpredicted. The NN only sees
coordinates + atomic numbers, so donor polarity is an implicit
variable it must infer from 14k molecules. OPT3D (J. Mater. Inf.
2025, 5, 4) tabulates nine carbon-normalized atomic weights
(U unity / M mass / V vdW volume / P polarizability / E
electronegativity / C Gasteiger charge / IP ionization potential /
IS Kier-Hall intrinsic state / RC reciprocal covalent radius); the
Gasteiger column is molecular-context dependent, so a phenol oxygen
differs from an ether oxygen -- exactly the signal the donor bias
is missing.

Change vs the corr4 baseline (the ONLY change)
----------------------------------------------
* MACE_Mol built with n_phys=9; the nine OPT3D weights are
  concatenated to the learned species embedding before input_linear
  (Linear(32+9 -> scalar dim)). Everything else identical:
  128x0e+128x1o+128x2e, n_radial 16, radial_hidden 256, cutoff 3.5,
  bessel, gated pooling, correlation 4, 4 layers, 3000 pretrain
  steps (Adam cosine 1e-3 -> 1e-5, batch 32, patience-6 early
  stop), k=3 conformers, init seed = split_seed+1, XGB l2n2400
  (2400 trees / lr 0.01 / depth 7 / subsample 0.8 / colsample 0.8)
  on the pretrained/gated descriptor variant.

Protocol
--------
10 splits directly (3-split screens were wrong three times in this
project), paired against the corr4+l2n2400|gated baseline records in
hpo_tree_joint_results.jsonl. OPERA test RMSE is the primary
criterion; SAMPL6/9 are reported as paired differences only.

phys features are deterministic: element tables + Gasteiger charges
+ E-state indices computed from the SMILES with the same
MolFromSmiles -> AddHs pipeline that built the conformer cache, so
atom i of the phys matrix is atom i of the cached (Z, pos). The
alignment is verified per molecule (Z-sequence + exact logP match)
and the script refuses to guess on mismatch. Columns are
standardized with OPERA-global mean/std (fixed, not learned; applied
identically to SAMPL).

Outputs
-------
    phys9_results.jsonl        one record per split (resume-safe:
                               errored splits are retried, finished
                               ones skipped)
    best_model_phys9_<hash>.pt per split

Usage
-----
    python phys9_10split.py --device cuda
    python phys9_10split.py --device cpu --limit 40 --steps 6
        # smoke test
"""

import os
import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MACEMOL_DATA_DIR", str(HERE.parent / "data")))
if not (DATA_DIR / "opera.csv").exists():
    DATA_DIR = HERE
CACHE_DIR = Path(os.environ.get("MACEMOL_CACHE_DIR", str(DATA_DIR / "cache")))
sys.path.insert(0, str(HERE / "libs"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "opt3d"))

import numpy as np
import torch
from rdkit import Chem

from opt3d import atom_weight_matrix  # noqa: E402  (opt3d/opt3d.py)
from MACE_Mol import MACE_Mol  # noqa: E402
from train_logp import load_dataset  # noqa: E402
from train_logp_v3 import load_sAMPL  # noqa: E402
from train_logp_v4 import regression_metrics, release_cuda  # noqa: E402
from train_logp_v7c import (  # noqa: E402
    LogPHeadsV6,
    _sanitize_desc,
    config_key,
    extract_descriptors,
    pretrain,
    readouts_for,
    scale_atom_budget_v6,
)
from eval_v7c_sampl import variant_features  # noqa: E402
from train_eval_v7d_10split import build_ctx, build_splits  # noqa: E402

# the corr4|xgb_l2n2400|gated baseline config (frozen)
CFG = {
    "hidden_irreps": "128x0e + 128x1o + 128x2e",
    "n_radial": 16,
    "radial_hidden": 256,
    "cutoff": 3.5,
    "radial_basis": "bessel",
    "pooling": "gated",
    "correlation": 4,
}
N_PHYS = 9
VARIANT = "pretrained/gated"
XGB_PARAMS = {
    "n_estimators": 2400,
    "learning_rate": 0.01,
    "max_depth": 7,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 0,
}


# ---------------------------------------------------------------------
# phys features
# ---------------------------------------------------------------------

def align_kept_smiles(smiles, y_csv, groups, y_cache, tag):
    """Two-pointer alignment of the csv rows onto the cache-kept
    groups (embed_3d drops molecules; the cache keeps the rest in
    order). A dropped molecule is skipped on Z-sequence mismatch;
    ambiguity against a same-formula isomer is ruled out by also
    requiring the exact logP float to match. Returns AddHs mols."""

    kept = []
    gi = 0
    for smi, yi in zip(smiles, y_csv):
        if gi >= len(groups):
            break
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mol = Chem.AddHs(mol)
        Z = np.array(
            [a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64
        )
        Zg = groups[gi][0][0].numpy()
        if (Z.shape == Zg.shape and (Z == Zg).all()
                and float(y_cache[gi]) == float(yi)):
            kept.append(mol)
            gi += 1
    if gi != len(groups):
        raise RuntimeError(
            f"{tag}: aligned {gi}/{len(groups)} groups against the "
            "csv -- refusing to guess; inspect the conformer cache"
        )
    return kept


def phys_raw(mols):
    """Per-molecule (n_atoms, 9) raw OPT3D weight matrices."""

    raw = []
    for mol in mols:
        n = mol.GetNumAtoms()
        if n < 2:
            # atom_weight_matrix needs >= 2 atoms; single-atom
            # molecules get a zero row (the U column etc. carry no
            # information there anyway)
            raw.append(np.zeros((n, 9), dtype=np.float64))
            continue
        raw.append(
            np.asarray(atom_weight_matrix(mol), dtype=np.float64)
        )
    return raw


def attach_phys(ctx, args):
    """Build ctx.phys / ctx.sphys (+ stats) for the OPERA cache and
    the SAMPL sets, aligned molecule-by-molecule with ctx.groups."""

    smiles, y_csv = load_dataset(Path(args.csv))
    if args.limit:
        smiles, y_csv = smiles[:args.limit], y_csv[:args.limit]
    opera_mols = align_kept_smiles(
        smiles, y_csv, ctx.groups, ctx.y, "OPERA"
    )
    opera_raw = phys_raw(opera_mols)
    allw = np.concatenate(opera_raw)
    mu = allw.mean(axis=0)
    sd = np.where(allw.std(axis=0) < 1e-8, 1.0, allw.std(axis=0))
    ctx.phys = [(w - mu) / sd for w in opera_raw]
    ctx.phys_mu = mu.tolist()
    ctx.phys_sd = sd.tolist()
    print(f"  OPERA phys9: {len(opera_raw)} molecules, "
          f"{allw.shape[0]} atoms standardized", flush=True)

    ctx.sphys = {}
    for name, sdata in ctx.sampl.items():
        rows = load_sAMPL(DATA_DIR / f"{name}_molecules.csv")
        mols = align_kept_smiles(
            [r[0] for r in rows], [r[1] for r in rows],
            sdata["groups"], sdata["y"], name,
        )
        ctx.sphys[name] = [
            (w - mu) / sd for w in phys_raw(mols)
        ]
        print(f"  {name} phys9: {len(mols)} molecules", flush=True)


# ---------------------------------------------------------------------
# split pipeline
# ---------------------------------------------------------------------

def fit_xgb(X, y, seed=0):
    from xgboost import XGBRegressor

    p = dict(XGB_PARAMS)
    p["random_state"] = seed
    return XGBRegressor(
        n_jobs=24, tree_method="hist",
        objective="reg:squarederror", **p,
    ).fit(X, y)


def run_split(split_seed, ctx, args):
    """Full pipeline for one OPERA split with the phys9 model."""

    t0 = time.time()
    train_idx, test_idx, fit_idx, val_idx = build_splits(
        len(ctx.groups), split_seed
    )
    init_seed = split_seed + 1
    torch.manual_seed(init_seed)
    print(f"\n{'=' * 68}\n### phys9 split {split_seed}: train "
          f"{len(train_idx)} / test {len(test_idx)}\n{'=' * 68}",
          flush=True)

    model = MACE_Mol(
        hidden_irreps=CFG["hidden_irreps"],
        l_max=2,
        n_radial=CFG["n_radial"],
        n_layers=4,
        cutoff=CFG["cutoff"],
        radial_hidden=CFG["radial_hidden"],
        radial_basis=CFG["radial_basis"],
        pooling=CFG["pooling"],
        correlation=CFG["correlation"],
        backend=args.backend,
        n_phys=N_PHYS,
    ).to(ctx.device)

    readouts = readouts_for(CFG["pooling"])
    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeadsV6(readouts, n_norm, n_scalar).to(ctx.device)

    budget = scale_atom_budget_v6(
        model, ctx.groups, CFG["cutoff"], args.atom_budget,
        ctx.e_ref, ctx.wn_ref,
    )

    y_mean, y_std, pretrain_ok = pretrain(
        model, heads, readouts, ctx.groups, ctx.y, ctx.k,
        fit_idx, val_idx, args.steps, args.batch,
        ctx.device, budget, phys_map=ctx.phys,
    )
    if not pretrain_ok:
        print("  WARNING: pretraining failed in all attempts; "
              "continuing with current weights", flush=True)

    ckpt = ctx.here / (
        "best_model_phys9_"
        + hashlib.md5(
            (config_key(CFG)
             + f"|split={split_seed}|init={init_seed}"
             f"|steps={args.steps}|k={ctx.k}|phys=concat9").encode()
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
            "cfg": CFG,
            "split_seed": split_seed,
            "n_phys": N_PHYS,
            "phys_mu": ctx.phys_mu,
            "phys_sd": ctx.phys_sd,
        },
        ckpt,
    )

    desc = extract_descriptors(
        model, ctx.groups, ctx.k, ctx.device, readouts,
        average=True, atom_budget=budget, phys_map=ctx.phys,
    )
    _sanitize_desc(desc, f"OPERA split {split_seed}")

    sdesc = {}
    for name, sdata in ctx.sampl.items():
        release_cuda(ctx.device)
        d = extract_descriptors(
            model, sdata["groups"], ctx.k, ctx.device, readouts,
            average=True, atom_budget=budget, phys_map=ctx.sphys[name],
        )
        _sanitize_desc(d, name)
        sdesc[name] = d

    X = variant_features(desc, VARIANT)
    xgb = fit_xgb(X[train_idx], ctx.y[train_idx], seed=args.seed)
    opera = {
        "xgb": regression_metrics(
            ctx.y[test_idx], xgb.predict(X[test_idx]))
    }
    print(f"  OPERA test xgb RMSE {opera['xgb']['rmse']:.4f}",
          flush=True)

    sampl_out = {}
    for name, sdata in ctx.sampl.items():
        Xs = variant_features(sdesc[name], VARIANT)
        yp = xgb.predict(Xs)
        m = regression_metrics(sdata["y"], yp)
        sampl_out[name] = {
            "rmse": m["rmse"],
            "r2": m["r2"],
            "pred": [round(float(t), 4) for t in yp],
        }
        print(f"  {name} RMSE {m['rmse']:.4f}", flush=True)

    return {
        "cfg_id": "phys9",
        "cfg": CFG,
        "split_seed": split_seed,
        "steps": args.steps,
        "k": ctx.k,
        "n_phys": N_PHYS,
        "xgb_params": XGB_PARAMS,
        "variant": VARIANT,
        "opera": opera,
        "sampl": sampl_out,
        "y_mean": float(y_mean),
        "y_std": float(y_std),
        "elapsed_s": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------
# summary: paired vs the corr4+l2n2400|gated baseline
# ---------------------------------------------------------------------

def _base_opera(r):
    """OPERA RMSE of a baseline record, flat or nested.

    The joint baseline archive stores OPERA flat (\"opera_rmse\"), while the
    phys9 records store it nested (\"opera\"->\"xgb\"->\"rmse\").  Accept
    either spelling so that the paired test never depends on which writer
    produced the baseline.
    """
    v = r.get("opera_rmse")
    if v is None:
        v = ((r.get("opera") or {}).get("xgb") or {}).get("rmse")
    return v


def _base_sampl(r, dataset):
    """SAMPL RMSE of a baseline record, flat or nested."""
    sm = r.get("sampl") or {}
    v = sm.get(dataset)
    if isinstance(v, dict):
        v = v.get("rmse")
    if v is None:
        v = r.get(dataset.lower() + "_rmse")
    return v


def summarize(results_path):
    recs = []
    for line in open(results_path):
        line = line.strip()
        if line:
            recs.append(json.loads(line))
    ok = {r["split_seed"]: r for r in recs if "error" not in r}

    base = {}
    jp = Path(os.environ.get("MACEMOL_RESULTS_ROOT", str(DATA_DIR / "results"))) / "hpo_tree_joint_results.jsonl"
    if jp.exists():
        for line in open(jp):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if (r.get("tree") == "xgb_l2n2400"
                    and r.get("variant") == "pretrained/gated"):
                base[r["split_seed"]] = r

    print(f"\n{'=' * 68}\n### phys9 summary "
          f"({len(ok)} splits on disk)\n{'=' * 68}")
    print(f"{'split':>5s} {'OPERA':>8s} {'dOPERA':>8s} "
          f"{'S6':>8s} {'dS6':>8s} {'S9':>8s} {'dS9':>8s}")
    for s in sorted(ok):
        r = ok[s]
        b = base.get(s, {})
        print(f"{s:5d} {r['opera']['xgb']['rmse']:8.4f} "
              f"{r['opera']['xgb']['rmse'] - _base_opera(b):8.4f} "
              f"{r['sampl']['SAMPL6']['rmse']:8.4f} "
              f"{r['sampl']['SAMPL6']['rmse'] - _base_sampl(b, 'SAMPL6'):8.4f} "
              f"{r['sampl']['SAMPL9']['rmse']:8.4f} "
              f"{r['sampl']['SAMPL9']['rmse'] - _base_sampl(b, 'SAMPL9'):8.4f}")

    common = sorted(set(ok) & set(base))
    if len(common) >= 3:
        try:
            from scipy.stats import ttest_rel
            have_t = True
        except ImportError:
            have_t = False
        for key, get_phys, get_base in (
            ("OPERA", lambda r: r["opera"]["xgb"]["rmse"], _base_opera),
            ("SAMPL6", lambda r: r["sampl"]["SAMPL6"]["rmse"],
             lambda r: _base_sampl(r, "SAMPL6")),
            ("SAMPL9", lambda r: r["sampl"]["SAMPL9"]["rmse"],
             lambda r: _base_sampl(r, "SAMPL9")),
        ):
            # keep only the splits where BOTH sides carry the metric
            pairs = [(get_phys(ok[s]), get_base(base[s]))
                     for s in common
                     if get_base(base[s]) is not None
                     and get_phys(ok[s]) is not None]
            if len(pairs) < 3:
                print(f"  {key:7s} only {len(pairs)} paired split(s); "
                      f"test skipped")
                continue
            a = [x[0] for x in pairs]
            b = [x[1] for x in pairs]
            d = np.array(a) - np.array(b)
            tt = (f"p={ttest_rel(a, b).pvalue:.4f}" if have_t
                  else "")
            print(f"  {key:7s} mean {np.mean(a):.4f} vs base "
                  f"{np.mean(b):.4f}  d {d.mean():+.4f} "
                  f"({int((d < 0).sum())}/{len(d)} better) {tt}")


# ---------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--conformers", type=int, default=3)
    p.add_argument("--atom-budget", type=int, default=2500)
    p.add_argument("--splits", type=int, nargs="+",
                   default=list(range(10)))
    p.add_argument("--backend", default="e3nn",
                   choices=["e3nn", "cueq"])
    p.add_argument("--device", default="auto")
    p.add_argument("--results",
                   default=str(HERE / "phys9_results.jsonl"))
    p.add_argument("--summarize-only", action="store_true",
                   help="recompute the paired summary from an existing "
                        "results file and exit without training")
    args = p.parse_args()

    if args.summarize_only:
        summarize(args.results)
        return

    ctx = build_ctx(args)
    attach_phys(ctx, args)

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
    print(f"{len(done)} split(s) already on disk; "
          f"{len(todo)} to run", flush=True)

    for s in todo:
        try:
            rec = run_split(s, ctx, args)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            rec = {"cfg_id": "phys9", "split_seed": s,
                   "error": str(e)}
        with open(args.results, "a") as f:
            f.write(json.dumps(rec) + "\n")

    summarize(args.results)


if __name__ == "__main__":
    main()
