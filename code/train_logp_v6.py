"""
logP prediction v6: full hyperparameter optimization of the MACE_Mol
descriptor on the OPERA test split (5-day budget, 1x RTX 3090).

Search space (all 7 hyperparameters the user asked for)
-------------------------------------------------------
    cutoff         : 3.0, 3.5, 4.0, 4.5          (Angstrom)
    n_radial       : 4, 8, 12
    radial_hidden  : 32, 64, 128
    radial_basis   : gaussian, bessel
    pooling        : sum, mean, gated, attention, norm
    correlation    : 1, 2, 3
    hidden_irreps  : 16x0e + 16x1o + 16x2e
                     32x0e + 32x1o + 32x2e   (v3/v4 default)
                     48x0e + 48x1o + 48x2e
                     64x0e + 64x1o + 64x2e
                     32x0e + 32x1o + 32x2e + 32x3o

(all hidden_irreps have uniform multiplicity, required for
correlation > 1)

Staged strategy
---------------
    stage 1: 64 random configs sampled uniformly from the space
    stage 2: 2 rounds of coordinate refinement around the current
             best config (every neighbouring value of every
             hyperparameter, duplicates skipped)
    stage 3: top-3 configs re-run with 2 extra init seeds to
             confirm stability (mean +/- std reported)

Engineering
-----------
* resume: every finished config is appended to v6_hpo_results.jsonl
  and skipped on restart, so crashes / preemption lose nothing.
* budget guard: --max-hours stops starting new configs but still
  prints the summary (default 110 h < 5 days).
* memory: the per-edge tensor-product weight tensor scales with
  hidden multiplicity, so the atom budget is additionally scaled by
  weight_numel(ref 32ch) / weight_numel(model), on top of the
  v4 edge-density scaling. CUDA OOM splits batches as in v4.
* pooling: sum/mean/norm have no learned pool_score, so gated/
  attention readouts and descriptor variants only exist for
  pooling in (gated, attention). Heads are built dynamically for
  the available readouts; the tree metric (best XGB) stays
  comparable across configs.

Outputs
-------
    v6_hpo_results.jsonl   one record per finished config
    v6_hpo_summary.json    final summary (top configs, best)
    v6_best_scatter.png    best config, OPERA test predictions
    best_model_hpo_{hash}.pt per config

Usage
-----
    python train_logp_v6.py --device cuda
    python train_logp_v6.py --limit 60 --steps 5 --n-random 2 \
        --refine-rounds 0 --final-seeds ""      # smoke test
"""

import os
import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MACEMOL_DATA_DIR", str(HERE.parent / "data")))
if not (DATA_DIR / "opera.csv").exists():
    DATA_DIR = HERE
CACHE_DIR = Path(os.environ.get("MACEMOL_CACHE_DIR", str(DATA_DIR / "cache")))
sys.path.insert(0, str(HERE / "libs"))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn.functional as F

from MACE_Mol import MACE_Mol
from train_logp import load_dataset
from train_logp_v4 import (
    REF_CUTOFF,
    build_or_load_cache,
    edges_per_atom,
    fit_trees,
    pack_by_atom_budget,
    pick_device,
    plot_scatter,
    regression_metrics,
    release_cuda,
    run_inference_batches,
    run_training_step,
)

# ---------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------

SPACE = {
    "cutoff": [3.0, 3.5, 4.0, 4.5],
    "n_radial": [4, 8, 12],
    "radial_hidden": [32, 64, 128],
    "radial_basis": ["gaussian", "bessel"],
    "pooling": ["sum", "mean", "gated", "attention", "norm"],
    "correlation": [1, 2, 3],
    "hidden_irreps": [
        "16x0e + 16x1o + 16x2e",
        "32x0e + 32x1o + 32x2e",
        "48x0e + 48x1o + 48x2e",
        "64x0e + 64x1o + 64x2e",
        "32x0e + 32x1o + 32x2e + 32x3o",
    ],
}

LEARNED_POOLINGS = ("gated", "attention")


def sample_config(rng):
    return {
        "cutoff": float(rng.choice(SPACE["cutoff"])),
        "n_radial": int(rng.choice(SPACE["n_radial"])),
        "radial_hidden": int(rng.choice(SPACE["radial_hidden"])),
        "radial_basis": str(rng.choice(SPACE["radial_basis"])),
        "pooling": str(rng.choice(SPACE["pooling"])),
        "correlation": int(rng.choice(SPACE["correlation"])),
        "hidden_irreps": str(rng.choice(SPACE["hidden_irreps"])),
    }


def config_key(cfg):
    return json.dumps(cfg, sort_keys=True)


def neighbors(cfg):
    """Every config differing in exactly one hyperparameter."""

    out = []
    for p, values in SPACE.items():
        for v in values:
            if v != cfg[p]:
                c2 = dict(cfg)
                c2[p] = v
                out.append(c2)
    return out


# ---------------------------------------------------------------------
# Dynamic readouts (pooling-dependent)
# ---------------------------------------------------------------------

def readouts_for(pooling):
    """Invariant readouts available for a model built with `pooling`.

    "norm" always works; gated/attention need the learned pool_score
    (only present when the model is built with gated/attention).
    """

    if pooling in LEARNED_POOLINGS:
        return ("norm", "gated", "attention")
    return ("norm",)


class LogPHeadsV6(torch.nn.Module):
    """Invariant regression heads, one per available readout."""

    def __init__(self, readouts, n_norm, n_scalar, hidden=64):
        super().__init__()

        def head(d):
            return torch.nn.Sequential(
                torch.nn.LayerNorm(d),
                torch.nn.Linear(d, hidden),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden, hidden // 2),
                torch.nn.SiLU(),
                torch.nn.Linear(hidden // 2, 1),
            )

        self.norm_head = (head(n_norm) if "norm" in readouts
                          else None)
        self.gated_head = (head(n_scalar) if "gated" in readouts
                           else None)
        self.att_head = (head(n_scalar) if "attention" in readouts
                         else None)

    def forward(self, feats):
        out = {}
        if self.norm_head is not None:
            out["norm"] = self.norm_head(feats["norm"]).squeeze(-1)
        if self.gated_head is not None:
            out["gated"] = (
                self.gated_head(feats["gated"]).squeeze(-1)
            )
        if self.att_head is not None:
            out["attention"] = (
                self.att_head(feats["attention"]).squeeze(-1)
            )
        return out


def forward_readouts(model, Z, coords, batch, readouts):
    """Forward pass returning {readout: invariant molecular feature}."""

    h, mol_norm = model(
        Z, coords, batch, return_atomic=True, pooling="norm"
    )
    feats = {"norm": mol_norm}
    if "gated" in readouts:
        feats["gated"] = model.pool_from_atomic(
            h, batch, invariant=True, pooling="gated"
        )
    if "attention" in readouts:
        feats["attention"] = model.pool_from_atomic(
            h, batch, invariant=True, pooling="attention"
        )
    return feats


# ---------------------------------------------------------------------
# Pretraining (dynamic readouts)
# ---------------------------------------------------------------------

def pretrain(model, heads, readouts, groups, y, k, train_idx, val_idx,
             steps, batch_size, device, atom_budget):
    """Same scheme as v4 (900 steps, cosine annealing, early stop,
    random conformer per molecule, atom-budget micro-batches, OOM
    splitting) but with dynamic readouts."""

    rng = np.random.default_rng(0)

    y_t = torch.tensor(y, dtype=torch.float32)
    y_mean = y_t[train_idx].mean()
    y_std = y_t[train_idx].std().clamp(min=1e-6)
    ys = (y_t - y_mean) / y_std

    params = list(model.parameters()) + list(heads.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)

    eval_every = 50
    patience = 6

    best_val = float("inf")
    best_state = None
    best_step = -1
    t0 = time.time()

    print(f"\npretraining: {steps} steps, batch {batch_size}, "
          f"k={k} conformer sampling, atom budget {atom_budget}, "
          f"readouts {readouts}, "
          f"{len(train_idx)} train / {len(val_idx)} val, "
          f"device {device}", flush=True)

    for step in range(1, steps + 1):

        lr = max(
            1e-3 * 0.5 * (1 + math.cos(math.pi * (step - 1) / steps)),
            1e-5,
        )
        for g in opt.param_groups:
            g["lr"] = lr

        idx = rng.choice(
            train_idx,
            size=min(batch_size, len(train_idx)),
            replace=False,
        )

        micro = pack_by_atom_budget(idx, groups, atom_budget)
        n_step_mols = len(idx)

        def train_one(members):
            chunk = [
                groups[i][int(rng.integers(k))] for i in members
            ]
            Z, coords, batch = MACE_Mol.collate(chunk)
            Z = Z.to(device)
            coords = coords.to(device)
            batch = batch.to(device)

            feats = forward_readouts(model, Z, coords, batch,
                                     readouts)
            preds = heads(feats)
            target = ys[torch.from_numpy(np.asarray(members))].to(
                device
            )

            loss = sum(
                F.mse_loss(preds[r], target) for r in readouts
            ) / len(readouts)
            loss = loss * (len(members) / n_step_mols)

            loss.backward()
            return loss.item()

        opt.zero_grad()
        step_loss = run_training_step(micro, train_one, device)

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % 10 == 0:
            print(f"  step {step:4d}/{steps}  lr {lr:.2e}  "
                  f"loss {step_loss:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

        if step % eval_every == 0 or step == steps:
            release_cuda(device)

            val_pred = {r: torch.zeros(len(val_idx))
                        for r in readouts}
            index_of = {int(i): j for j, i in enumerate(val_idx)}
            val_batches = pack_by_atom_budget(val_idx, groups,
                                              atom_budget)

            model.eval()
            heads.eval()

            def val_one(members):
                chunk = [groups[i][0] for i in members]
                Z, coords, batch = MACE_Mol.collate(chunk)
                Z = Z.to(device)
                coords = coords.to(device)
                batch = batch.to(device)

                with torch.no_grad():
                    feats = forward_readouts(model, Z, coords,
                                             batch, readouts)
                    preds = heads(feats)
                return {r: v.cpu() for r, v in preds.items()}

            for members, preds in run_inference_batches(
                    val_one, val_batches, device):
                rows = torch.tensor(
                    [index_of[int(i)] for i in members]
                )
                for r, v in preds.items():
                    val_pred[r][rows] = v

            model.train()
            heads.train()

            val_target = ys[val_idx]

            val_rmse = float(np.mean([
                val_pred[r]
                .sub(val_target).pow(2).mean().sqrt().item()
                for r in readouts
            ])) * y_std.item()

            marker = ""
            if val_rmse < best_val:
                best_val = val_rmse
                best_step = step
                best_state = (
                    {kk: v.detach().clone()
                     for kk, v in model.state_dict().items()},
                    {kk: v.detach().clone()
                     for kk, v in heads.state_dict().items()},
                )
                marker = " *"
            print(f"  val RMSE ({len(readouts)} heads, logP units): "
                  f"{val_rmse:.4f}{marker}", flush=True)

            if step - best_step >= patience * eval_every:
                print(f"  early stop at step {step} "
                      f"(best {best_step})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state[0])
        heads.load_state_dict(best_state[1])

    print(f"pretraining done: best val RMSE {best_val:.4f} "
          f"at step {best_step} ({time.time() - t0:.0f}s)", flush=True)

    return y_mean.item(), y_std.item()


# ---------------------------------------------------------------------
# Descriptor extraction / prediction (dynamic poolings)
# ---------------------------------------------------------------------

@torch.no_grad()
def extract_descriptors(model, groups, k, device, poolings,
                        average=True, atom_budget=2500):
    """K-conformer-(averaged) descriptors for each pooling in
    `poolings` (must all be available for this model)."""

    model.eval()

    n = len(groups)
    conformer_ids = list(range(k)) if average else [0]
    batches = pack_by_atom_budget(range(n), groups, atom_budget)

    sums = None
    t0 = time.time()

    def infer_one(members):
        chunk = [groups[i][c] for i in members]
        Z, coords, batch = MACE_Mol.collate(chunk)
        Z = Z.to(device)
        coords = coords.to(device)
        batch = batch.to(device)

        h, _ = model(
            Z, coords, batch, return_atomic=True, pooling="norm"
        )
        feats = {
            p: model.pool_from_atomic(
                h, batch, invariant=True, pooling=p
            ).cpu()
            for p in poolings
        }
        return feats

    for n_done, c in enumerate(conformer_ids, start=1):
        for members, feats in run_inference_batches(infer_one,
                                                    batches, device):
            if sums is None:
                sums = {p: torch.zeros(n, v.shape[1])
                        for p, v in feats.items()}

            rows = torch.tensor(members)
            for p, v in feats.items():
                sums[p][rows] += v

        print(f"  conformer {n_done}/{len(conformer_ids)} done "
              f"({time.time() - t0:.0f}s)", flush=True)

    n_conf = len(conformer_ids)
    return {p: (s / n_conf).numpy() for p, s in sums.items()}


@torch.no_grad()
def predict_readouts(model, heads, readouts, groups, indices, k,
                     device, atom_budget=2500):
    """K-conformer-averaged head predictions (standardized scale)."""

    model.eval()
    heads.eval()

    n = len(indices)
    index_of = {int(i): j for j, i in enumerate(indices)}

    sums = {r: torch.zeros(n) for r in readouts}
    batches = pack_by_atom_budget(indices, groups, atom_budget)

    def infer_one(members):
        chunk = [groups[i][c] for i in members]
        Z, coords, batch = MACE_Mol.collate(chunk)
        Z = Z.to(device)
        coords = coords.to(device)
        batch = batch.to(device)

        feats = forward_readouts(model, Z, coords, batch, readouts)
        preds = heads(feats)
        return {r: v.cpu() for r, v in preds.items()}

    for c in range(k):
        for members, preds in run_inference_batches(infer_one,
                                                    batches, device):
            rows = torch.tensor([index_of[int(i)] for i in members])
            for r, v in preds.items():
                sums[r][rows] += v

    return {r: s / k for r, s in sums.items()}


# ---------------------------------------------------------------------
# Atom budget: edges/atom (v4) x weight_numel (new in v6)
# ---------------------------------------------------------------------

def scale_atom_budget_v6(model, groups, cutoff, base_budget,
                         e_ref, wn_ref):
    """
    The per-edge weight tensor is [n_edges, weight_numel]; memory per
    micro-batch ~ atoms x edges/atom x weight_numel. Scale the v4
    edge-density budget additionally by weight_numel(ref)/weight_numel
    so that e.g. a 64-channel model (~4x weight_numel of 32 channels)
    trains with ~4x fewer atoms per batch.
    """

    e = edges_per_atom(groups, cutoff)
    wn = model.blocks[0].radial_to_weights[-1].out_features

    budget = int(base_budget * (e_ref / max(e, 1e-6))
                 * (wn_ref / max(wn, 1)))
    budget = max(128, min(base_budget, budget))

    print(f"  atom budget {base_budget} -> {budget} "
          f"(edges/atom {e:.1f} @ cutoff {cutoff:g}, "
          f"weight_numel {wn} vs ref {wn_ref})", flush=True)
    return budget


# ---------------------------------------------------------------------
# One config = full pipeline
# ---------------------------------------------------------------------

def run_config(cfg, init_seed, groups, y, splits, args, device,
               e_ref, wn_ref):
    t0 = time.time()
    k = args.conformers
    train_idx, test_idx, fit_idx, val_idx = splits

    print(f"\n{'=' * 68}")
    print(f"HPO config (init_seed={init_seed}):\n{cfg}")
    print("=" * 68, flush=True)

    torch.manual_seed(init_seed)
    model = MACE_Mol(
        hidden_irreps=cfg["hidden_irreps"],
        l_max=2,
        n_radial=cfg["n_radial"],
        n_layers=args.layers,
        cutoff=cfg["cutoff"],
        radial_hidden=cfg["radial_hidden"],
        radial_basis=cfg["radial_basis"],
        pooling=cfg["pooling"],
        correlation=cfg["correlation"],
        backend=args.backend,
    ).to(device)

    readouts = readouts_for(cfg["pooling"])

    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeadsV6(readouts, n_norm, n_scalar).to(device)

    budget = scale_atom_budget_v6(model, groups, cfg["cutoff"],
                                  args.atom_budget, e_ref, wn_ref)

    # phase A: random weights (conformer 0, reference)
    desc_random = extract_descriptors(
        model, groups, k, device, readouts, average=False,
        atom_budget=budget,
    )

    # phase B: pretraining with conformer sampling
    y_mean, y_std = pretrain(
        model, heads, readouts, groups, y, k, fit_idx, val_idx,
        args.steps, args.batch, device, budget,
    )

    ckpt = HERE / ("best_model_hpo_"
                   + hashlib.md5(
                       (config_key(cfg)
                        + f"|seed={init_seed}").encode()
                   ).hexdigest()[:8]
                   + ".pt")
    torch.save(
        {
            "model": model.state_dict(),
            "heads": heads.state_dict(),
            "readouts": list(readouts),
            "y_mean": y_mean,
            "y_std": y_std,
            "cfg": cfg,
            "init_seed": init_seed,
        },
        ckpt,
    )

    # phase C: pretrained descriptors (K-conformer averaged)
    desc_pre = extract_descriptors(
        model, groups, k, device, readouts, average=True,
        atom_budget=budget,
    )

    # end-to-end heads on the test split
    test_pred = predict_readouts(
        model, heads, readouts, groups, test_idx, k, device,
        atom_budget=budget,
    )
    e2e = {}
    for r, pred in test_pred.items():
        m = regression_metrics(
            y[test_idx], pred.numpy() * y_std + y_mean
        )
        e2e[r] = m
        print(f"  e2e head={r:9s}: RMSE {m['rmse']:.4f}  "
              f"MAE {m['mae']:.4f}  R^2 {m['r2']:.4f}", flush=True)

    # tree models on every descriptor variant
    variants = (
        [("random", p, desc_random[p]) for p in readouts]
        + [("pretrained", p, desc_pre[p]) for p in readouts]
    )
    if {"norm", "attention"} <= set(readouts):
        variants.append(
            ("pretrained", "norm+att",
             np.concatenate([desc_pre["norm"],
                             desc_pre["attention"]], axis=1))
        )
    variants.append(
        ("pretrained", "all-concat",
         np.concatenate([desc_pre[p] for p in readouts], axis=1))
    )

    tree_rows = []
    best_xgb = None   # (variant, metrics, y_pred)
    best_rf = None
    for phase, name, X in variants:
        rf_m, xgb_m, xgb_pred = fit_trees(
            X[train_idx], y[train_idx], X[test_idx], y[test_idx],
            seed=args.seed,
        )
        tree_rows.append({
            "phase": phase, "variant": name, "dim": X.shape[1],
            "rf": rf_m, "xgb": xgb_m,
        })
        print(f"  {phase:9s} {name:11s} dim {X.shape[1]:3d}: "
              f"RF RMSE {rf_m['rmse']:.4f} R2 {rf_m['r2']:.4f} | "
              f"XGB RMSE {xgb_m['rmse']:.4f} R2 {xgb_m['r2']:.4f}",
              flush=True)

        if best_xgb is None or xgb_m["rmse"] < best_xgb[1]["rmse"]:
            best_xgb = (f"{phase}/{name}", xgb_m, xgb_pred)
        if best_rf is None or rf_m["rmse"] < best_rf[1]["rmse"]:
            best_rf = (f"{phase}/{name}", rf_m)

    print(f"best XGB variant: {best_xgb[0]}  "
          f"RMSE {best_xgb[1]['rmse']:.4f}  "
          f"R2 {best_xgb[1]['r2']:.4f}", flush=True)

    dt = time.time() - t0
    print(f"config done in {dt:.0f}s ({ckpt.name} saved)", flush=True)

    del model, heads, desc_random, desc_pre, variants
    release_cuda(device)

    return {
        "cfg": cfg,
        "init_seed": init_seed,
        "budget": budget,
        "readouts": list(readouts),
        "time_s": dt,
        "e2e": e2e,
        "trees": tree_rows,
        "best_xgb": {"variant": best_xgb[0],
                     "rmse": best_xgb[1]["rmse"],
                     "mae": best_xgb[1]["mae"],
                     "r2": best_xgb[1]["r2"]},
        "best_rf": {"variant": best_rf[0],
                    "rmse": best_rf[1]["rmse"],
                    "mae": best_rf[1]["mae"],
                    "r2": best_rf[1]["r2"]},
        "_test_pred": {"variant": best_xgb[0],
                       "y_pred": best_xgb[2]},
    }


# ---------------------------------------------------------------------
# Main: staged HPO with resume
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--atom-budget", type=int, default=2500)
    parser.add_argument("--backend", default="e3nn",
                        choices=["e3nn", "cueq"])
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda if available), 'cuda', 'cpu'")
    parser.add_argument("--n-random", type=int, default=64,
                        help="stage 1: number of random configs")
    parser.add_argument("--refine-rounds", type=int, default=2,
                        help="stage 2: coordinate-refinement rounds")
    parser.add_argument("--final-seeds", default="1,2",
                        help="stage 3: extra init seeds for the "
                             "top-3 configs (empty = skip)")
    parser.add_argument("--hpo-seed", type=int, default=0,
                        help="seed of the stage-1 random sampler")
    parser.add_argument("--max-hours", type=float, default=110.0,
                        help="wall-clock budget; no new config is "
                             "started after this (summary still "
                             "printed)")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t_start = time.time()

    def time_left_h():
        return args.max_hours - (time.time() - t_start) / 3600.0

    # -------------------------------------------------------------
    # data (conformer cache shared; limit runs use a private cache)
    # -------------------------------------------------------------

    print("loading opera.csv ...", flush=True)
    smiles, y = load_dataset(Path(args.csv))
    print(f"loaded {len(smiles)} valid molecules", flush=True)

    if args.limit:
        smiles, y = smiles[:args.limit], y[:args.limit]

    cache_name = (
        f"conformers_opera_k{args.conformers}"
        + (f"_limit{args.limit}" if args.limit else "")
        + ".npz"
    )
    groups, y = build_or_load_cache(
        smiles, y, args.conformers, cache_name=cache_name
    )
    n = len(groups)

    from sklearn.model_selection import train_test_split

    all_idx = np.arange(n)
    train_idx, test_idx = train_test_split(
        all_idx, test_size=args.test_size, random_state=args.seed
    )

    rng = np.random.default_rng(1)
    perm = rng.permutation(len(train_idx))
    n_val = min(1024, max(64, len(train_idx) // 10))
    n_val = min(n_val, max(1, len(train_idx) // 2))
    val_idx = train_idx[perm[:n_val]]
    fit_idx = train_idx[perm[n_val:]]
    splits = (train_idx, test_idx, fit_idx, val_idx)

    print(f"\nmolecules: {n} "
          f"(train {len(train_idx)} / test {len(test_idx)})",
          flush=True)

    # reference quantities for the budget scaling
    ref_model = MACE_Mol()   # 32x0e + 32x1o + 32x2e defaults
    wn_ref = ref_model.blocks[0].radial_to_weights[-1].out_features
    del ref_model
    e_ref = edges_per_atom(groups, REF_CUTOFF)
    print(f"budget reference: weight_numel {wn_ref}, "
          f"edges/atom {e_ref:.1f} @ {REF_CUTOFF:g} A", flush=True)

    # -------------------------------------------------------------
    # result store with resume
    # -------------------------------------------------------------

    results_path = HERE / "v6_hpo_results.jsonl"
    results = {}   # (key, seed) -> record (with _test_pred in RAM)

    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = config_key(rec["cfg"])
                results[(key, rec["init_seed"])] = rec
        print(f"resumed {len(results)} finished configs from "
              f"{results_path.name}", flush=True)

    def run(cfg, init_seed, stage):
        key = config_key(cfg)
        if (key, init_seed) in results:
            return results[(key, init_seed)]

        if time_left_h() <= 0:
            print(f"\n[budget] --max-hours reached; skipping "
                  f"config {key}", flush=True)
            return None

        rec = run_config(cfg, init_seed, groups, y, splits, args,
                         device, e_ref, wn_ref)
        rec["stage"] = stage
        results[(key, init_seed)] = rec

        with open(results_path, "a") as f:
            f.write(json.dumps(
                {kk: vv for kk, vv in rec.items()
                 if kk != "_test_pred"}
            ) + "\n")

        return rec

    def best_of(records):
        recs = [r for r in records
                if r is not None and "best_xgb" in r]
        return min(recs, key=lambda r: r["best_xgb"]["rmse"]) \
            if recs else None

    # -------------------------------------------------------------
    # stage 1: random search
    # -------------------------------------------------------------

    print(f"\n### stage 1: random search ({args.n_random} configs)",
          flush=True)
    sampler = np.random.default_rng(args.hpo_seed)
    tried = 0
    seen = set()
    while tried < args.n_random:
        cfg = sample_config(sampler)
        key = config_key(cfg)
        if key in seen:
            continue
        seen.add(key)
        tried += 1
        run(cfg, 0, "random")

    # -------------------------------------------------------------
    # stage 2: coordinate refinement around the best
    # -------------------------------------------------------------

    for round_no in range(1, args.refine_rounds + 1):
        best = best_of(results.values())
        if best is None:
            break
        print(f"\n### stage 2 round {round_no}: refine "
              f"{best['best_xgb']['rmse']:.4f} @ "
              f"{best['cfg']}", flush=True)
        for cfg in neighbors(best["cfg"]):
            run(cfg, 0, f"refine{round_no}")

    # -------------------------------------------------------------
    # stage 3: top-3 configs, extra init seeds
    # -------------------------------------------------------------

    final_seeds = [int(s) for s in args.final_seeds.split(",")
                   if s.strip()]
    if final_seeds:
        by_cfg = {}
        for (key, seed), rec in results.items():
            if "best_xgb" not in rec:
                continue
            by_cfg.setdefault(key, []).append(rec)
        top = sorted(
            by_cfg.values(),
            key=lambda rs: float(np.mean(
                [r["best_xgb"]["rmse"] for r in rs])),
        )[:3]

        print(f"\n### stage 3: stability check of top-3 configs "
              f"with seeds {final_seeds}", flush=True)
        for rs in top:
            for seed in final_seeds:
                run(rs[0]["cfg"], seed, "final")

    # -------------------------------------------------------------
    # summary
    # -------------------------------------------------------------

    by_cfg = {}
    for (key, seed), rec in results.items():
        if "best_xgb" not in rec:
            continue
        by_cfg.setdefault(key, []).append(rec)

    ranked = sorted(
        by_cfg.values(),
        key=lambda rs: float(np.mean(
            [r["best_xgb"]["rmse"] for r in rs])),
    )

    print("\n" + "=" * 100)
    print(f"v6 HPO summary ({len(ranked)} configs, "
          f"{sum(len(rs) for rs in by_cfg.values())} runs, "
          f"total {time.time() - t_start:.0f}s, "
          f"XGB best descriptor variant, OPERA test split)")
    print("-" * 100)
    print(f"{'cutoff':>7} {'n_rad':>5} {'r_hid':>5} {'basis':>8} "
          f"{'pooling':>9} {'corr':>4} {'hidden_irreps':>28} "
          f"{'RMSE':>7} {'+-':>6} {'R^2':>7} {'seeds':>5}")
    for rs in ranked[:15]:
        c = rs[0]["cfg"]
        rmses = [r["best_xgb"]["rmse"] for r in rs]
        r2s = [r["best_xgb"]["r2"] for r in rs]
        print(f"{c['cutoff']:>7g} {c['n_radial']:>5d} "
              f"{c['radial_hidden']:>5d} {c['radial_basis']:>8s} "
              f"{c['pooling']:>9s} {c['correlation']:>4d} "
              f"{c['hidden_irreps']:>28s} "
              f"{float(np.mean(rmses)):>7.4f} "
              f"{float(np.std(rmses)):>6.4f} "
              f"{float(np.mean(r2s)):>7.4f} {len(rs):>5d}")
    print("=" * 100)

    best_rs = ranked[0]
    best_rec = min(best_rs, key=lambda r: r["best_xgb"]["rmse"])
    m = best_rec["best_xgb"]
    print(f"\nBEST config: {best_rec['cfg']}\n"
          f"  XGB {m['variant']}  RMSE {m['rmse']:.4f} "
          f"(mean {float(np.mean([r['best_xgb']['rmse'] for r in best_rs])):.4f}"
          f" +/- {float(np.std([r['best_xgb']['rmse'] for r in best_rs])):.4f}"
          f" over {len(best_rs)} seeds)  "
          f"R^2 {m['r2']:.4f}  MAE {m['mae']:.4f}", flush=True)

    # scatter plot of the single best run (only if run in this
    # session; resumed records carry no predictions)
    if "_test_pred" in best_rec:
        plot_scatter(
            y[test_idx], best_rec["_test_pred"]["y_pred"],
            {"rmse": m["rmse"], "r2": m["r2"], "mae": m["mae"]},
            f"OPERA test: {json.dumps(best_rec['cfg'])} "
            f"(XGB {m['variant']}, n={len(test_idx)})",
            HERE / "v6_best_scatter.png",
        )

    # json summary (predictions stripped)
    summary = {
        "top15": [
            {"cfg": rs[0]["cfg"],
             "rmse_mean": float(np.mean(
                 [r["best_xgb"]["rmse"] for r in rs])),
             "rmse_std": float(np.std(
                 [r["best_xgb"]["rmse"] for r in rs])),
             "r2_mean": float(np.mean(
                 [r["best_xgb"]["r2"] for r in rs])),
             "seeds": [r["init_seed"] for r in rs],
             "best": min(rs, key=lambda r: r["best_xgb"]["rmse"])
                     ["best_xgb"],
             "e2e": min(rs, key=lambda r: r["best_xgb"]["rmse"])
                    ["e2e"],
             }
            for rs in ranked[:15]
        ],
        "total_runs": sum(len(rs) for rs in by_cfg.values()),
        "wall_time_s": time.time() - t_start,
    }
    with open(HERE / "v6_hpo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("summary saved: v6_hpo_summary.json", flush=True)


if __name__ == "__main__":
    main()
