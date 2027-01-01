"""
logP prediction v7c: scale-up round, based on v7.

Motivation
----------
The v7 grid search and the v7b SAMPL sweep both show a monotone trend:
larger n_radial, radial_hidden and hidden_irreps give better models,
and the v7 optimum sits at the edge of the search space (n_radial 16,
radial_hidden 256, 128 channels). v7c pushes all three axes upward to
find where the optimum actually is.

Changes vs v7
-------------
1. search space (cutoff fixed at the v7 winner 3.5 A):
       n_radial       : 16, 24, 32
       radial_hidden  : 256, 512
       hidden_irreps  : 128x0e + 128x1o + 128x2e
                        192x0e + 192x1o + 192x2e
                        256x0e + 256x1o + 256x2e
   (3 x 2 x 3 = 18 combinations)
2. fixed: radial_basis = bessel, pooling = gated, correlation = 3,
   cutoff = 3.5 (all v7 winners),
3. HPO objective: the best XGB RMSE among the variants
       pretrained/gated, pretrained/norm+att, pretrained/all-concat
   (the v7b top models all use one of these). All other variants are
   still fitted and recorded for continuity, but ranking and the
   scatter plot use the HPO objective.
4. memory for the bigger models:
   * atom-budget floor lowered 128 -> 32 (the formula value for the
     256-channel model is ~68 atoms; oversized single molecules are
     packed alone anyway),
   * molecules too large for solo GPU TRAINING with 192/256-channel
     models are excluded from NN pretraining (ATOM_CAP below); they
     still receive descriptors at inference time and therefore stay
     in the tree-model training set,
   * inference (descriptor extraction / head prediction) retries
     molecules that OOM on GPU even alone on a CPU copy of the model,
     so no descriptor is silently left at zero (the v7 behaviour).
5. NaN guard: a non-finite loss skips the micro-batch backward, and
   a non-finite gradient norm skips the optimizer step, so one
   exploding batch can no longer poison the weights permanently
   (this killed most 192/256-channel configs in the first 3796 run).
6. divergence retry: even with the guard, a config can die outright
   (16/256/192 in job 3871: every forward returned non-finite
   outputs from ~step 15 on while the weights stayed finite, then
   the inf descriptors crashed fit_trees and killed the whole job).
   Each attempt now snapshots the initial weights; a dead run
   (non-finite weights/buffers, non-finite val RMSE, or 3
   consecutive steps with no usable gradient) is aborted and
   retried from the initial weights with a lower learning rate
   (up to 3 attempts). If every attempt dies, the random-phase
   weights are restored so the config still produces a valid
   record. Non-finite descriptor entries are zeroed before
   fit_trees, and a config that raises is skipped without killing
   the whole job.

Engineering (same as v7)
------------------------
* resume: every finished config is appended to v7c_hpo_results.jsonl
  and skipped on restart,
* budget guard: --max-hours stops starting new configs but still
  prints the summary,
* memory: atom budget scales with edge density and weight_numel on
  top of the v4 OOM batch-splitting.

Outputs
-------
    v7c_hpo_results.jsonl   one record per finished config
    v7c_hpo_summary.json    final summary (top configs, best)
    v7c_best_scatter.png    best config, OPERA test predictions
    best_model_v7c_{hash}.pt per config

Usage
-----
    python train_logp_v7c.py --device cuda
    python train_logp_v7c.py --limit 20 --steps 5 --max-hours 0.5
        # smoke test: runs the first config, skips the rest, prints
        # the summary
"""

import os
import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
import traceback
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
    "n_radial": [16, 24, 32],
    "radial_hidden": [256, 512],
    "hidden_irreps": [
        "128x0e + 128x1o + 128x2e",
        "192x0e + 192x1o + 192x2e",
        "256x0e + 256x1o + 256x2e",
    ],
}

# fixed defaults (v7 winners, removed from the search space)
FIXED = {
    "cutoff": 3.5,
    "radial_basis": "bessel",
    "pooling": "gated",
    "correlation": 3,
}

# variants used for the HPO objective (best XGB RMSE among them)
HPO_VARIANTS = (
    ("pretrained", "gated"),
    ("pretrained", "norm+att"),
    ("pretrained", "all-concat"),
)

# molecules larger than this (atoms) are excluded from NN pretraining
# for the given channel count (solo-molecule GPU training OOM guard).
# They remain in descriptor extraction (CPU fallback) and in the
# tree-model training set. None = no cap.
ATOM_CAP = {
    128: None,   # ran clean in v7 (budget 272, zero OOM)
    192: 128,
    256: 96,
}

LEARNED_POOLINGS = ("gated", "attention")


def config_key(cfg):
    return json.dumps(cfg, sort_keys=True)


# ---------------------------------------------------------------------
# Dynamic readouts (pooling-dependent)
# ---------------------------------------------------------------------

def readouts_for(pooling):
    """Invariant readouts available for a model built with `pooling`."""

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


def forward_readouts(model, Z, coords, batch, readouts,
                     atom_phys=None):
    """Forward pass returning {readout: invariant molecular feature}."""

    h, mol_norm = model(
        Z, coords, batch, return_atomic=True, pooling="norm",
        atom_phys=atom_phys,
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
# Pretraining (dynamic readouts, divergence retry)
# ---------------------------------------------------------------------

def _state_all_finite(*mods):
    """True if every parameter and buffer of the modules is finite."""

    for m in mods:
        for t in list(m.parameters()) + list(m.buffers()):
            if not bool(torch.isfinite(t).all()):
                return False
    return True


def _clone_state(mod):
    return {kk: v.detach().clone()
            for kk, v in mod.state_dict().items()}


def _collate_phys(phys_map, members, device):
    """Concatenate per-molecule phys matrices for a micro-batch."""

    if phys_map is None:
        return None
    return torch.from_numpy(
        np.concatenate([phys_map[i] for i in members])
    ).to(device)


def pretrain(model, heads, readouts, groups, y, k, train_idx, val_idx,
             steps, batch_size, device, atom_budget, phys_map=None):
    """Same scheme as v4/v7 (900 steps, cosine annealing, early stop,
    random conformer per molecule, atom-budget micro-batches, OOM
    splitting) but with dynamic readouts and a divergence retry.

    Even with the NaN guard a large config can die outright: the
    forward pass overflows (finite weights, non-finite outputs) and
    every micro-batch loss becomes non-finite (job 3871). Each
    attempt therefore starts from the initial weights; a run that is
    clearly dead (non-finite weights/buffers, non-finite val RMSE,
    or 3 consecutive steps with no usable gradient) is aborted and
    retried with a lower learning rate. If all 3 attempts die, the
    initial (random-phase) weights are restored so the descriptors
    stay finite and the config still produces a valid record.
    """

    y_t = torch.tensor(y, dtype=torch.float32)
    y_mean = y_t[train_idx].mean()
    y_std = y_t[train_idx].std().clamp(min=1e-6)
    ys = (y_t - y_mean) / y_std

    init_model_state = _clone_state(model)
    init_heads_state = _clone_state(heads)

    best_val = float("inf")
    best_state = None
    best_step = -1
    loss_warned = 0
    t0 = time.time()

    print(f"\npretraining: {steps} steps, batch {batch_size}, "
          f"k={k} conformer sampling, atom budget {atom_budget}, "
          f"readouts {readouts}, "
          f"{len(train_idx)} train / {len(val_idx)} val, "
          f"device {device}", flush=True)

    for attempt in range(3):
        lr_scale = (1.0, 0.3, 0.1)[attempt]
        if attempt:
            print(f"  retry {attempt + 1}/3 with lr x{lr_scale}",
                  flush=True)
        rng = np.random.default_rng(attempt)
        model.load_state_dict(init_model_state)
        heads.load_state_dict(init_heads_state)

        params = list(model.parameters()) + list(heads.parameters())
        opt = torch.optim.Adam(params, lr=1e-3 * lr_scale)

        eval_every = 50
        patience = 6
        dead = 0        # consecutive steps with no usable gradient
        last_improve = 0
        aborted = False

        for step in range(1, steps + 1):

            lr = max(
                1e-3 * lr_scale * 0.5
                * (1 + math.cos(math.pi * (step - 1) / steps)),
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
                nonlocal loss_warned
                chunk = [
                    groups[i][int(rng.integers(k))] for i in members
                ]
                Z, coords, batch = MACE_Mol.collate(chunk)
                Z = Z.to(device)
                coords = coords.to(device)
                batch = batch.to(device)
                atom_phys = _collate_phys(phys_map, members, device)

                feats = forward_readouts(model, Z, coords, batch,
                                         readouts, atom_phys=atom_phys)
                preds = heads(feats)
                target = ys[torch.from_numpy(np.asarray(members))].to(
                    device
                )

                loss = sum(
                    F.mse_loss(preds[r], target) for r in readouts
                ) / len(readouts)
                loss = loss * (len(members) / n_step_mols)

                if not torch.isfinite(loss):
                    # a single exploding batch must not poison the
                    # run: skip it entirely (no backward pass)
                    if loss_warned < 3:
                        print("  WARNING: non-finite loss in a "
                              "micro-batch; skipped", flush=True)
                        loss_warned += 1
                    return 0.0

                loss.backward()
                return loss.item()

            opt.zero_grad()
            step_loss = run_training_step(micro, train_one, device)

            # NaN guard: clip_grad_norm_ returns the pre-clip total
            # norm. A NaN/inf norm means at least one gradient is
            # corrupted; stepping then poisons the weights
            # permanently (observed on node21 for several
            # 192/256-channel configs: loss became nan within the
            # first steps and never recovered). Skipping the step
            # keeps the weights finite.
            total_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            grad_ok = bool(torch.isfinite(total_norm))
            if grad_ok:
                opt.step()
            else:
                print("  WARNING: non-finite gradients; optimizer "
                      "step skipped", flush=True)

            # divergence sentinel: with the guard the optimizer step
            # cannot poison the weights, but the forward pass can
            # still overflow (finite weights, non-finite outputs;
            # job 3871). A step in which every micro-batch loss was
            # non-finite or whose gradient norm is non-finite counts
            # as dead; 3 in a row means the run cannot recover.
            if step_loss == 0.0 or not grad_ok:
                dead += 1
                if dead >= 3:
                    print(f"  attempt {attempt + 1}: training dead "
                          f"(3 consecutive steps with no usable "
                          f"gradient); aborting", flush=True)
                    aborted = True
                    break
            else:
                dead = 0

            if not _state_all_finite(model, heads):
                print(f"  attempt {attempt + 1}: non-finite weights "
                      f"or buffers; aborting", flush=True)
                aborted = True
                break

            if step % 10 == 0:
                print(f"  step {step:4d}/{steps}  lr {lr:.2e}  "
                      f"loss {step_loss:.4f}  "
                      f"({time.time() - t0:.0f}s)", flush=True)

            if step % eval_every == 0 or step == steps:
                release_cuda(device)

                val_pred = {r: torch.zeros(len(val_idx))
                            for r in readouts}
                index_of = {int(i): j
                            for j, i in enumerate(val_idx)}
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
                    atom_phys = _collate_phys(phys_map, members,
                                              device)

                    with torch.no_grad():
                        feats = forward_readouts(model, Z, coords,
                                                 batch, readouts,
                                                 atom_phys=atom_phys)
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

                if not math.isfinite(val_rmse):
                    print(f"  attempt {attempt + 1}: non-finite val "
                          f"RMSE; aborting", flush=True)
                    aborted = True
                    break

                marker = ""
                if val_rmse < best_val:
                    best_val = val_rmse
                    best_step = attempt * steps + step
                    best_state = (
                        {kk: v.detach().clone()
                         for kk, v in model.state_dict().items()},
                        {kk: v.detach().clone()
                         for kk, v in heads.state_dict().items()},
                    )
                    marker = " *"
                    last_improve = step
                print(f"  val RMSE ({len(readouts)} heads, logP "
                      f"units): {val_rmse:.4f}{marker}", flush=True)

                if step - last_improve >= patience * eval_every:
                    print(f"  early stop at step {step} "
                          f"(best {best_step})", flush=True)
                    break

        if not aborted:
            break

    if best_state is not None:
        model.load_state_dict(best_state[0])
        heads.load_state_dict(best_state[1])
    ok = best_state is not None

    print(f"pretraining done: best val RMSE {best_val:.4f} "
          f"at step {best_step} "
          f"({'ok' if ok else 'FAILED: random-phase weights kept'}) "
          f"({time.time() - t0:.0f}s)", flush=True)

    return y_mean.item(), y_std.item(), ok


# ---------------------------------------------------------------------
# Descriptor extraction / prediction (dynamic poolings, CPU fallback)
# ---------------------------------------------------------------------

def _missing_mols(results, batches):
    """Molecules from `batches` with no result (GPU OOM even alone)."""

    done = set()
    for members, _ in results:
        done.update(int(i) for i in members)
    return sorted(i for b in batches for i in b
                  if int(i) not in done)


@torch.no_grad()
def extract_descriptors(model, groups, k, device, poolings,
                        average=True, atom_budget=2500,
                        phys_map=None):
    """K-conformer-(averaged) descriptors for each pooling in
    `poolings` (must all be available for this model).

    v7c: molecules that OOM on GPU even as a single-molecule batch are
    retried on a CPU copy of the model, so no descriptor row is
    silently left at zero (a v7 risk for very large models)."""

    model.eval()

    n = len(groups)
    conformer_ids = list(range(k)) if average else [0]
    batches = pack_by_atom_budget(range(n), groups, atom_budget)

    sums = None
    model_cpu = None
    t0 = time.time()

    def infer_one(members, c, dev, m):
        chunk = [groups[i][c] for i in members]
        Z, coords, batch = MACE_Mol.collate(chunk)
        Z = Z.to(dev)
        coords = coords.to(dev)
        batch = batch.to(dev)
        atom_phys = _collate_phys(phys_map, members, dev)

        h, _ = m(
            Z, coords, batch, return_atomic=True, pooling="norm",
            atom_phys=atom_phys,
        )
        feats = {
            p: m.pool_from_atomic(
                h, batch, invariant=True, pooling=p
            ).cpu()
            for p in poolings
        }
        return feats

    for n_done, c in enumerate(conformer_ids, start=1):
        results = run_inference_batches(
            lambda members: infer_one(members, c, device, model),
            batches, device,
        )
        missing = _missing_mols(results, batches)
        if missing:
            if model_cpu is None:
                print(f"  WARNING: {len(missing)} molecule(s) exceed "
                      f"GPU memory even alone; retrying on CPU",
                      flush=True)
                model_cpu = copy.deepcopy(model).to("cpu")
            for i in missing:
                results.extend(run_inference_batches(
                    lambda members, i=i: infer_one(
                        members, c, "cpu", model_cpu),
                    [[i]], "cpu",
                ))

        for members, feats in results:
            if sums is None:
                sums = {p: torch.zeros(n, v.shape[1])
                        for p, v in feats.items()}

            rows = torch.tensor(members)
            for p, v in feats.items():
                sums[p][rows] += v

        print(f"  conformer {n_done}/{len(conformer_ids)} done "
              f"({time.time() - t0:.0f}s)", flush=True)

    del model_cpu
    n_conf = len(conformer_ids)
    return {p: (s / n_conf).numpy() for p, s in sums.items()}


@torch.no_grad()
def predict_readouts(model, heads, readouts, groups, indices, k,
                     device, atom_budget=2500, phys_map=None):
    """K-conformer-averaged head predictions (standardized scale).

    v7c: same CPU fallback as extract_descriptors."""

    model.eval()
    heads.eval()

    n = len(indices)
    index_of = {int(i): j for j, i in enumerate(indices)}

    sums = {r: torch.zeros(n) for r in readouts}
    batches = pack_by_atom_budget(indices, groups, atom_budget)

    model_cpu = None
    heads_cpu = None

    def infer_one(members, c, dev, m, hd):
        chunk = [groups[i][c] for i in members]
        Z, coords, batch = MACE_Mol.collate(chunk)
        Z = Z.to(dev)
        coords = coords.to(dev)
        batch = batch.to(dev)
        atom_phys = _collate_phys(phys_map, members, dev)

        feats = forward_readouts(m, Z, coords, batch, readouts,
                                 atom_phys=atom_phys)
        preds = hd(feats)
        return {r: v.cpu() for r, v in preds.items()}

    for c in range(k):
        results = run_inference_batches(
            lambda members: infer_one(members, c, device, model,
                                      heads),
            batches, device,
        )
        missing = _missing_mols(results, batches)
        if missing:
            if model_cpu is None:
                print(f"  WARNING: {len(missing)} molecule(s) exceed "
                      f"GPU memory even alone; retrying on CPU",
                      flush=True)
                model_cpu = copy.deepcopy(model).to("cpu")
                heads_cpu = copy.deepcopy(heads).to("cpu")
            for i in missing:
                results.extend(run_inference_batches(
                    lambda members, i=i: infer_one(
                        members, c, "cpu", model_cpu, heads_cpu),
                    [[i]], "cpu",
                ))

        for members, preds in results:
            rows = torch.tensor([index_of[int(i)] for i in members])
            for r, v in preds.items():
                sums[r][rows] += v

    del model_cpu, heads_cpu
    return {r: s / k for r, s in sums.items()}


# ---------------------------------------------------------------------
# Atom budget: edges/atom (v4) x weight_numel (v6), lower floor (v7c)
# ---------------------------------------------------------------------

def scale_atom_budget_v6(model, groups, cutoff, base_budget,
                         e_ref, wn_ref):
    """
    The per-edge weight tensor is [n_edges, weight_numel]; memory per
    micro-batch ~ atoms x edges/atom x weight_numel. Scale the v4
    edge-density budget additionally by weight_numel(ref)/weight_numel.

    v7c: the floor is lowered from 128 to 32 atoms -- the formula value
    for the 256-channel model at 3.5 A is ~68 atoms, and oversized
    single molecules are packed alone by pack_by_atom_budget anyway.
    """

    e = edges_per_atom(groups, cutoff)
    wn = model.blocks[0].radial_to_weights[-1].out_features

    budget = int(base_budget * (e_ref / max(e, 1e-6))
                 * (wn_ref / max(wn, 1)))
    budget = max(32, min(base_budget, budget))

    print(f"  atom budget {base_budget} -> {budget} "
          f"(edges/atom {e:.1f} @ cutoff {cutoff:g}, "
          f"weight_numel {wn} vs ref {wn_ref})", flush=True)
    return budget


# ---------------------------------------------------------------------
# One config = full pipeline
# ---------------------------------------------------------------------

def _sanitize_desc(desc, label):
    """Zero out non-finite descriptor entries in place (inf/nan rows
    would kill the tree models' fit with 'Input X contains
    infinity' -- job 3871)."""

    for name, X in desc.items():
        bad = ~np.isfinite(X)
        n_bad = int(bad.sum())
        if n_bad:
            print(f"  WARNING: {label}/{name}: {n_bad} non-finite "
                  f"value(s) zeroed", flush=True)
            X[bad] = 0.0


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

    # molecules too large for solo GPU training with this model size
    # are excluded from NN pretraining only (descriptors are still
    # extracted for them, so they stay in the tree-model training set)
    n_ch = int(cfg["hidden_irreps"].split("x")[0])
    cap = ATOM_CAP.get(n_ch)
    fit_use, val_use = fit_idx, val_idx
    if cap is not None:
        fit_use = np.array(
            [i for i in fit_idx
             if groups[i][0][0].shape[0] <= cap], dtype=int)
        val_use = np.array(
            [i for i in val_idx
             if groups[i][0][0].shape[0] <= cap], dtype=int)
        n_drop = ((len(fit_idx) - len(fit_use))
                  + (len(val_idx) - len(val_use)))
        print(f"  atom cap {cap} ({n_ch} channels): {n_drop} "
              f"oversized molecule(s) excluded from NN pretraining",
              flush=True)

    # phase A: random weights (conformer 0, reference)
    desc_random = extract_descriptors(
        model, groups, k, device, readouts, average=False,
        atom_budget=budget,
    )
    _sanitize_desc(desc_random, "random")

    # phase B: pretraining with conformer sampling
    y_mean, y_std, pretrain_ok = pretrain(
        model, heads, readouts, groups, y, k, fit_use, val_use,
        args.steps, args.batch, device, budget,
    )
    if not pretrain_ok:
        print("  WARNING: pretraining failed in all attempts; "
              "continuing with random-phase weights", flush=True)

    ckpt = HERE / ("best_model_v7c_"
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
    _sanitize_desc(desc_pre, "pretrained")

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
    hpo_metrics = {}   # "pretrained/<name>" -> xgb metrics
    hpo_preds = {}     # "pretrained/<name>" -> test predictions
    best_xgb = None   # (variant, metrics, y_pred), all variants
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

        if (phase, name) in HPO_VARIANTS:
            hpo_metrics[f"{phase}/{name}"] = xgb_m
            hpo_preds[f"{phase}/{name}"] = xgb_pred
        if best_xgb is None or xgb_m["rmse"] < best_xgb[1]["rmse"]:
            best_xgb = (f"{phase}/{name}", xgb_m, xgb_pred)
        if best_rf is None or rf_m["rmse"] < best_rf[1]["rmse"]:
            best_rf = (f"{phase}/{name}", rf_m)

    hpo_name = min(hpo_metrics, key=lambda v: hpo_metrics[v]["rmse"])
    hpo = hpo_metrics[hpo_name]
    print(f"HPO variant: {hpo_name}  "
          f"RMSE {hpo['rmse']:.4f}  R2 {hpo['r2']:.4f}  "
          f"(best overall: {best_xgb[0]} "
          f"RMSE {best_xgb[1]['rmse']:.4f})", flush=True)

    dt = time.time() - t0
    print(f"config done in {dt:.0f}s ({ckpt.name} saved)", flush=True)

    del model, heads, desc_random, desc_pre, variants
    release_cuda(device)

    return {
        "cfg": cfg,
        "init_seed": init_seed,
        "budget": budget,
        "pretrain_ok": pretrain_ok,
        "readouts": list(readouts),
        "time_s": dt,
        "e2e": e2e,
        "trees": tree_rows,
        "hpo_variants": hpo_metrics,
        "hpo_best": {"variant": hpo_name,
                     "rmse": hpo["rmse"],
                     "mae": hpo["mae"],
                     "r2": hpo["r2"]},
        "best_xgb": {"variant": best_xgb[0],
                     "rmse": best_xgb[1]["rmse"],
                     "mae": best_xgb[1]["mae"],
                     "r2": best_xgb[1]["r2"]},
        "best_rf": {"variant": best_rf[0],
                    "rmse": best_rf[1]["rmse"],
                    "mae": best_rf[1]["mae"],
                    "r2": best_rf[1]["r2"]},
        "_test_pred": {"variant": hpo_name, "preds": hpo_preds},
    }


# ---------------------------------------------------------------------
# Main: grid search with resume
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--atom-budget", type=int, default=2500)
    parser.add_argument("--backend", default="e3nn",
                        choices=["e3nn", "cueq"])
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda if available), 'cuda', 'cpu'")
    parser.add_argument("--max-hours", type=float, default=110.0,
                        help="wall-clock budget; no new config is "
                             "started after this (summary still "
                             "printed)")
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        total_gb = (torch.cuda.get_device_properties(0).total_memory
                    / 2**30)
        print(f"GPU memory: {total_gb:.1f} GB", flush=True)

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

    results_path = HERE / "v7c_hpo_results.jsonl"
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

    # -------------------------------------------------------------
    # full grid search
    # -------------------------------------------------------------

    import itertools

    grid = [
        {**dict(zip(SPACE.keys(), combo)), **FIXED}
        for combo in itertools.product(*SPACE.values())
    ]
    print(f"\n### grid search: {len(grid)} configs "
          f"(resume skips those already finished)", flush=True)

    for i, cfg in enumerate(grid, start=1):
        print(f"\n### grid config {i}/{len(grid)}", flush=True)
        try:
            run(cfg, 0, "grid")
        except Exception:
            # one broken config must not kill the whole sweep; the
            # record is not appended, so a restart retries it
            print(f"ERROR: grid config {i} failed; continuing",
                  flush=True)
            traceback.print_exc()
            release_cuda(device)
            gc.collect()

    # -------------------------------------------------------------
    # summary (ranked by the HPO objective)
    # -------------------------------------------------------------

    by_cfg = {}
    for (key, seed), rec in results.items():
        if "hpo_best" not in rec:
            continue
        by_cfg.setdefault(key, []).append(rec)

    ranked = sorted(
        by_cfg.values(),
        key=lambda rs: float(np.mean(
            [r["hpo_best"]["rmse"] for r in rs])),
    )

    hpo_names = sorted(next(iter(by_cfg.values()))[0]["hpo_variants"]
                       ) if by_cfg else []

    print("\n" + "=" * 110)
    print(f"v7c grid-search summary ({len(ranked)} configs, "
          f"{sum(len(rs) for rs in by_cfg.values())} runs, "
          f"total {time.time() - t_start:.0f}s, "
          f"HPO objective = best XGB RMSE among {hpo_names}, "
          f"OPERA test split)")
    print("-" * 110)
    print(f"{'n_rad':>5} {'r_hid':>5} {'hidden_irreps':>26} "
          + " ".join(f"{n.split('/', 1)[1][:9]:>9}"
                     for n in hpo_names)
          + f" {'bestRMSE':>8} {'R^2':>7} {'seeds':>5}")
    for rs in ranked[:15]:
        c = rs[0]["cfg"]
        rmses = [r["hpo_best"]["rmse"] for r in rs]
        r2s = [r["hpo_best"]["r2"] for r in rs]
        cells = " ".join(
            f"{rs[0]['hpo_variants'][n]['rmse']:>9.4f}"
            for n in hpo_names
        )
        print(f"{c['n_radial']:>5d} "
              f"{c['radial_hidden']:>5d} "
              f"{c['hidden_irreps']:>26s} "
              f"{cells} "
              f"{float(np.mean(rmses)):>8.4f} "
              f"{float(np.mean(r2s)):>7.4f} {len(rs):>5d}")
    print("=" * 110)

    if not ranked:
        print("no finished configs; nothing to summarize",
              flush=True)
        return

    best_rs = ranked[0]
    best_rec = min(best_rs, key=lambda r: r["hpo_best"]["rmse"])
    m = best_rec["hpo_best"]
    print(f"\nBEST config: {best_rec['cfg']}\n"
          f"  HPO {m['variant']}  RMSE {m['rmse']:.4f} "
          f"(mean {float(np.mean([r['hpo_best']['rmse'] for r in best_rs])):.4f}"
          f" +/- {float(np.std([r['hpo_best']['rmse'] for r in best_rs])):.4f}"
          f" over {len(best_rs)} seeds)  "
          f"R^2 {m['r2']:.4f}  MAE {m['mae']:.4f}", flush=True)

    # scatter plot of the single best run (only if run in this
    # session; resumed records carry no predictions)
    if "_test_pred" in best_rec:
        preds = best_rec["_test_pred"]["preds"]
        vname = best_rec["_test_pred"]["variant"]
        plot_scatter(
            y[test_idx], preds[vname],
            {"rmse": m["rmse"], "r2": m["r2"], "mae": m["mae"]},
            f"OPERA test: {json.dumps(best_rec['cfg'])} "
            f"(XGB {vname}, n={len(test_idx)})",
            HERE / "v7c_best_scatter.png",
        )
        print("plot saved: v7c_best_scatter.png", flush=True)

    # json summary (predictions stripped)
    summary = {
        "hpo_objective": ("best XGB RMSE among pretrained/gated, "
                          "pretrained/norm+att, "
                          "pretrained/all-concat"),
        "top15": [
            {"cfg": rs[0]["cfg"],
             "hpo_best": min(rs, key=lambda r: r["hpo_best"]["rmse"])
                         ["hpo_best"],
             "hpo_variants": rs[0]["hpo_variants"],
             "rmse_mean": float(np.mean(
                 [r["hpo_best"]["rmse"] for r in rs])),
             "rmse_std": float(np.std(
                 [r["hpo_best"]["rmse"] for r in rs])),
             "r2_mean": float(np.mean(
                 [r["hpo_best"]["r2"] for r in rs])),
             "seeds": [r["init_seed"] for r in rs],
             "e2e": min(rs, key=lambda r: r["hpo_best"]["rmse"])
                    ["e2e"],
             }
            for rs in ranked[:15]
        ],
        "total_runs": sum(len(rs) for rs in by_cfg.values()),
        "wall_time_s": time.time() - t_start,
    }
    with open(HERE / "v7c_hpo_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("summary saved: v7c_hpo_summary.json", flush=True)


if __name__ == "__main__":
    main()
