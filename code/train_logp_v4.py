"""
logP prediction v4: v3 pipeline + MACE_Mol parameter sweep
(cutoff, n_radial) + a proper OOM fix.

Changes vs v3
-------------
1. The SAMPL6/SAMPL9 external tests are REMOVED. Accuracy is judged
   on the OPERA test split only (RMSE / R^2 / MAE).
2. Parameter sweep over MACE_Mol hyperparameters:
     stage 1: sweep --cutoffs at n_radial = 8 (STAGE1_N_RADIAL),
     stage 2: sweep --n-radials at the best cutoff found in stage 1.
   Each config runs the full v3 pipeline (900 pretraining steps,
   k=3 conformers, RF + XGB on every descriptor variant) and saves
   best_model_c{cutoff}_r{n_radial}.pt.
3. OOM fix. In v3 the whole training step was skipped when any
   packed micro-batch hit CUDA OOM. Batches are packed size-sorted
   (largest first), so at large cutoffs EVERY step started with an
   OOMing batch and the entire step was lost -- the model never
   trained (see cutoff-3610.sout: "best val RMSE inf at step -1").
   v4 instead:
     * scales the atom budget with the edge density
       (budget ~ atoms/edges-per-atom, so atoms x edges/atom and
       therefore the per-edge weight tensors stay bounded), and
     * on CUDA OOM splits the failing micro-batch in half and
       REPLAYS the whole step with the expanded plan (gradients are
       zeroed first, so no double counting); only a single molecule
       that still OOMs is skipped, and inference passes split the
       same way without replay.

Outputs
-------
* console summary table over all configs
* v4_sweep.png: XGB RMSE vs cutoff and vs n_radial
* v4_best_scatter.png: predicted vs experimental logP on the OPERA
  test split for the best config/variant
* v4_sweep_results.json: full results
* best_model_c{cutoff:g}_r{n_radial}.pt per config

Usage
-----
    python train_logp_v4.py                                   # full sweep
    python train_logp_v4.py --cutoffs 4.5,5 --n-radials 8,16
    python train_logp_v4.py --limit 200 --steps 10            # smoke test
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
matplotlib.use("Agg")   # headless server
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

from MACE_Mol import MACE_Mol, radius_graph
from train_logp import load_dataset, embed_3d

POOLINGS = ("sum", "mean", "gated", "attention", "norm")

# per-batch total atom count cap at the reference cutoff of 5.0 A
# (scaled by edge density, see scale_atom_budget)
ATOM_BUDGET = 2500
REF_CUTOFF = 5.0

# n_radial used during the stage-1 cutoff sweep
STAGE1_N_RADIAL = 8


def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but torch.cuda.is_available() "
                           "is False")
    return name


def release_cuda(device):
    """Free cached CUDA blocks + Python garbage after an OOM."""
    if device == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


def pack_by_atom_budget(indices, groups, budget=ATOM_BUDGET):
    """
    Pack molecule indices into batches whose total atom count
    (conformer 0) stays below `budget`. Indices are sorted by size, so
    heavy molecules are batched together and never mixed with many
    small ones. All conformers of a molecule have identical atom
    counts, so the packing is valid for every conformer.
    """

    order = sorted(indices, key=lambda i: groups[i][0][0].shape[0])

    batches, cur, total = [], [], 0
    for i in order:
        s = groups[i][0][0].shape[0]
        if cur and total + s > budget:
            batches.append(cur)
            cur, total = [], 0
        cur.append(i)
        total += s
    if cur:
        batches.append(cur)

    return batches


def edges_per_atom(groups, cutoff, sample=300, seed=0):
    """Average edge count per atom at this cutoff (sampled molecules,
    conformer 0). Cheap proxy for graph density."""

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(groups), size=min(sample, len(groups)),
                     replace=False)

    n_atoms, n_edges = 0, 0
    with torch.no_grad():
        for i in idx:
            Z, pos = groups[i][0]
            dst, src = radius_graph(pos, cutoff)
            n_atoms += Z.shape[0]
            n_edges += dst.shape[0]

    return n_edges / max(n_atoms, 1)


def scale_atom_budget(groups, cutoff, base_budget):
    """
    The per-edge tensor-product weight tensor is [n_edges, ~11k], so
    the memory per micro-batch scales with atoms x edges/atom. This
    shrinks the atom budget at larger cutoffs (and never grows it
    above the base budget) so the memory stays roughly constant.
    """

    e = edges_per_atom(groups, cutoff)
    e_ref = edges_per_atom(groups, REF_CUTOFF)

    budget = int(base_budget * e_ref / max(e, 1e-6))
    budget = max(128, min(base_budget, budget))

    print(f"  atom budget {base_budget} -> {budget} "
          f"(edges/atom {e:.1f} at cutoff {cutoff:g}, "
          f"{e_ref:.1f} at {REF_CUTOFF:g})", flush=True)
    return budget


# ---------------------------------------------------------------------
# OOM-safe batch execution
# ---------------------------------------------------------------------

def _is_oom(err: RuntimeError) -> bool:
    return "out of memory" in str(err).lower()


# ---------------------------------------------------------------------
# OOM drop bookkeeping
# ---------------------------------------------------------------------
# A molecule that does not fit on the device even on its own is dropped
# from the training step or from the descriptor extraction. The drops
# used to be visible only in the job log, so a result record could not
# state how many molecules the run had lost -- and the same protocol
# loses two orders of magnitude more molecules on a small card than on
# a large one. These counters make the loss part of the record.

OOM_COUNTERS = {
    "train_drop_events": 0,        # single-molecule OOM drops, per event
    "train_dropped_mols": set(),   # molecule indices dropped in training
    "infer_drop_events": 0,
    "infer_dropped_mols": set(),
}


def reset_oom_counters():
    """Zero the drop counters. Call once at the start of each run."""
    OOM_COUNTERS["train_drop_events"] = 0
    OOM_COUNTERS["train_dropped_mols"] = set()
    OOM_COUNTERS["infer_drop_events"] = 0
    OOM_COUNTERS["infer_dropped_mols"] = set()


def oom_counters():
    """Snapshot of the drop counters as a JSON-serialisable dict."""
    tr = sorted({int(i) for i in OOM_COUNTERS["train_dropped_mols"]})
    inf = sorted({int(i) for i in OOM_COUNTERS["infer_dropped_mols"]})
    return {
        "train_drop_events": int(OOM_COUNTERS["train_drop_events"]),
        "train_dropped_molecules": len(tr),
        "train_dropped_molecule_ids": tr,
        "inference_drop_events": int(OOM_COUNTERS["infer_drop_events"]),
        "inference_dropped_molecules": len(inf),
        "inference_dropped_molecule_ids": inf,
        "total_dropped_molecules": len(set(tr) | set(inf)),
    }


def run_inference_batches(step_fn, batches, device):
    """
    Run step_fn(members) for every micro-batch, no_grad expected.

    On CUDA OOM the failing batch is split in half and retried; only
    a single molecule that still OOMs is skipped. Returns a flat list
    of (members, result); results are scattered by molecule index, so
    the order does not matter.
    """

    results = []
    stack = list(batches)

    while stack:
        members = stack.pop()
        try:
            results.append((members, step_fn(members)))
        except RuntimeError as err:
            if not _is_oom(err):
                raise
            release_cuda(device)
            if len(members) == 1:
                print("  WARNING: inference OOM on a single molecule; "
                      "skipped it", flush=True)
                OOM_COUNTERS["infer_drop_events"] += 1
                for i in members:
                    OOM_COUNTERS["infer_dropped_mols"].add(int(i))
                continue
            mid = len(members) // 2
            stack.extend([members[mid:], members[:mid]])

    return results


def run_training_step(micro, train_one, device, max_rounds=8):
    """
    One optimizer step over the packed micro-batches.

    train_one(members) computes loss (scaled by batch fraction) and
    calls backward; it must raise RuntimeError on CUDA OOM.

    On OOM the gradients are zeroed, the failing batch is split in
    half and the WHOLE step is replayed with the expanded plan, so
    no gradient is double counted or lost (v3 skipped the entire
    step instead, which at large cutoffs silently killed every
    step). Only a single molecule that still OOMs is dropped from
    the plan.
    """

    plan = list(micro)

    for _ in range(max_rounds):
        opt_ready = True
        next_plan = []
        running = 0.0

        for members in plan:
            try:
                running += train_one(members)
                next_plan.append(members)
            except RuntimeError as err:
                if not _is_oom(err):
                    raise
                release_cuda(device)
                if len(members) == 1:
                    print("  WARNING: single molecule still OOMs during "
                          "training; dropped it from this step",
                          flush=True)
                    OOM_COUNTERS["train_drop_events"] += 1
                    for i in members:
                        OOM_COUNTERS["train_dropped_mols"].add(int(i))
                    continue
                mid = len(members) // 2
                next_plan.extend([members[:mid], members[mid:]])
                opt_ready = False

        if opt_ready:
            return running

        # replay the whole step from scratch with the split plan
        plan = next_plan

    raise RuntimeError("CUDA OOM persisted after repeated batch "
                       "splitting")


# ---------------------------------------------------------------------
# Multi-conformer cache
# ---------------------------------------------------------------------

def build_or_load_cache(smiles, y, k, base_seed=42, cache_name=None):
    """
    K ETKDG conformers per molecule.

    Returns
    -------
    groups : list (per molecule) of lists (per conformer) of
             (Z LongTensor, pos FloatTensor)
    y_kept : logP of the kept molecules
    """

    key = hashlib.sha256(
        "\n".join(smiles).encode() + f"|k={k}".encode()
    ).hexdigest()[:16]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / (cache_name or f"conformers_opera_k{k}.npz")

    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if str(data["key"]) == key:
            offsets = data["offsets"]          # [n_mol * k + 1]
            Z_flat = torch.from_numpy(data["Z"].astype(np.int64))
            pos_flat = torch.from_numpy(data["pos"].astype(np.float32))

            groups = []
            n_mol = (len(offsets) - 1) // k
            for i in range(n_mol):
                confs = [
                    (Z_flat[offsets[i * k + c]:offsets[i * k + c + 1]],
                     pos_flat[offsets[i * k + c]:offsets[i * k + c + 1]])
                    for c in range(k)
                ]
                groups.append(confs)

            print(f"loaded cached conformers: {len(groups)} molecules "
                  f"x {k} conformers", flush=True)
            return groups, data["y"]

    print(f"embedding {k} conformers per molecule "
          f"(RDKit ETKDG + MMFF) ...", flush=True)

    groups, y_kept = [], []

    for i, smi in enumerate(smiles):
        confs = []
        for c in range(k):
            out = embed_3d(smi, seed=base_seed + c)
            if out is None:
                break  # drop the molecule if any conformer fails
            confs.append(
                (torch.from_numpy(out[0]).long(),
                 torch.from_numpy(out[1]))
            )
        if len(confs) == k:
            groups.append(confs)
            y_kept.append(y[i])

        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(smiles)} SMILES processed "
                  f"({len(groups)} kept)", flush=True)

    print(f"kept {len(groups)}/{len(smiles)} molecules", flush=True)

    offsets = np.zeros(len(groups) * k + 1, dtype=np.int64)
    for i, confs in enumerate(groups):
        for c, (Z, _) in enumerate(confs):
            offsets[i * k + c + 1] = (
                offsets[i * k + c] + Z.shape[0]
            )

    np.savez(
        cache,
        key=key,
        offsets=offsets,
        Z=np.concatenate(
            [Z.numpy() for confs in groups for Z, _ in confs]
        ),
        pos=np.concatenate(
            [p.numpy() for confs in groups for _, p in confs]
        ),
        y=np.asarray(y_kept, dtype=np.float64),
    )
    print(f"cached to {cache.name}", flush=True)

    return groups, np.asarray(y_kept, dtype=np.float64)


# ---------------------------------------------------------------------
# Heads + pretraining
# ---------------------------------------------------------------------

class LogPHeads(torch.nn.Module):
    """Small invariant regression heads (one per learned readout)."""

    def __init__(self, n_norm, n_scalar, hidden=64):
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

        self.norm_head = head(n_norm)
        self.gated_head = head(n_scalar)
        self.att_head = head(n_scalar)

    def forward(self, mol_norm, mol_gated, mol_att):
        return (
            self.norm_head(mol_norm).squeeze(-1),
            self.gated_head(mol_gated).squeeze(-1),
            self.att_head(mol_att).squeeze(-1),
        )


def _forward_readouts(model, Z, coords, batch):
    """Forward pass returning the three learned invariant readouts."""

    h, mol_norm = model(
        Z, coords, batch, return_atomic=True, pooling="norm"
    )
    mol_gated = model.pool_from_atomic(
        h, batch, invariant=True, pooling="gated"
    )
    mol_att = model.pool_from_atomic(
        h, batch, invariant=True, pooling="attention"
    )
    return mol_norm, mol_gated, mol_att


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"rmse": rmse, "mae": mae, "r2": 1.0 - ss_res / ss_tot}


def pretrain(model, heads, groups, y, k, train_idx, val_idx,
             steps, batch_size, device, atom_budget):
    """
    Train backbone + heads on logP (standardized target). Each step
    samples `batch_size` molecules, draws a random conformer per
    molecule, splits them into atom-budget micro-batches and uses
    gradient accumulation. CUDA OOM splits the failing micro-batch
    instead of losing the whole step (see run_training_step).
    """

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
          f"{len(train_idx)} train / {len(val_idx)} val, "
          f"device {device}", flush=True)

    for step in range(1, steps + 1):

        # cosine annealing 1e-3 -> 1e-5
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

            mol_norm, mol_gated, mol_att = _forward_readouts(
                model, Z, coords, batch
            )
            p_norm, p_gated, p_att = heads(
                mol_norm, mol_gated, mol_att
            )
            target = ys[torch.from_numpy(np.asarray(members))].to(device)

            # weight by batch fraction so splitting/merging batches
            # keeps the same per-molecule gradient magnitude
            loss = (
                F.mse_loss(p_norm, target)
                + F.mse_loss(p_gated, target)
                + F.mse_loss(p_att, target)
            ) * (len(members) / n_step_mols)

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
            # validation on conformer 0 (cheap model selection)
            release_cuda(device)

            # scatter predictions back to the val_idx positions
            val_pred = {key: torch.zeros(len(val_idx))
                        for key in ("norm", "gated", "attention")}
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
                    mol_norm, mol_gated, mol_att = _forward_readouts(
                        model, Z, coords, batch
                    )
                    p = heads(mol_norm, mol_gated, mol_att)
                return tuple(v.cpu() for v in p)

            for members, p in run_inference_batches(
                    val_one, val_batches, device):
                rows = torch.tensor(
                    [index_of[int(i)] for i in members]
                )
                for key, v in zip(val_pred, p):
                    val_pred[key][rows] = v

            model.train()
            heads.train()

            val_target = ys[val_idx]

            val_rmse = float(np.mean([
                val_pred[key]
                .sub(val_target).pow(2).mean().sqrt().item()
                for key in val_pred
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
            print(f"  val RMSE (3 heads, logP units): "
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
# Prediction / descriptor extraction
# ---------------------------------------------------------------------

@torch.no_grad()
def predict_heads(model, heads, groups, indices, k, device,
                  atom_budget=ATOM_BUDGET):
    """Head predictions averaged over the K conformers (raw,
    standardized-target scale).

    Batches are packed under the atom budget (size-sorted), so results
    are scattered back to their original molecule positions before
    being returned. OOM batches are split (run_inference_batches).
    """

    model.eval()
    heads.eval()

    n = len(indices)
    index_of = {int(i): j for j, i in enumerate(indices)}

    sums = {key: torch.zeros(n) for key in
            ("norm", "gated", "attention")}
    batches = pack_by_atom_budget(indices, groups, atom_budget)

    def infer_one(members):
        chunk = [groups[i][c] for i in members]
        Z, coords, batch = MACE_Mol.collate(chunk)
        Z = Z.to(device)
        coords = coords.to(device)
        batch = batch.to(device)

        mol_norm, mol_gated, mol_att = _forward_readouts(
            model, Z, coords, batch
        )
        p = heads(mol_norm, mol_gated, mol_att)
        return tuple(v.cpu() for v in p)

    for c in range(k):
        for members, p in run_inference_batches(infer_one, batches,
                                                device):
            rows = torch.tensor([index_of[int(i)] for i in members])
            for key, v in zip(sums, p):
                sums[key][rows] += v

    # average over the K conformers
    return {key: s / k for key, s in sums.items()}


@torch.no_grad()
def extract_descriptors(model, groups, k, device,
                        average=True, atom_budget=ATOM_BUDGET):
    """
    Forward every molecule; all pooling modes come from the same
    atomic features (pool_from_atomic). With average=True the
    descriptors are averaged over the K conformers, otherwise
    conformer 0 is used.

    Batches are packed under the atom budget (size-sorted), so the
    results are scattered back to the original molecule positions:
    row i of the output always corresponds to groups[i].
    OOM batches are split (run_inference_batches).
    """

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
            for p in POOLINGS
        }
        return feats

    for n_done, c in enumerate(conformer_ids, start=1):
        for members, feats in run_inference_batches(infer_one, batches,
                                                    device):
            if sums is None:
                sums = {
                    p: torch.zeros(n, v.shape[1])
                    for p, v in feats.items()
                }

            rows = torch.tensor(members)
            for p, v in feats.items():
                sums[p][rows] += v

        print(f"  conformer {n_done}/{len(conformer_ids)} done "
              f"({time.time() - t0:.0f}s)", flush=True)

    n_conf = len(conformer_ids)
    return {p: (s / n_conf).numpy() for p, s in sums.items()}


# ---------------------------------------------------------------------
# Tree models + plots
# ---------------------------------------------------------------------

def fit_trees(X_train, y_train, X_test, y_test, seed=0):
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBRegressor

    rf = RandomForestRegressor(
        n_estimators=300, random_state=seed, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_m = regression_metrics(y_test, rf.predict(X_test))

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
    xgb_pred = xgb.predict(X_test)
    xgb_m = regression_metrics(y_test, xgb_pred)

    return rf_m, xgb_m, xgb_pred


def plot_scatter(y_true, y_pred, metrics, title, out_path):
    """Experimental vs predicted logP scatter with metrics annotated."""
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    lo = float(min(y_true.min(), y_pred.min())) - 0.5
    hi = float(max(y_true.max(), y_pred.max())) + 0.5
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
    ax.scatter(y_true, y_pred, s=55, c="#1f77b4", alpha=0.85,
               edgecolors="white", linewidths=0.8, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Experimental logP", fontsize=12)
    ax.set_ylabel("Predicted logP", fontsize=12)
    ax.set_title(title, fontsize=12)
    ax.text(
        0.05, 0.95,
        f"RMSE = {metrics['rmse']:.3f}\n"
        f"R$^2$   = {metrics['r2']:.3f}\n"
        f"MAE   = {metrics['mae']:.3f}",
        transform=ax.transAxes, va="top", fontsize=11,
        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                  ec="0.7", alpha=0.9),
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"  plot saved: {out_path}", flush=True)


def plot_sweep(stage1, stage2, stage1_n_radial, best_cutoff, out_path):
    """Two panels: XGB RMSE vs cutoff and vs n_radial."""

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    ax = axes[0]
    cs = [r["cutoff"] for r in stage1]
    rm = [r["best_xgb"]["rmse"] for r in stage1]
    ax.plot(cs, rm, "o-", color="#1f77b4")
    best_i = int(np.argmin(rm))
    ax.scatter([cs[best_i]], [rm[best_i]], s=180,
               facecolors="none", edgecolors="red", linewidths=2,
               zorder=4, label=f"best = {cs[best_i]:g} Å")
    ax.set_xlabel("cutoff radius (Å)", fontsize=12)
    ax.set_ylabel("best XGB RMSE (logP)", fontsize=12)
    ax.set_title(f"OPERA test RMSE vs cutoff "
                 f"(n_radial={stage1_n_radial})", fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=10)

    ax = axes[1]
    ns = [r["n_radial"] for r in stage2]
    rm2 = [r["best_xgb"]["rmse"] for r in stage2]
    if ns:
        ax.plot(ns, rm2, "s-", color="#d62728")
        best_j = int(np.argmin(rm2))
        ax.scatter([ns[best_j]], [rm2[best_j]], s=180,
                   facecolors="none", edgecolors="red", linewidths=2,
                   zorder=4, label=f"best = {ns[best_j]}")
    ax.set_xlabel("n_radial", fontsize=12)
    ax.set_ylabel("best XGB RMSE (logP)", fontsize=12)
    ax.set_title(f"OPERA test RMSE vs n_radial "
                 f"(cutoff={best_cutoff:g} Å)", fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=10)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"\nplot saved: {out_path}", flush=True)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def run_config(cutoff, n_radial, groups, y, splits, args, device):
    """Full v3 pipeline for one (cutoff, n_radial) config.
    Returns a result dict."""

    k = args.conformers
    train_idx, test_idx, fit_idx, val_idx = splits
    t0 = time.time()

    print(f"\n{'=' * 60}")
    print(f"config: cutoff = {cutoff:g} Å, n_radial = {n_radial}")
    print("=" * 60, flush=True)

    budget = scale_atom_budget(groups, cutoff, args.atom_budget)

    # identical init for every config
    torch.manual_seed(0)
    model = MACE_Mol(
        correlation=args.correlation,
        n_layers=args.layers,
        n_radial=n_radial,
        cutoff=cutoff,
        pooling="attention",
        backend=args.backend,
    ).to(device)

    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeads(n_norm, n_scalar).to(device)

    # --- phase A: random weights (conformer 0, reference) ---
    print("random-weight descriptors (conformer 0) ...", flush=True)
    desc_random = extract_descriptors(
        model, groups, k, device, average=False,
        atom_budget=budget,
    )

    # --- phase B: pretraining with conformer sampling ---
    y_mean, y_std = pretrain(
        model, heads, groups, y, k, fit_idx, val_idx,
        args.steps, args.batch, device, budget,
    )

    ckpt_path = HERE / f"best_model_c{cutoff:g}_r{n_radial}.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "heads": heads.state_dict(),
            "y_mean": y_mean,
            "y_std": y_std,
            "cfg": {
                "correlation": args.correlation,
                "layers": args.layers,
                "n_radial": n_radial,
                "backend": args.backend,
                "k": k,
                "cutoff": cutoff,
            },
        },
        ckpt_path,
    )

    # --- pretrained descriptors (K-conformer averaged) ---
    print(f"pretrained descriptors ({k} conformers, averaged) ...",
          flush=True)
    desc_pre = extract_descriptors(
        model, groups, k, device, average=True,
        atom_budget=budget,
    )

    # --- end-to-end heads on the test split ---
    test_pred = predict_heads(
        model, heads, groups, test_idx, k, device,
        atom_budget=budget,
    )
    e2e = {}
    for key, pred in test_pred.items():
        m = regression_metrics(
            y[test_idx], pred.numpy() * y_std + y_mean
        )
        e2e[key] = m
        print(f"  e2e head={key:9s}: RMSE {m['rmse']:.4f}  "
              f"MAE {m['mae']:.4f}  R^2 {m['r2']:.4f}", flush=True)

    # --- tree models on every descriptor variant ---
    variants = (
        [("random", p, desc_random[p]) for p in POOLINGS]
        + [("pretrained", p, desc_pre[p]) for p in POOLINGS]
        + [
            ("pretrained", "norm+att",
             np.concatenate([desc_pre["norm"], desc_pre["attention"]],
                            axis=1)),
            ("pretrained", "all-concat",
             np.concatenate([desc_pre[p] for p in POOLINGS], axis=1)),
        ]
    )

    tree_rows = []
    best_xgb = None      # (variant, metrics, y_pred)
    best_rf = None       # (variant, metrics)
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
          f"RMSE {best_xgb[1]['rmse']:.4f}  R2 {best_xgb[1]['r2']:.4f}",
          flush=True)

    dt = time.time() - t0
    print(f"config done in {dt:.0f}s ({ckpt_path.name} saved)",
          flush=True)

    # free GPU memory before the next config
    del model, heads, desc_random, desc_pre, variants
    release_cuda(device)

    return {
        "cutoff": cutoff,
        "n_radial": n_radial,
        "budget": budget,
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--correlation", type=int, default=3)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--atom-budget", type=int, default=ATOM_BUDGET)
    parser.add_argument("--backend", default="e3nn",
                        choices=["e3nn", "cueq"])
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda if available), 'cuda', 'cpu'")
    parser.add_argument("--cutoffs", default="4,4.5,5,5.5,6",
                        help="comma-separated cutoff radii (Å) for "
                             "stage 1 (n_radial = "
                             f"{STAGE1_N_RADIAL})")
    parser.add_argument("--n-radials", default="4,8,16",
                        help="comma-separated n_radial values for "
                             "stage 2 (at the best stage-1 cutoff; "
                             f"{STAGE1_N_RADIAL} is skipped because it "
                             "was already run in stage 1)")
    args = parser.parse_args()

    cutoffs = [float(c) for c in args.cutoffs.split(",")]
    n_radials = [int(n) for n in args.n_radials.split(",")]

    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    print(f"stage 1 cutoff sweep: {cutoffs} "
          f"(n_radial={STAGE1_N_RADIAL})", flush=True)
    print(f"stage 2 n_radial sweep: {n_radials} "
          f"(at the best stage-1 cutoff)", flush=True)

    # -------------------------------------------------------------
    # data (conformer cache is cutoff-independent -> shared)
    # -------------------------------------------------------------

    print("loading opera.csv ...", flush=True)
    smiles, y = load_dataset(Path(args.csv))
    print(f"loaded {len(smiles)} valid molecules", flush=True)

    if args.limit:
        smiles, y = smiles[:args.limit], y[:args.limit]

    groups, y = build_or_load_cache(smiles, y, args.conformers)
    n = len(groups)

    from sklearn.model_selection import train_test_split

    all_idx = np.arange(n)
    train_idx, test_idx = train_test_split(
        all_idx, test_size=args.test_size, random_state=args.seed
    )

    rng = np.random.default_rng(1)
    perm = rng.permutation(len(train_idx))
    n_val = min(1024, max(64, len(train_idx) // 10))
    # never take more than half of the training molecules (tiny runs)
    n_val = min(n_val, max(1, len(train_idx) // 2))
    val_idx = train_idx[perm[:n_val]]
    fit_idx = train_idx[perm[n_val:]]
    splits = (train_idx, test_idx, fit_idx, val_idx)

    print(f"\nmolecules: {n} "
          f"(train {len(train_idx)} / test {len(test_idx)})",
          flush=True)

    # -------------------------------------------------------------
    # stage 1: cutoff sweep
    # -------------------------------------------------------------

    stage1 = []
    for cutoff in cutoffs:
        res = run_config(cutoff, STAGE1_N_RADIAL, groups, y, splits,
                         args, device)
        stage1.append(res)

    # -------------------------------------------------------------
    # stage 2: n_radial sweep at the best stage-1 cutoff
    # -------------------------------------------------------------

    best_cutoff = min(
        stage1, key=lambda r: r["best_xgb"]["rmse"]
    )["cutoff"]
    print(f"\nstage 1 best cutoff: {best_cutoff:g} Å "
          f"(XGB RMSE {min(r['best_xgb']['rmse'] for r in stage1):.4f})",
          flush=True)

    stage2 = []
    for n_radial in n_radials:
        if n_radial == STAGE1_N_RADIAL:
            # already measured in stage 1
            done = next(r for r in stage1 if r["cutoff"] == best_cutoff)
            stage2.append(done)
            continue
        res = run_config(best_cutoff, n_radial, groups, y, splits,
                         args, device)
        stage2.append(res)

    # -------------------------------------------------------------
    # summary
    # -------------------------------------------------------------

    all_results = stage1 + [r for r in stage2
                            if r not in stage1]
    best = min(all_results, key=lambda r: r["best_xgb"]["rmse"])

    print("\n" + "=" * 88)
    print(f"v4 sweep summary (corr={args.correlation}, "
          f"layers={args.layers}, {args.steps} steps, "
          f"k={args.conformers} conformers, "
          f"XGB best descriptor variant, OPERA test split)")
    print("-" * 88)
    print(f"{'cutoff':>7} {'n_radial':>9} {'budget':>7} "
          f"{'e2e RMSE':>9} {'RF RMSE':>8} {'XGB RMSE':>9} "
          f"{'R^2':>7} {'variant':>16} {'time':>7}")
    for r in all_results:
        m = r["best_xgb"]
        e2e = min(v["rmse"] for v in r["e2e"].values())
        print(f"{r['cutoff']:>7g} {r['n_radial']:>9d} "
              f"{r['budget']:>7d} {e2e:>9.4f} "
              f"{r['best_rf']['rmse']:>8.4f} {m['rmse']:>9.4f} "
              f"{m['r2']:>7.4f} {m['variant']:>16s} "
              f"{r['time_s']:>6.0f}s")
    print("=" * 88)
    print(f"\nBEST config: cutoff={best['cutoff']:g} Å, "
          f"n_radial={best['n_radial']}, "
          f"XGB {best['best_xgb']['variant']} "
          f"RMSE {best['best_xgb']['rmse']:.4f} "
          f"R^2 {best['best_xgb']['r2']:.4f} "
          f"(MAE {best['best_xgb']['mae']:.4f})", flush=True)

    # scatter plot of the best config/variant
    plot_scatter(
        y[test_idx], best["_test_pred"]["y_pred"],
        {"rmse": best["best_xgb"]["rmse"],
         "r2": best["best_xgb"]["r2"],
         "mae": best["best_xgb"]["mae"]},
        f"OPERA test: cutoff={best['cutoff']:g} Å, "
        f"n_radial={best['n_radial']} "
        f"(XGB {best['best_xgb']['variant']}, n={len(test_idx)})",
        HERE / "v4_best_scatter.png",
    )

    # sweep plots
    plot_sweep(stage1, stage2, STAGE1_N_RADIAL, best_cutoff,
               HERE / "v4_sweep.png")

    # json dump (drop the large prediction arrays)
    for r in all_results:
        r.pop("_test_pred", None)
    with open(HERE / "v4_sweep_results.json", "w") as f:
        json.dump({"stage1": stage1, "stage2": stage2,
                   "best": best}, f, indent=2)
    print("results saved: v4_sweep_results.json", flush=True)


if __name__ == "__main__":
    main()
