"""MACE readout heads, pretraining and descriptor extraction."""

import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from MACE_Mol import MACE_Mol
from utils import (
    edges_per_atom,
    pack_by_atom_budget,
    release_cuda,
    run_inference_batches,
    run_training_step,
)

ATOM_CAP = {
    128: None,
    192: 128,
    256: 96,
}
LEARNED_POOLINGS = ("gated", "attention")


def config_key(cfg):
    return json.dumps(cfg, sort_keys=True)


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

    return {r: s / k for r, s in sums.items()}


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
