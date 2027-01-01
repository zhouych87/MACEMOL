"""
logP prediction on opera.csv with the MACE-like descriptor (GPU-ready).

Improvements over the v2 run (corr=3, layers=3, 250 steps, single
conformer; best XGB RMSE 0.738):

1. Deeper backbone: n_layers=4.
2. More pretraining: 900 steps (cosine annealing, early stopping).
3. Multi-conformer: K=3 ETKDG conformers per molecule.
   * pretraining samples a random conformer per molecule each step
     (geometric augmentation),
   * final descriptors are averaged over the K conformers,
   * end-to-end heads average predictions over the K conformers.

GPU notes
---------
* --device auto|cuda|cpu (default auto).
* --backend cueq uses cuEquivariance kernels (pip install
  cuequivariance-torch, NVIDIA GPU); --backend e3nn is portable.
* Memory safety: the per-edge tensor-product weight tensor is
  [n_edges, ~11k]; training keeps one per layer for backward. Batches
  are therefore packed under a total-ATOM budget (--atom-budget,
  default 2500) with gradient accumulation, so large molecules never
  share a batch and peak memory stays bounded.
* Conformers are cached in conformers_opera_k{K}.npz.

Usage
-----
    python train_logp_v3.py                                # full run
    python train_logp_v3.py --device cuda --backend cueq   # GPU + cuEquivariance
    python train_logp_v3.py --limit 200 --steps 10         # smoke test
"""

import os
import argparse
import gc
import hashlib
import math
import sys
import time
from pathlib import Path
import joblib
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")   # 服务器无显示环境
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
from train_logp import load_dataset, embed_3d

POOLINGS = ("sum", "mean", "gated", "attention", "norm")

# per-batch total atom count cap (see module docstring)
ATOM_BUDGET = 2500




def pick_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("cuda requested but torch.cuda.is_available() "
                           "is False")
    return name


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


# ---------------------------------------------------------------------
# Multi-conformer cache
# ---------------------------------------------------------------------

def build_or_load_cache(smiles, y, k, base_seed=42):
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
    cache = CACHE_DIR / f"conformers_opera_k{k}.npz"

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
    gradient accumulation.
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
        n_micro = len(micro)

        opt.zero_grad()
        try:
            running = 0.0
            for m in micro:
                # random conformer per molecule
                chunk = [
                    groups[i][int(rng.integers(k))] for i in m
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
                target = ys[torch.from_numpy(np.asarray(m))].to(device)

                loss = (
                    F.mse_loss(p_norm, target)
                    + F.mse_loss(p_gated, target)
                    + F.mse_loss(p_att, target)
                ) / n_micro

                loss.backward()
                running += loss.item()

            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step_loss = running
        except RuntimeError as e:
            # rare OOM on micro-batches dominated by very large
            # molecules: skip the step and release cached blocks
            if "out of memory" not in str(e):
                raise
            opt.zero_grad(set_to_none=True)
            if device == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            print(f"  step {step}: skipped OOM batch", flush=True)
            continue

        if step % 10 == 0:
            print(f"  step {step:4d}/{steps}  lr {lr:.2e}  "
                  f"loss {step_loss:.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

        if step % eval_every == 0 or step == steps:
            # validation on conformer 0 (cheap model selection)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

            # scatter predictions back to the val_idx positions
            val_pred = {key: torch.zeros(len(val_idx))
                        for key in ("norm", "gated", "attention")}
            index_of = {int(i): j for j, i in enumerate(val_idx)}
            val_batches = pack_by_atom_budget(val_idx, groups,
                                              atom_budget)

            with torch.no_grad():
                for m in val_batches:
                    chunk = [groups[i][0] for i in m]
                    Z, coords, batch = MACE_Mol.collate(chunk)
                    Z = Z.to(device)
                    coords = coords.to(device)
                    batch = batch.to(device)

                    mol_norm, mol_gated, mol_att = _forward_readouts(
                        model, Z, coords, batch
                    )
                    p = heads(mol_norm, mol_gated, mol_att)
                    rows = torch.tensor(
                        [index_of[int(i)] for i in m]
                    )
                    for key, v in zip(val_pred, p):
                        val_pred[key][rows] = v.cpu()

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


def load_sAMPL(path: Path):
    """SAMPL6/SAMPL9 csv: (id, SMILES, log_P) with varying headers."""
    import csv
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        # columns: id, SMILES, logP (header names differ between files)
        smi_col = next(i for i, h in enumerate(header)
                       if "smil" in h.lower())
        val_col = next(i for i, h in enumerate(header)
                       if "log" in h.lower())
        for row in reader:
            if len(row) <= max(smi_col, val_col):
                continue
            try:
                rows.append((row[smi_col], float(row[val_col])))
            except ValueError:
                continue
    return rows


def sampl_descriptors(model, rows, k, device, atom_budget=ATOM_BUDGET):
    """K-conformer-averaged descriptors for the SAMPL molecules."""
    groups = []
    y = []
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
            groups.append(confs)
            y.append(logp)
        else:
            print(f"  WARNING: could not embed {smi}; skipped",
                  flush=True)

    desc = extract_descriptors(
        model, groups, k, device, average=True,
        atom_budget=atom_budget,
    )
    return desc, np.asarray(y, dtype=np.float64), groups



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


def variant_features(desc, name):
    """Feature matrix of a descriptor variant from the pooling dict."""

    if name == "norm+att":
        return np.concatenate(
            [desc["norm"], desc["attention"]], axis=1
        )
    if name == "all-concat":
        return np.concatenate([desc[p] for p in POOLINGS], axis=1)
    return desc[name]


def evaluate_external(model, MLmodel, variant, k, device,
                      atom_budget, mlname):
    """Test the saved best model (RF or XGB) on SAMPL6 / SAMPL9.

    `variant` is the descriptor variant name the model was fitted on,
    so the SAMPL feature matrix is built to match its dimension.
    """

    for name in ("SAMPL6", "SAMPL9"):
        csv_path = DATA_DIR / f"{name}_molecules.csv"
        if not csv_path.exists():
            print(f"\n{name}: {csv_path} not found, skipped",
                  flush=True)
            continue

        print(f"\n{'=' * 60}")
        print(f"external test: {name}")
        print("=" * 60, flush=True)

        rows = load_sAMPL(csv_path)
        print(f"{len(rows)} molecules loaded", flush=True)

        desc, y_true, groups = sampl_descriptors(
            model, rows, k, device, atom_budget
        )

        # features matching the variant the model was fitted on
        X = variant_features(desc, variant)
        y_pred = MLmodel.predict(X)

        m = regression_metrics(y_true, y_pred)
        print(f"{mlname} ({variant}, {X.shape[1]} dims): "
              f"RMSE {m['rmse']:.4f}  MAE {m['mae']:.4f}  "
              f"R^2 {m['r2']:.4f}", flush=True)

        plot_scatter(
            y_true, y_pred, m,
            f"{name}: {mlname} ({variant}) predicted vs "
            f"experimental logP (n={len(y_true)})",
            HERE / f"{name.lower()}_{mlname}_pred.png",
        )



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
    being returned.
    """

    model.eval()
    heads.eval()

    n = len(indices)
    index_of = {int(i): j for j, i in enumerate(indices)}

    sums = {key: torch.zeros(n) for key in
            ("norm", "gated", "attention")}
    batches = pack_by_atom_budget(indices, groups, atom_budget)

    for c in range(k):
        for m in batches:
            chunk = [groups[i][c] for i in m]
            Z, coords, batch = MACE_Mol.collate(chunk)
            Z = Z.to(device)
            coords = coords.to(device)
            batch = batch.to(device)

            mol_norm, mol_gated, mol_att = _forward_readouts(
                model, Z, coords, batch
            )
            p = heads(mol_norm, mol_gated, mol_att)
            rows = torch.tensor([index_of[int(i)] for i in m])
            for key, v in zip(sums, p):
                sums[key][rows] += v.cpu()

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
    """

    model.eval()

    n = len(groups)
    conformer_ids = list(range(k)) if average else [0]
    batches = pack_by_atom_budget(range(n), groups, atom_budget)

    sums = None
    t0 = time.time()

    for n_done, c in enumerate(conformer_ids, start=1):
        for m in batches:
            chunk = [groups[i][c] for i in m]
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

            if sums is None:
                sums = {
                    p: torch.zeros(n, v.shape[1])
                    for p, v in feats.items()
                }

            rows = torch.tensor(m)
            for p, v in feats.items():
                sums[p][rows] += v

        print(f"  conformer {n_done}/{len(conformer_ids)} done "
              f"({time.time() - t0:.0f}s)", flush=True)

    n_conf = len(conformer_ids)
    return {p: (s / n_conf).numpy() for p, s in sums.items()}


# ---------------------------------------------------------------------
# Tree models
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
    xgb_m = regression_metrics(y_test, xgb.predict(X_test))

    return rf_m, xgb_m,rf,xgb


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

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
    args = parser.parse_args()

    k = args.conformers
    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # -------------------------------------------------------------
    # data
    # -------------------------------------------------------------

    print("loading opera.csv ...", flush=True)
    smiles, y = load_dataset(Path(args.csv))
    print(f"loaded {len(smiles)} valid molecules", flush=True)

    if args.limit:
        smiles, y = smiles[:args.limit], y[:args.limit]

    groups, y = build_or_load_cache(smiles, y, k)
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

    print(f"\nmolecules: {n} "
          f"(train {len(train_idx)} / test {len(test_idx)})",
          flush=True)

    # -------------------------------------------------------------
    # model: correlation=3, n_layers=4, built with "attention" so the
    # learned pool_score exists for the gated/attention readouts
    # -------------------------------------------------------------

    torch.manual_seed(0)
    model = MACE_Mol(
        correlation=args.correlation,
        n_layers=args.layers,
        pooling="attention",
        backend=args.backend,
    ).to(device)

    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeads(n_norm, n_scalar).to(device)

    # -------------------------------------------------------------
    # phase A: random weights (conformer 0, single)
    # -------------------------------------------------------------

    print(f"\nphase A: random weights "
          f"(correlation={args.correlation}, layers={args.layers})",
          flush=True)
    desc_random = extract_descriptors(
        model, groups, k, device, average=False,
        atom_budget=args.atom_budget,
    )

    # -------------------------------------------------------------
    # phase B: pretraining with conformer sampling
    # -------------------------------------------------------------

    y_mean, y_std = pretrain(
        model, heads, groups, y, k, fit_idx, val_idx,
        args.steps, args.batch, device, args.atom_budget,
    )

    print(f"\nphase B: pretrained weights, "
          f"descriptors averaged over {k} conformers", flush=True)
    desc_pre = extract_descriptors(
        model, groups, k, device, average=True,
        atom_budget=args.atom_budget,
    )

    # end-to-end model on the test split (conformer-averaged)
    print("\nend-to-end pretrained model (test split):", flush=True)
    test_pred = predict_heads(
        model, heads, groups, test_idx, k, device,
        atom_budget=args.atom_budget,
    )
    e2e = {}
    for key, pred in test_pred.items():
        m = regression_metrics(
            y[test_idx], pred.numpy() * y_std + y_mean
        )
        e2e[key] = m
        print(f"  head={key:9s}: RMSE {m['rmse']:.4f}  "
              f"MAE {m['mae']:.4f}  R^2 {m['r2']:.4f}", flush=True)

    # -------------------------------------------------------------
    # tree models on every descriptor variant
    # -------------------------------------------------------------

    rows = []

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

    print(f"\nfitting RandomForest + XGBoost on "
          f"{len(variants)} descriptor variants ...", flush=True)
    
    rf_RMSE_min = 100.0
    xgb_RMSE_min = 100.0
    rf_variant = None      # variant name of the best RF
    xgb_variant = None     # variant name of the best XGB
    for phase, name, X in variants:
        rf_m, xgb_m, rf_model, xgb_model = fit_trees(
            X[train_idx], y[train_idx], X[test_idx], y[test_idx],
            seed=args.seed,
        )
        if rf_m['rmse'] < rf_RMSE_min:
            rf_RMSE_min = rf_m['rmse']
            rf_variant = name
            joblib.dump(rf_model, HERE / "random_forest_model.joblib")

        if xgb_m['rmse'] < xgb_RMSE_min:
            xgb_RMSE_min = xgb_m['rmse']
            xgb_variant = name
            xgb_model.save_model(str(HERE / "xgb_model.json"))

        rows.append((phase, name, X.shape[1], rf_m, xgb_m))
        print(f"  {phase:9s} {name:11s} dim {X.shape[1]:3d}: "
              f"RF RMSE {rf_m['rmse']:.4f} R2 {rf_m['r2']:.4f} | "
              f"XGB RMSE {xgb_m['rmse']:.4f} R2 {xgb_m['r2']:.4f}",
              flush=True)

    print(f"this run: correlation={args.correlation}, "
          f"layers={args.layers}, {args.steps} steps, "
          f"k={k} conformers (averaged), backend={args.backend}")
    print("\n" + "=" * 72)
    print(f"best RF : variant {rf_variant}  RMSE {rf_RMSE_min:.4f} "
          f"-> random_forest_model.joblib")
    print(f"best XGB: variant {xgb_variant}  RMSE {xgb_RMSE_min:.4f} "
          f"-> xgb_model.json", flush=True)

    loaded_rf = joblib.load(HERE / "random_forest_model.joblib")
    evaluate_external(model, loaded_rf, rf_variant, k, device,
                      args.atom_budget, "RF")

    loaded_xgb = xgb.XGBRegressor()
    loaded_xgb.load_model(str(HERE / "xgb_model.json"))
    evaluate_external(model, loaded_xgb, xgb_variant, k, device,
                      args.atom_budget, "XGB")
    


if __name__ == "__main__":
    main()
