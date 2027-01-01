"""Train/evaluate OPT3D -> Bamboo-Mixer logP models.

Protocol: ten random 9:1 OPERA splits, a complete model retrain per split,
and external SAMPL6/SAMPL9 evaluation. Reports both mean+/-std across the
ten models and the ten-prediction ensemble, never a single-split SAMPL value.
"""

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from rdkit import Chem, RDLogger
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
CODE_DIR = HERE.parent
DATA_DIR = Path(os.environ.get('MACEMOL_DATA_DIR', str(CODE_DIR.parent / 'data')))
LOGP_DIR = DATA_DIR if (DATA_DIR / 'opera.csv').exists() else CODE_DIR
CACHE_DIR = Path(os.environ.get('MACEMOL_CACHE_DIR', str(LOGP_DIR / 'cache')))
CACHE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CODE_DIR))

from model import build_model, count_params
from opt3d import (DEFAULT_NS, DEFAULT_SL, DESC_VERSION,
                   atom_weight_matrix, compute_opt3d, descriptor_key,
                   opt3d_from_coords, save_descriptor_cache)

RDLogger.DisableLog("rdApp.*")


def load_opera(path):
    """The same SMILES cleaning as the existing OPERA logP pipeline."""
    smiles, logp = [], []
    with open(path, encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 2:
                continue
            smi = row[0].strip().split("|")[0]
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            fragments = Chem.GetMolFrags(mol, asMols=True)
            if len(fragments) > 1:
                mol = max(fragments, key=lambda m: m.GetNumAtoms())
                smi = Chem.MolToSmiles(mol)
            smiles.append(smi)
            logp.append(float(row[1]))
    return smiles, np.asarray(logp, dtype=np.float64)


def load_sampl(path):
    names, smiles, logp = [], [], []
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            names.append(row.get("moleculars") or row.get("molecular"))
            smiles.append(row["SMILES"])
            logp.append(float(row["log_P"]))
    return names, smiles, np.asarray(logp, dtype=np.float64)


def load_conformer_cache(smiles, y, k, cache_path):
    """Load the existing k=3 cache and recover its kept-SMILES subsequence."""
    key = hashlib.sha256(
        "\n".join(smiles).encode() + f"|k={k}".encode()
    ).hexdigest()[:16]
    data = np.load(cache_path, allow_pickle=False)
    if str(data["key"]) != key:
        raise ValueError(f"conformer cache key mismatch: {cache_path}")

    offsets = data["offsets"]
    z_flat = data["Z"]
    n_kept = (len(offsets) - 1) // k
    explicit_z = []
    for smi in smiles:
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        explicit_z.append(np.array(
            [a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64))

    kept_indices, cursor = [], 0
    for j in range(n_kept):
        cached_z = z_flat[offsets[j * k]:offsets[j * k + 1]]
        cached_y = data["y"][j]
        found = None
        for i in range(cursor, len(smiles)):
            if (abs(y[i] - cached_y) < 1e-12
                    and np.array_equal(explicit_z[i], cached_z)):
                found = i
                break
        if found is None:
            raise ValueError(f"cannot align cached molecule {j} to OPERA")
        kept_indices.append(found)
        cursor = found + 1

    return {
        "smiles": [smiles[i] for i in kept_indices],
        "y": data["y"],
        "offsets": offsets,
        "Z": z_flat,
        "pos": data["pos"],
        "k": k,
    }


_WORK_DATA = None
_WORK_SL = DEFAULT_SL
_WORK_NS = DEFAULT_NS


def _opera_descriptor_worker(index):
    mol = Chem.AddHs(Chem.MolFromSmiles(_WORK_DATA["smiles"][index]))
    weights = atom_weight_matrix(mol)
    k = _WORK_DATA["k"]
    offsets = _WORK_DATA["offsets"]
    descriptors = []
    for c in range(k):
        start, stop = offsets[index * k + c:index * k + c + 2]
        descriptors.append(opt3d_from_coords(
            weights, _WORK_DATA["pos"][start:stop],
            sL=_WORK_SL, ns=_WORK_NS))
    return index, np.mean(descriptors, axis=0).astype(np.float32)


def opera_descriptors(data, args):
    cache_path = (CACHE_DIR / f"opt3d_opera_sL{args.sl}_Ns{args.ns}"
                  f"_k{data['k']}_{DESC_VERSION}.npz")
    key = descriptor_key(data["smiles"], args.sl, args.ns, data["k"])
    if cache_path.exists() and not args.recompute_descriptors:
        cached = np.load(cache_path, allow_pickle=False)
        if str(cached["key"]) == key:
            print(f"loaded OPT3D descriptors: {cache_path.name} "
                  f"{cached['X'].shape}", flush=True)
            return cached["X"], cached["y"]

    global _WORK_DATA, _WORK_SL, _WORK_NS
    _WORK_DATA, _WORK_SL, _WORK_NS = data, args.sl, args.ns
    n_mol = len(data["smiles"])
    x = np.empty((n_mol, 9 * args.ns), dtype=np.float32)
    print(f"computing OPT3D for {n_mol} OPERA molecules x {data['k']} "
          f"conformers with {args.workers} workers ...", flush=True)
    started = time.time()
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers) as pool:
            iterator = pool.imap_unordered(
                _opera_descriptor_worker, range(n_mol), chunksize=16)
            for done, (index, desc) in enumerate(iterator, 1):
                x[index] = desc
                if done % 500 == 0 or done == n_mol:
                    print(f"  {done}/{n_mol} ({time.time()-started:.0f}s)",
                          flush=True)
    else:
        for index in range(n_mol):
            _, x[index] = _opera_descriptor_worker(index)
            if (index + 1) % 500 == 0 or index + 1 == n_mol:
                print(f"  {index+1}/{n_mol} ({time.time()-started:.0f}s)",
                      flush=True)
    if not np.isfinite(x).all():
        raise ValueError("non-finite OPT3D descriptor encountered")
    save_descriptor_cache(cache_path, x, data["smiles"], data["y"],
                          args.sl, args.ns, data["k"])
    print(f"saved descriptors: {cache_path}", flush=True)
    return x, data["y"]


def sampl_descriptors(args):
    output = {}
    for name in ("SAMPL6", "SAMPL9"):
        names, smiles, y = load_sampl(LOGP_DIR / f"{name}_molecules.csv")
        kept_names, descriptors, kept_y = [], [], []
        for mol_name, smi, target in zip(names, smiles, y):
            try:
                desc = compute_opt3d(smi, sL=args.sl, ns=args.ns,
                                     n_conformers=3)
            except ValueError as exc:
                print(f"  WARNING: {name}/{mol_name}: {exc}; skipped",
                      flush=True)
                continue
            kept_names.append(mol_name)
            descriptors.append(desc)
            kept_y.append(target)
        output[name] = {
            "names": kept_names,
            "X": np.asarray(descriptors, dtype=np.float32),
            "y": np.asarray(kept_y, dtype=np.float64),
        }
        print(f"{name}: {len(kept_y)}/{len(y)} molecules", flush=True)
    return output


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    error = y_pred - y_true
    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def parse_dims(value):
    if isinstance(value, str):
        return tuple(int(v.strip()) for v in value.split(",") if v.strip())
    return tuple(value)


def build_splits(n, split_seed):
    all_idx = np.arange(n)
    train_idx, test_idx = train_test_split(
        all_idx, test_size=0.1, random_state=split_seed)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(train_idx))
    n_val = min(1024, max(64, len(train_idx) // 10))
    val_idx = train_idx[perm[:n_val]]
    fit_idx = train_idx[perm[n_val:]]
    return train_idx, test_idx, fit_idx, val_idx


def predict_normalized(model, x, device, batch_size=2048):
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(
                x[start:start + batch_size], dtype=torch.float32,
                device=device)
            predictions.append(model(batch)["logP"].cpu().numpy())
    return np.concatenate(predictions)


def train_split(split_seed, x, y, sampl, args, device):
    started = time.time()
    tag = getattr(args, "tag", "opt3d")
    desc_dims = parse_dims(getattr(args, "desc_dims", "256,128"))
    h_dim = int(getattr(args, "h_dim", 64))
    readout_dims = parse_dims(getattr(args, "readout_dims", "256,128,16"))
    dropout = float(getattr(args, "dropout", 0.0))
    train_idx, test_idx, fit_idx, val_idx = build_splits(len(y), split_seed)
    print(f"\n{'='*72}\n[{tag}] split {split_seed}: train {len(train_idx)} "
          f"(fit {len(fit_idx)} / val {len(val_idx)}), test {len(test_idx)}",
          flush=True)

    # Leakage-free feature and target normalization from the fit part only.
    x_mean = x[fit_idx].mean(axis=0, dtype=np.float64).astype(np.float32)
    x_std = x[fit_idx].std(axis=0, dtype=np.float64).astype(np.float32)
    x_std[x_std < 1e-8] = 1.0
    xn = (x - x_mean) / x_std
    y_min, y_max = float(y[fit_idx].min()), float(y[fit_idx].max())
    yn = ((y - y_min) / (y_max - y_min)).astype(np.float32)

    torch.manual_seed(split_seed + 1)
    model = build_model(device=device, desc_dim=x.shape[1],
                        hidden_dims=desc_dims, out_dim=h_dim,
                        readout_hidden_dims=readout_dims, dropout=dropout)
    if split_seed == 0:
        print(f"OPT3DLogPPredictor: {count_params(model)/1e6:.3f}M parameters; "
              f"desc={desc_dims}, h_all={h_dim}, readout={readout_dims}, "
              f"dropout={dropout}", flush=True)
    optimizer = torch.optim.RAdam(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.9, patience=3, threshold=1e-6,
        min_lr=1e-7)
    loss_fn = torch.nn.MSELoss()

    x_fit = torch.as_tensor(xn[fit_idx], device=device)
    y_fit = torch.as_tensor(yn[fit_idx], device=device)
    x_val = torch.as_tensor(xn[val_idx], device=device)
    y_val = torch.as_tensor(yn[val_idx], device=device)

    ckpt_dir = HERE / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{tag}_split{split_seed}.pt"
    best_val, best_epoch, stale = float("inf"), -1, 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(fit_idx), device=device)
        epoch_loss, n_seen = 0.0, 0
        for start in range(0, len(fit_idx), args.batch):
            indices = permutation[start:start + args.batch]
            pred = model(x_fit[indices])["logP"]
            loss = loss_fn(pred, y_fit[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite loss at split {split_seed}, epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss) * len(indices)
            n_seen += len(indices)

        if epoch % args.valid_every != 0 and epoch != args.epochs:
            continue
        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)["logP"]
            val_loss = float(loss_fn(val_pred, y_val))
        val_rmse = val_loss ** 0.5 * (y_max - y_min)
        scheduler.step(val_rmse)
        if val_rmse < best_val:
            best_val, best_epoch, stale = val_rmse, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "desc_dim": x.shape[1],
                "desc_dims": desc_dims, "h_dim": h_dim,
                "readout_dims": readout_dims, "dropout": dropout,
                "x_mean": x_mean, "x_std": x_std,
                "y_min": y_min, "y_max": y_max,
                "split_seed": split_seed, "epoch": epoch,
                "val_rmse": val_rmse, "sL": args.sl, "Ns": args.ns,
            }, ckpt_path)
            print(f"  epoch {epoch:4d}: train MSE {epoch_loss/n_seen:.6f}, "
                  f"val RMSE {val_rmse:.4f} (best saved)", flush=True)
        else:
            stale += 1
        if stale >= args.patience:
            print(f"  early stop at epoch {epoch}; best epoch {best_epoch}",
                  flush=True)
            break

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    fit_pred = predict_normalized(model, xn[fit_idx], device)
    fit_pred = fit_pred * (y_max - y_min) + y_min
    val_pred = predict_normalized(model, xn[val_idx], device)
    val_pred = val_pred * (y_max - y_min) + y_min
    test_pred = predict_normalized(model, xn[test_idx], device)
    test_pred = test_pred * (y_max - y_min) + y_min
    record = {
        "split_seed": split_seed,
        "tag": tag,
        "n_params": count_params(model),
        "config": {"desc_dims": desc_dims, "h_dim": h_dim,
                   "readout_dims": readout_dims, "dropout": dropout,
                   "lr": args.lr, "weight_decay": args.weight_decay,
                   "batch": args.batch},
        "best_epoch": best_epoch,
        "best_val_rmse": best_val,
        "fit": regression_metrics(y[fit_idx], fit_pred),
        "val": regression_metrics(y[val_idx], val_pred),
        "opera": regression_metrics(y[test_idx], test_pred),
        "sampl": {},
        "time_s": time.time() - started,
    }
    print(f"  OPERA test: RMSE {record['opera']['rmse']:.4f}, "
          f"MAE {record['opera']['mae']:.4f}, "
          f"R2 {record['opera']['r2']:.4f}", flush=True)

    for name, data in sampl.items():
        xs = (data["X"] - x_mean) / x_std
        pred = predict_normalized(model, xs, device)
        pred = pred * (y_max - y_min) + y_min
        record["sampl"][name] = {
            **regression_metrics(data["y"], pred),
            "pred": [float(v) for v in pred],
        }
        print(f"  {name}: RMSE {record['sampl'][name]['rmse']:.4f}, "
              f"MAE {record['sampl'][name]['mae']:.4f}, "
              f"R2 {record['sampl'][name]['r2']:.4f}", flush=True)

    del model, optimizer, x_fit, y_fit, x_val, y_val, xn
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return record


def plot_sampl(y_true, y_pred, metrics, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    low = min(float(np.min(y_true)), float(np.min(y_pred))) - 0.3
    high = max(float(np.max(y_true)), float(np.max(y_pred))) + 0.3
    ax.plot([low, high], [low, high], "k--", lw=1)
    ax.scatter(y_true, y_pred, s=42, color="#1769aa", edgecolor="white",
               linewidth=0.5)
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="Experimental logP",
           ylabel="OPT3D predicted logP", title=title)
    ax.text(0.04, 0.96,
            f"RMSE = {metrics['rmse']:.3f}\nMAE = {metrics['mae']:.3f}\n"
            f"$R^2$ = {metrics['r2']:.3f}",
            transform=ax.transAxes, va="top")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def summarize(records, sampl, args):
    ok = sorted((r for r in records if "error" not in r),
                key=lambda r: r["split_seed"])
    if not ok:
        print("no successful splits to summarize", flush=True)
        return
    header = ["split", "best_epoch", "opera_rmse", "opera_mae", "opera_r2",
              "S6_rmse", "S6_mae", "S6_r2", "S9_rmse", "S9_mae", "S9_r2",
              "time_s"]
    rows = []
    for r in ok:
        rows.append({
            "split": r["split_seed"], "best_epoch": r["best_epoch"],
            **{f"opera_{k}": r["opera"][k] for k in ("rmse", "mae", "r2")},
            **{f"S6_{k}": r["sampl"]["SAMPL6"][k]
               for k in ("rmse", "mae", "r2")},
            **{f"S9_{k}": r["sampl"]["SAMPL9"][k]
               for k in ("rmse", "mae", "r2")},
            "time_s": r["time_s"],
        })

    print(f"\n{'='*100}\nOPT3D summary over {len(ok)} splits", flush=True)
    print("split  OPERA_RMSE  S6_RMSE  S9_RMSE  best_epoch")
    for row in rows:
        print(f"{row['split']:>5}  {row['opera_rmse']:>10.4f}  "
              f"{row['S6_rmse']:>7.4f}  {row['S9_rmse']:>7.4f}  "
              f"{row['best_epoch']:>10}")
    for key in ("opera_rmse", "opera_mae", "opera_r2", "S6_rmse",
                "S6_mae", "S6_r2", "S9_rmse", "S9_mae", "S9_r2"):
        values = np.array([row[key] for row in rows])
        print(f"{key:12s}: {values.mean():.4f} +/- {values.std():.4f}",
              flush=True)

    stem = Path(args.summary).stem.replace("_summary", "")
    for name, prefix in (("SAMPL6", "S6"), ("SAMPL9", "S9")):
        y_true = sampl[name]["y"]
        ensemble = np.mean([r["sampl"][name]["pred"] for r in ok], axis=0)
        metrics = regression_metrics(y_true, ensemble)
        print(f"{name} {len(ok)}-prediction ensemble: "
              f"RMSE {metrics['rmse']:.4f}, MAE {metrics['mae']:.4f}, "
              f"R2 {metrics['r2']:.4f}", flush=True)
        plot_sampl(y_true, ensemble, metrics,
                   f"{name}: OPT3D {len(ok)}-model ensemble",
                   HERE / f"{name.lower()}_{stem}_pred.png")

    with open(args.summary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                             for k, v in row.items()})
        numeric = [k for k in header if k not in ("split", "best_epoch")]
        for label, fn in (("mean", np.mean), ("std", np.std)):
            writer.writerow({"split": label, **{
                k: round(float(fn([row[k] for row in rows])), 6)
                for k in numeric}})
    print(f"summary csv: {args.summary}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=999)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--desc-dims", default="256,128")
    parser.add_argument("--h-dim", type=int, default=64)
    parser.add_argument("--readout-dims", default="256,128,16")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--tag", default="opt3d")
    parser.add_argument("--valid-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--sl", type=float, default=DEFAULT_SL)
    parser.add_argument("--ns", type=int, default=DEFAULT_NS)
    parser.add_argument("--recompute-descriptors", action="store_true")
    parser.add_argument("--results",
                        default=str(HERE / "opt3d_10split_results.jsonl"))
    parser.add_argument("--summary",
                        default=str(HERE / "opt3d_10split_summary.csv"))
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}; sL={args.sl}, Ns={args.ns}, "
          f"descriptor dim={9*args.ns}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    smiles, y = load_opera(LOGP_DIR / "opera.csv")
    conformer_path = CACHE_DIR / "conformers_opera_k3.npz"
    if not conformer_path.exists():
        from train_logp_v4 import build_or_load_cache
        print("building conformer cache via ETKDGv3 + MMFF ...", flush=True)
        build_or_load_cache(smiles, y, 3, cache_name="conformers_opera_k3.npz")
    data = load_conformer_cache(smiles, y, 3, conformer_path)
    print(f"OPERA: {len(data['y'])} usable molecules", flush=True)
    x, y = opera_descriptors(data, args)
    sampl = sampl_descriptors(args)

    results_path = Path(args.results)
    records, done = [], set()
    if results_path.exists():
        with open(results_path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    records.append(record)
                    if "error" not in record:
                        done.add(record["split_seed"])
        print(f"resuming: {len(done)} successful splits", flush=True)

    for split_seed in range(args.n_splits):
        if split_seed in done:
            continue
        try:
            record = train_split(split_seed, x, y, sampl, args, device)
        except Exception as exc:
            traceback.print_exc()
            record = {"split_seed": split_seed, "error": str(exc)}
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        records.append(record)
        with open(results_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    summarize(records, sampl, args)
    print("FINISHED", flush=True)


if __name__ == "__main__":
    main()
