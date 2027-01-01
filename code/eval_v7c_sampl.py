"""
Evaluate ALL v7c scale-up models (one per config, 18 in total) on
SAMPL6 and SAMPL9.

For every unique (config, seed) record in v7c_hpo_results.jsonl
(duplicate runs of the same config are deduplicated, the LAST record
wins -- it matches the checkpoint currently on disk, since a re-run
with the same seed overwrites best_model_v7c_{hash}.pt):

1. rebuild the MACE_Mol model with the record's config and load its
   checkpoint best_model_v7c_{hash}.pt (looked up in v7cmodels/
   first, then in the working directory; falls back to the other
   backend automatically if the state dict does not match),
2. re-extract OPERA descriptors (K-conformer averaged, the record's
   HPO variant: pretrained/gated, pretrained/norm+att or
   pretrained/all-concat), re-fit RF + XGB on the OPERA training
   split (9:1, as in v7c), sanity check against the recorded
   hpo_best metrics,
3. embed the SAMPL6 / SAMPL9 molecules ONCE (k=3 conformers, shared
   by all models), extract the same descriptors with every model,
   predict with the re-fitted tree models AND the end-to-end heads,
   report RMSE / MAE / R^2.

Models are processed in order of recorded OPERA hpo_best RMSE (best
first), so hitting the --max-hours budget only loses the tail. Every
finished model is appended to v7c_sampl_results.jsonl, so the sweep
resumes where it stopped after a crash / preemption (delete a model's
line to retry it; models that errored are recorded with an "error"
field and skipped on restart as well).

v7c inference uses the train_logp_v7c versions of
extract_descriptors / predict_readouts, which retry molecules that
OOM on GPU even alone on a CPU copy of the model (important for the
192/256-channel models and the few very large OPERA molecules).

Outputs
-------
    v7c_sampl_results.jsonl   one record per model, incl. the SAMPL
                              prediction arrays (logP scale)
    v7c_sampl_summary.csv     all models, OPERA + SAMPL6/9 metrics
                              (XGB / RF / best e2e head), sorted by
                              mean SAMPL6/9 XGB RMSE
    sampl{6,9}_v7c_best{i}_XGB_pred.png
                              scatter plots for the top --plot-top
                              models (mean SAMPL XGB RMSE)
    console summary incl. comparison with the v7b best and v3

Usage
-----
    python eval_v7c_sampl.py --device cuda --backend e3nn
    python eval_v7c_sampl.py --device cpu --limit 200 --max-hours 0.05
        # smoke test: 200 molecules, stops after the time budget,
        # still prints the summary
"""

import os
import argparse
import csv
import gc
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
from train_logp_v7c import (
    LogPHeadsV6,
    config_key,
    extract_descriptors,
    predict_readouts,
    readouts_for,
    scale_atom_budget_v6,
)


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------

def load_records(jsonl_path):
    """Unique (config, init_seed) records from v7c_hpo_results.jsonl.

    The file may contain several runs for the same config (e.g. an
    e3nn run superseded by a cueq re-run); the LAST record wins,
    because a re-run with the same seed overwrites the checkpoint
    file, so the last record matches the weights on disk.
    """

    records = {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "hpo_best" not in rec:
                continue
            records[(config_key(rec["cfg"]),
                     rec["init_seed"])] = rec
    return list(records.values())


def variant_features(desc, variant):
    """Concatenate descriptor blocks following the HPO variant name.

    variant is "phase/name" with name in {norm, gated, attention,
    norm+att, all-concat}; all-concat concatenates every readout in
    the model's readout order (same as in train_logp_v7c.run_config).
    """

    name = variant.split("/", 1)[1]
    if name == "all-concat":
        parts = list(desc.keys())
    elif name == "norm+att":
        parts = ["norm", "attention"]
    else:
        parts = [name]
    return np.concatenate([desc[p] for p in parts], axis=1)


def find_checkpoint(name):
    """best_model_v7c_{hash}.pt: v7cmodels/ first, then HERE."""

    for folder in (HERE / "v7cmodels", HERE):
        p = folder / name
        if p.exists():
            return p
    return None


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


# ---------------------------------------------------------------------
# one model = full pipeline
# ---------------------------------------------------------------------

def eval_one_model(rec, ctx):
    """Full pipeline for one v7c record. Returns the result record.

    Raises on any failure; the caller records the error and moves on
    so one bad model cannot kill the whole sweep.
    """

    t0 = time.time()
    cfg = rec["cfg"]
    seed_run = rec["init_seed"]
    variant = rec["hpo_best"]["variant"]
    key = config_key(cfg)

    ckpt_name = (
        "best_model_v7c_"
        + hashlib.md5(
            (key + f"|seed={seed_run}").encode()
        ).hexdigest()[:8]
        + ".pt"
    )
    ckpt_path = find_checkpoint(ckpt_name)
    if ckpt_path is None:
        raise FileNotFoundError(
            f"checkpoint {ckpt_name} not found in v7cmodels/ or HERE"
        )
    ckpt = torch.load(ckpt_path, map_location="cpu",
                      weights_only=False)

    # build + load; fall back to the other backend if the state dict
    # does not match (e.g. a cueq-saved checkpoint)
    backends = [ctx.args.backend] + [
        b for b in ("e3nn", "cueq") if b != ctx.args.backend
    ]
    model = None
    used_backend = None
    last_err = None
    for backend in backends:
        m = None
        try:
            m = MACE_Mol(
                hidden_irreps=cfg["hidden_irreps"],
                l_max=2,
                n_radial=cfg["n_radial"],
                n_layers=ctx.args.layers,
                cutoff=cfg["cutoff"],
                radial_hidden=cfg["radial_hidden"],
                radial_basis=cfg["radial_basis"],
                pooling=cfg["pooling"],
                correlation=cfg["correlation"],
                backend=backend,
            ).to(ctx.device)
            m.load_state_dict(ckpt["model"])
        except Exception as e:          # noqa: BLE001
            last_err = e
            del m
            continue
        model, used_backend = m, backend
        break
    if model is None:
        raise RuntimeError(
            f"could not load {ckpt_path.name} with backends "
            f"{backends}: {last_err}"
        )
    if used_backend != ctx.args.backend:
        print(f"  NOTE: checkpoint loaded with backend "
              f"'{used_backend}'", flush=True)

    readouts = tuple(ckpt.get("readouts")
                     or readouts_for(cfg["pooling"]))
    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeadsV6(readouts, n_norm, n_scalar).to(ctx.device)
    heads.load_state_dict(ckpt["heads"])
    y_mean, y_std = ckpt["y_mean"], ckpt["y_std"]
    model.eval()
    heads.eval()

    # atom budget recorded during training (fallback: recompute)
    budget = rec.get("budget") or scale_atom_budget_v6(
        model, ctx.groups, cfg["cutoff"], ctx.args.atom_budget,
        ctx.e_ref, ctx.wn_ref,
    )

    # ----------------------------------------------------------
    # OPERA descriptors -> re-fit trees on the training split
    # ----------------------------------------------------------

    desc_opera = extract_descriptors(
        model, ctx.groups, ctx.k, ctx.device, readouts,
        average=True, atom_budget=budget,
    )
    X_opera = variant_features(desc_opera, variant)
    rf, xgb = fit_models(
        X_opera[ctx.train_idx], ctx.y[ctx.train_idx],
        seed=ctx.args.seed,
    )

    # sanity check: re-fitted OPERA test metrics vs the HPO record
    opera_ref = rec["hpo_best"]
    opera_rf = regression_metrics(
        ctx.y[ctx.test_idx], rf.predict(X_opera[ctx.test_idx])
    )
    opera_xgb = regression_metrics(
        ctx.y[ctx.test_idx], xgb.predict(X_opera[ctx.test_idx])
    )
    sanity_diff = abs(opera_xgb["rmse"] - opera_ref["rmse"])
    flag = ("  WARNING: != recorded" if sanity_diff > 0.02 else "")
    print(f"  OPERA test: XGB RMSE {opera_xgb['rmse']:.4f} "
          f"(recorded {opera_ref['rmse']:.4f}){flag}", flush=True)

    out = {
        "cfg": cfg,
        "init_seed": seed_run,
        "variant": variant,
        "ckpt": ckpt_path.name,
        "backend_used": used_backend,
        "budget": budget,
        "opera_ref": opera_ref,
        "opera_refit": {"xgb": opera_xgb, "rf": opera_rf},
        "opera_sanity_diff": sanity_diff,
        "sampl": {},
        "time_s": None,
    }

    # ----------------------------------------------------------
    # SAMPL6 / SAMPL9 external tests
    # ----------------------------------------------------------

    for name in ("SAMPL6", "SAMPL9"):
        sdata = ctx.sampl.get(name)
        if not sdata:
            continue

        release_cuda(ctx.device)
        desc = extract_descriptors(
            model, sdata["groups"], ctx.k, ctx.device, readouts,
            average=True, atom_budget=budget,
        )
        X = variant_features(desc, variant)

        m_out = {"y": [float(v) for v in sdata["y"]]}
        for mlname, mdl in (("XGB", xgb), ("RF", rf)):
            y_pred = mdl.predict(X)
            m = regression_metrics(sdata["y"], y_pred)
            m_out[mlname] = m
            m_out[f"{mlname}_pred"] = [
                round(float(v), 4) for v in y_pred
            ]
            print(f"  {name} {mlname:3s}: RMSE {m['rmse']:.4f}  "
                  f"MAE {m['mae']:.4f}  R^2 {m['r2']:.4f}",
                  flush=True)

        # end-to-end heads (K-conformer averaged, denormalized)
        head_pred = predict_readouts(
            model, heads, readouts, sdata["groups"],
            list(range(len(sdata["groups"]))), ctx.k, ctx.device,
            atom_budget=budget,
        )
        for r, pred in head_pred.items():
            m = regression_metrics(
                sdata["y"], pred.numpy() * y_std + y_mean
            )
            m_out[f"e2e_{r}"] = m
            m_out[f"e2e_{r}_pred"] = [
                round(float(v), 4)
                for v in (pred.numpy() * y_std + y_mean)
            ]
        e2e_best = min(
            readouts, key=lambda r: m_out[f"e2e_{r}"]["rmse"]
        )
        print(f"  {name} e2e best ({e2e_best}): RMSE "
              f"{m_out[f'e2e_{e2e_best}']['rmse']:.4f}  "
              f"R^2 {m_out[f'e2e_{e2e_best}']['r2']:.4f}",
              flush=True)

        out["sampl"][name] = m_out

    del model, heads, desc_opera, X_opera
    gc.collect()
    release_cuda(ctx.device)
    out["time_s"] = time.time() - t0
    print(f"  model done in {out['time_s']:.0f}s", flush=True)

    return out


# ---------------------------------------------------------------------
# main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0,
                        help="smoke test: keep only the first N "
                             "OPERA molecules")
    parser.add_argument("--test-size", type=float, default=0.1,
                        help="must match the v7c training split (0.1)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--atom-budget", type=int, default=2500,
                        help="base budget; the per-model budget "
                             "recorded in the HPO results is used "
                             "when available")
    parser.add_argument("--backend", default="e3nn",
                        choices=["e3nn", "cueq"],
                        help="preferred backend; the other one is "
                             "tried automatically if a checkpoint "
                             "does not load")
    parser.add_argument("--device", default="auto",
                        help="'auto' (cuda if available), 'cuda', "
                             "'cpu'")
    parser.add_argument("--max-hours", type=float, default=48.0,
                        help="stop starting new models after this "
                             "wall-clock budget (<=0: unlimited); "
                             "the summary is still printed")
    parser.add_argument("--plot-top", type=int, default=3,
                        help="scatter plots for the top N models")
    parser.add_argument(
        "--results",
        default=str(HERE / "v7c_sampl_results.jsonl"))
    parser.add_argument(
        "--summary",
        default=str(HERE / "v7c_sampl_summary.csv"))
    args = parser.parse_args()

    k = args.conformers
    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    t_start = time.time()

    def hours_elapsed():
        return (time.time() - t_start) / 3600.0

    # -------------------------------------------------------------
    # 1. all unique v7c models, best (recorded OPERA hpo RMSE) first
    # -------------------------------------------------------------

    hpo_jsonl = HERE / "v7c_hpo_results.jsonl"
    if not hpo_jsonl.exists():
        raise FileNotFoundError(f"{hpo_jsonl} not found")
    records = load_records(hpo_jsonl)
    records.sort(key=lambda r: r["hpo_best"]["rmse"])
    print(f"{len(records)} unique v7c models to evaluate "
          f"(best recorded OPERA hpo XGB RMSE first)", flush=True)

    results_path = Path(args.results)
    done = set()
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done.add((config_key(rec["cfg"]),
                          rec["init_seed"]))
        print(f"resumed: {len(done)} models already in "
              f"{results_path.name}", flush=True)

    # -------------------------------------------------------------
    # 2. data: OPERA cache + split; SAMPL embeddings (shared once)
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

    # reference quantities for the budget fallback
    ref_model = MACE_Mol()   # 32x0e + 32x1o + 32x2e defaults
    wn_ref = ref_model.blocks[0].radial_to_weights[-1].out_features
    del ref_model
    e_ref = edges_per_atom(groups, REF_CUTOFF)

    sampl = {}
    for name in ("SAMPL6", "SAMPL9"):
        csv_path = DATA_DIR / f"{name}_molecules.csv"
        if not csv_path.exists():
            print(f"{name}: {csv_path} not found, skipped",
                  flush=True)
            sampl[name] = None
            continue

        rows = load_sAMPL(csv_path)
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
        print(f"{name}: kept {len(sgroups)}/{len(rows)} molecules "
              f"(embedded once, shared by all models)", flush=True)
        sampl[name] = {"groups": sgroups, "y": sy}

    ctx = SimpleNamespace(
        args=args, here=HERE, device=device, k=k, groups=groups,
        y=y, train_idx=train_idx, test_idx=test_idx, sampl=sampl,
        e_ref=e_ref, wn_ref=wn_ref,
    )

    # -------------------------------------------------------------
    # 3. sweep all models (resume + time budget)
    # -------------------------------------------------------------

    n_session = 0
    for i, rec in enumerate(records, start=1):
        if (config_key(rec["cfg"]), rec["init_seed"]) in done:
            continue

        if (args.max_hours > 0
                and hours_elapsed() >= args.max_hours):
            print(f"\n[budget] --max-hours reached after "
                  f"{hours_elapsed():.1f} h; stopping before model "
                  f"{i}/{len(records)}", flush=True)
            break

        c = rec["cfg"]
        print(f"\n{'=' * 68}")
        print(f"### model {i}/{len(records)}  "
              f"(recorded OPERA hpo XGB RMSE "
              f"{rec['hpo_best']['rmse']:.4f})")
        print(f"{c}")
        print("=" * 68, flush=True)

        try:
            out = eval_one_model(rec, ctx)
        except Exception as e:          # noqa: BLE001
            print(f"  ERROR: {e}", flush=True)
            gc.collect()
            release_cuda(device)
            out = {"cfg": c, "init_seed": rec["init_seed"],
                   "error": str(e)}

        done.add((config_key(rec["cfg"]), rec["init_seed"]))
        with open(results_path, "a") as f:
            f.write(json.dumps(out) + "\n")
        n_session += 1

    # -------------------------------------------------------------
    # 4. summary
    # -------------------------------------------------------------

    all_out, errored = [], []
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if "error" in r:
                    errored.append(r)
                elif "sampl" in r:
                    all_out.append(r)

    def mean_sampl_xgb(r):
        vals = [r["sampl"][n]["XGB"]["rmse"]
                for n in ("SAMPL6", "SAMPL9")
                if r["sampl"].get(n)]
        return float(np.mean(vals)) if vals else float("inf")

    all_out.sort(key=mean_sampl_xgb)

    print(f"\n{'=' * 100}")
    print(f"v7c SAMPL sweep summary: {len(all_out)} models "
          f"evaluated"
          + (f", {len(errored)} errored" if errored else "")
          + f" ({n_session} this session, "
          f"{hours_elapsed():.1f} h wall clock)")
    print("sorted by mean SAMPL6/9 XGB RMSE")
    print("-" * 100)
    print(f"{'n_rad':>5} {'r_hid':>5} {'hidden_irreps':>26} "
          f"{'opera':>6} "
          f"{'S6_XGB':>7} {'S6_R2':>6} {'S9_XGB':>7} {'S9_R2':>6} "
          f"{'mean':>6}")
    for r in all_out[:15]:
        c = r["cfg"]
        s6 = r["sampl"].get("SAMPL6", {}).get("XGB")
        s9 = r["sampl"].get("SAMPL9", {}).get("XGB")
        if not (s6 and s9):
            continue
        print(f"{c['n_radial']:>5d} "
              f"{c['radial_hidden']:>5d} "
              f"{c['hidden_irreps']:>26s} "
              f"{r['opera_ref']['rmse']:>6.4f} "
              f"{s6['rmse']:>7.4f} {s6['r2']:>6.4f} "
              f"{s9['rmse']:>7.4f} {s9['r2']:>6.4f} "
              f"{mean_sampl_xgb(r):>6.4f}")
    print("=" * 100, flush=True)

    # -------------------------------------------------------------
    # summary csv (all evaluated models + errored ones at the end)
    # -------------------------------------------------------------

    header = [
        "n_rad", "r_hid", "hidden_irreps", "variant", "ckpt",
        "backend", "opera_RMSE", "opera_MAE", "opera_R2",
        "refit_XGB_RMSE", "sanity_diff", "S_mean_XGB_RMSE",
    ]
    for tag in ("S6", "S9"):
        header += [
            f"{tag}_XGB_RMSE", f"{tag}_XGB_MAE", f"{tag}_XGB_R2",
            f"{tag}_RF_RMSE", f"{tag}_RF_MAE", f"{tag}_RF_R2",
            f"{tag}_e2e_RMSE", f"{tag}_e2e_MAE", f"{tag}_e2e_R2",
            f"{tag}_e2e_head",
        ]
    header += ["time_s", "error"]

    with open(args.summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        for r in all_out:
            c = r["cfg"]
            row = {
                "n_rad": c["n_radial"],
                "r_hid": c["radial_hidden"],
                "hidden_irreps": c["hidden_irreps"],
                "variant": r["variant"],
                "ckpt": r["ckpt"],
                "backend": r.get("backend_used", ""),
                "opera_RMSE": round(r["opera_ref"]["rmse"], 4),
                "opera_MAE": round(r["opera_ref"]["mae"], 4),
                "opera_R2": round(r["opera_ref"]["r2"], 4),
                "refit_XGB_RMSE": round(
                    r["opera_refit"]["xgb"]["rmse"], 4),
                "sanity_diff": round(r["opera_sanity_diff"], 4),
                "S_mean_XGB_RMSE": round(mean_sampl_xgb(r), 4),
            }
            for tag, name in (("S6", "SAMPL6"), ("S9", "SAMPL9")):
                s = r["sampl"].get(name)
                if not s:
                    continue
                for ml in ("XGB", "RF"):
                    m = s[ml]
                    row[f"{tag}_{ml}_RMSE"] = round(m["rmse"], 4)
                    row[f"{tag}_{ml}_MAE"] = round(m["mae"], 4)
                    row[f"{tag}_{ml}_R2"] = round(m["r2"], 4)
                e2e = {kk: v for kk, v in s.items()
                       if kk.startswith("e2e_")
                       and not kk.endswith("_pred")}
                if e2e:
                    bk = min(e2e, key=lambda kk: e2e[kk]["rmse"])
                    row[f"{tag}_e2e_RMSE"] = round(
                        e2e[bk]["rmse"], 4)
                    row[f"{tag}_e2e_MAE"] = round(
                        e2e[bk]["mae"], 4)
                    row[f"{tag}_e2e_R2"] = round(e2e[bk]["r2"], 4)
                    row[f"{tag}_e2e_head"] = bk[len("e2e_"):]
            row["time_s"] = round(r.get("time_s") or 0.0, 1)
            w.writerow(row)
        for r in errored:
            c = r["cfg"]
            w.writerow({
                "n_rad": c.get("n_radial"),
                "r_hid": c.get("radial_hidden"),
                "hidden_irreps": c.get("hidden_irreps"),
                "error": r.get("error", ""),
            })
    print(f"summary csv: {args.summary} "
          f"({len(all_out)} models + {len(errored)} errored)",
          flush=True)

    # scatter plots for the top models
    for rank, r in enumerate(all_out[:args.plot_top], start=1):
        for name in ("SAMPL6", "SAMPL9"):
            s = r["sampl"].get(name)
            if not s or "XGB_pred" not in s:
                continue
            y_true = np.asarray(s["y"])
            y_pred = np.asarray(s["XGB_pred"])
            plot_scatter(
                y_true, y_pred, s["XGB"],
                f"{name}: v7c rank {rank} ({r['variant']}) "
                f"predicted vs experimental logP (n={len(y_true)})",
                HERE / (f"{name.lower()}_v7c_best{rank}"
                        f"_XGB_pred.png"),
            )

    # comparison of the best model with the v7b best and v3
    if all_out:
        best = all_out[0]
        print(f"\nbest on SAMPL (mean XGB RMSE "
              f"{mean_sampl_xgb(best):.4f}):\n  {best['cfg']}",
              flush=True)
        v7b_ref = {
            "SAMPL6": (0.2256, 0.8854),
            "SAMPL9": (0.8760, 0.8471),
        }
        v3_ref = {
            "SAMPL6": (0.5624, 0.2879),
            "SAMPL9": (1.0085, 0.7974),
        }
        for name in ("SAMPL6", "SAMPL9"):
            s = best["sampl"].get(name)
            if not s:
                continue
            v7b, v3 = v7b_ref[name], v3_ref[name]
            print(f"  {name}: v7c XGB RMSE {s['XGB']['rmse']:.4f} "
                  f"(R2 {s['XGB']['r2']:.4f})  ||  v7b best "
                  f"{v7b[0]:.4f} (R2 {v7b[1]:.4f})  ||  v3 "
                  f"{v3[0]:.4f} (R2 {v3[1]:.4f})", flush=True)


if __name__ == "__main__":
    main()
