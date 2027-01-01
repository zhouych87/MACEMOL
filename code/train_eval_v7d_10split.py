"""
Final robustness protocol: 10 random OPERA splits, full pipeline
retrained per split, external SAMPL6/9 test.

Motivation: every SAMPL number so far (v7 / v7b / v7c) comes from a
single OPERA split (train_test_split random_state=0) -- the NN
pretraining fit/val cut, the RF/XGB refit split and the e2e heads all
share it, so the SAMPL6/9 metrics are single-split point values with
no error bars. This script measures how much the external metrics
actually move across data splits.

Config = the v7 best on OPERA (RMSE 0.4329), chosen on in-domain data
only (selection on SAMPL would leak the test set):
    n_radial=16, radial_hidden=256, hidden_irreps 128x0e+128x1o+128x2e,
    cutoff 3.5, bessel, gated pooling, correlation 3, 4 layers.
Tree features = pretrained/all-concat (the variant of the v7 best
record).

For split_seed in 0..9:
  1. split OPERA 9:1 (random_state=split_seed), carve fit/val inside
     the train part with default_rng(split_seed) -- the same protocol
     as train_logp_v7c.main, with the split seed driving both cuts,
  2. build the model with a fresh weight init per run (init seed =
     split seed + 1) and pretrain 900 steps (fit/val): a complete
     retrain per run -- both the data split AND the weight init vary,
  3. extract OPERA + SAMPL6/9 descriptors (inf/nan sanitized), refit
     RF/XGB on the split's train part, predict SAMPL6/9 with the trees
     and the end-to-end heads.

Outputs
-------
    v7d_10split_results.jsonl   one record per split; successful
                                splits are skipped on rerun (delete a
                                split's line to force a retrain;
                                errored splits are retried on restart)
    v7d_10split_summary.csv     per-split metrics + mean/std rows
    sampl{6,9}_<results-stem>_XGB_pred.png
                                scatter of the 10-split mean tree
                                prediction vs experimental logP
    console summary incl. comparison with the single-split v7 value,
    the v7b best and v3

Usage
-----
    python train_eval_v7d_10split.py --device cuda --backend e3nn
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
    oom_counters,
    pick_device,
    plot_scatter,
    regression_metrics,
    release_cuda,
    reset_oom_counters,
)
from train_logp_v7c import (
    ATOM_CAP,
    LogPHeadsV6,
    _sanitize_desc,
    config_key,
    extract_descriptors,
    pretrain,
    predict_readouts,
    readouts_for,
    scale_atom_budget_v6,
)
from eval_v7c_sampl import fit_models, variant_features


# v7 best config (selected on OPERA only) + its descriptor variant
CFG = {
    "hidden_irreps": "128x0e + 128x1o + 128x2e",
    "n_radial": 16,
    "radial_hidden": 256,
    "cutoff": 3.5,
    "radial_basis": "bessel",
    "pooling": "gated",
    "correlation": 3,
}
VARIANT = "pretrained/all-concat"
VARIANTS = ("pretrained/gated", "pretrained/norm+att", VARIANT)


def build_splits(n, split_seed, test_size=0.1):
    """The train_logp_v7c.main protocol with the split seed driving
    both the 9:1 cut and the fit/val carve."""

    from sklearn.model_selection import train_test_split

    all_idx = np.arange(n)
    train_idx, test_idx = train_test_split(
        all_idx, test_size=test_size, random_state=split_seed
    )
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(len(train_idx))
    n_val = min(1024, max(64, len(train_idx) // 10))
    n_val = min(n_val, max(1, len(train_idx) // 2))
    val_idx = train_idx[perm[:n_val]]
    fit_idx = train_idx[perm[n_val:]]
    return train_idx, test_idx, fit_idx, val_idx


def best_e2e(m):
    """(metrics, head name) of the best end-to-end head in a SAMPL
    metric dict."""

    e2e = {k: v for k, v in m.items()
           if k.startswith("e2e_") and not k.endswith("_pred")}
    bk = min(e2e, key=lambda k: e2e[k]["rmse"])
    return e2e[bk], bk[len("e2e_"):]


def run_split(split_seed, ctx):
    """Full pipeline for one OPERA split. Raises on failure."""

    t0 = time.time()
    cfg = CFG
    k = ctx.k
    # zero the OOM drop counters so this split's record states how many
    # molecules the run had to drop (the counters are module-level in
    # train_logp_v4 and are shared by pretraining and descriptor
    # extraction)
    reset_oom_counters()
    train_idx, test_idx, fit_idx, val_idx = build_splits(
        len(ctx.groups), split_seed
    )

    print(f"\n{'=' * 68}")
    print(f"### split {split_seed}/{ctx.args.n_splits - 1}: "
          f"train {len(train_idx)} (fit {len(fit_idx)} / "
          f"val {len(val_idx)}) / test {len(test_idx)}")
    print("=" * 68, flush=True)

    # complete retrain: fresh weight init per run (the previous
    # fixed-init run used seed 0 for all 10 splits)
    init_seed = split_seed + 1
    torch.manual_seed(init_seed)
    model = MACE_Mol(
        hidden_irreps=cfg["hidden_irreps"],
        l_max=2,
        n_radial=cfg["n_radial"],
        n_layers=ctx.args.layers,
        cutoff=cfg["cutoff"],
        radial_hidden=cfg["radial_hidden"],
        radial_basis=cfg["radial_basis"],
        pooling=cfg["pooling"],
        correlation=cfg["correlation"],
        backend=ctx.args.backend,
    ).to(ctx.device)

    readouts = readouts_for(cfg["pooling"])
    n_norm = sum(mul for mul, _ in model.hidden_irreps)
    n_scalar = model.scalar_irreps.dim
    heads = LogPHeadsV6(readouts, n_norm, n_scalar).to(ctx.device)

    budget = scale_atom_budget_v6(
        model, ctx.groups, cfg["cutoff"], ctx.args.atom_budget,
        ctx.e_ref, ctx.wn_ref,
    )

    n_ch = int(cfg["hidden_irreps"].split("x")[0])
    cap = ATOM_CAP.get(n_ch)
    fit_use, val_use = fit_idx, val_idx
    if cap is not None:
        fit_use = np.array(
            [i for i in fit_idx
             if ctx.groups[i][0][0].shape[0] <= cap], dtype=int)
        val_use = np.array(
            [i for i in val_idx
             if ctx.groups[i][0][0].shape[0] <= cap], dtype=int)
        n_drop = ((len(fit_idx) - len(fit_use))
                  + (len(val_idx) - len(val_use)))
        print(f"  atom cap {cap} ({n_ch} channels): {n_drop} "
              f"oversized molecule(s) excluded from NN pretraining",
              flush=True)

    y_mean, y_std, pretrain_ok = pretrain(
        model, heads, readouts, ctx.groups, ctx.y, k,
        fit_use, val_use, ctx.args.steps, ctx.args.batch,
        ctx.device, budget,
    )
    if not pretrain_ok:
        print("  WARNING: pretraining failed in all attempts; "
              "continuing with current weights", flush=True)

    ckpt = ctx.here / (
        "best_model_v7d_"
        + hashlib.md5(
            (config_key(cfg)
             + f"|split={split_seed}|init={init_seed}"
             f"|steps={ctx.args.steps}|k={ctx.k}"
             f"|corr={cfg['correlation']}").encode()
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
            "cfg": cfg,
            "split_seed": split_seed,
        },
        ckpt,
    )

    # descriptors (OPERA once, SAMPL6/9 once per split)
    desc = extract_descriptors(
        model, ctx.groups, k, ctx.device, readouts,
        average=True, atom_budget=budget,
    )
    _sanitize_desc(desc, f"OPERA split {split_seed}")

    sdesc = {}
    for name, sdata in ctx.sampl.items():
        release_cuda(ctx.device)
        d = extract_descriptors(
            model, sdata["groups"], k, ctx.device, readouts,
            average=True, atom_budget=budget,
        )
        _sanitize_desc(d, name)
        sdesc[name] = d

    # trees per variant; SAMPL predictions with each variant
    opera, sampl_out = {}, {}
    for v in VARIANTS:
        X = variant_features(desc, v)
        rf, xgb = fit_models(
            X[train_idx], ctx.y[train_idx], seed=ctx.args.seed
        )
        opera[v] = {
            "rf": regression_metrics(
                ctx.y[test_idx], rf.predict(X[test_idx])),
            "xgb": regression_metrics(
                ctx.y[test_idx], xgb.predict(X[test_idx])),
        }
        vname = v.split("/", 1)[1]
        print(f"  OPERA test {vname:11s}: "
              f"XGB RMSE {opera[v]['xgb']['rmse']:.4f}  "
              f"RF RMSE {opera[v]['rf']['rmse']:.4f}", flush=True)

        for name, sdata in ctx.sampl.items():
            Xs = variant_features(sdesc[name], v)
            m = {"y": [float(t) for t in sdata["y"]]}
            for mlname, mdl in (("XGB", xgb), ("RF", rf)):
                yp = mdl.predict(Xs)
                m[mlname] = regression_metrics(sdata["y"], yp)
                m[f"{mlname}_pred"] = [round(float(t), 4) for t in yp]
            sampl_out.setdefault(name, {})[vname] = m

    # end-to-end heads (K-conformer averaged, denormalized)
    test_pred = predict_readouts(
        model, heads, readouts, ctx.groups, test_idx, k, ctx.device,
        atom_budget=budget,
    )
    e2e_opera = {}
    for r, p in test_pred.items():
        e2e_opera[r] = regression_metrics(
            ctx.y[test_idx], p.numpy() * y_std + y_mean
        )
    for name, sdata in ctx.sampl.items():
        hp = predict_readouts(
            model, heads, readouts, sdata["groups"],
            list(range(len(sdata["groups"]))), k, ctx.device,
            atom_budget=budget,
        )
        for r, p in hp.items():
            pred = p.numpy() * y_std + y_mean
            sampl_out[name][f"e2e_{r}"] = regression_metrics(
                sdata["y"], pred)
            sampl_out[name][f"e2e_{r}_pred"] = [
                round(float(t), 4) for t in pred
            ]

    # per-split console summary (primary variant)
    for name in ctx.sampl:
        m = sampl_out[name]["all-concat"]
        em, head = best_e2e(sampl_out[name])
        print(f"  {name} all-concat: "
              f"XGB RMSE {m['XGB']['rmse']:.4f} R2 {m['XGB']['r2']:.4f} | "
              f"RF {m['RF']['rmse']:.4f} | "
              f"e2e({head}) {em['rmse']:.4f}", flush=True)

    dt = time.time() - t0
    print(f"  split done in {dt:.0f}s ({ckpt.name} saved)", flush=True)

    del model, heads, desc, sdesc
    gc.collect()
    release_cuda(ctx.device)

    return {
        "split_seed": split_seed,
        "init_seed": init_seed,
        "steps": ctx.args.steps,
        "k": ctx.k,
        "cfg": cfg,
        "variant": VARIANT,
        "budget": budget,
        "pretrain_ok": pretrain_ok,
        "readouts": list(readouts),
        "opera": opera,
        "opera_e2e": e2e_opera,
        "sampl": sampl_out,
        # molecules that did not fit on the device and were dropped;
        # a non-zero count means the run is not protocol-identical to
        # a run that dropped nothing
        "oom_dropped_molecules": oom_counters(),
        "time_s": dt,
    }


# ---------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------

def summarize(records, ctx, args):
    ok = sorted((r for r in records if "error" not in r),
                key=lambda r: r["split_seed"])
    errored = [r for r in records if "error" in r]
    if not ok:
        print("no successful splits; nothing to summarize", flush=True)
        return

    rows = []
    for r in ok:
        s6, s9 = r["sampl"]["SAMPL6"], r["sampl"]["SAMPL9"]
        e6, h6 = best_e2e(s6)
        e9, h9 = best_e2e(s9)
        rows.append({
            "split": r["split_seed"],
            "opera_xgb": r["opera"][VARIANT]["xgb"]["rmse"],
            "opera_best": min(v["xgb"]["rmse"]
                              for v in r["opera"].values()),
            "S6_XGB": s6["all-concat"]["XGB"]["rmse"],
            "S6_XGB_R2": s6["all-concat"]["XGB"]["r2"],
            "S6_RF": s6["all-concat"]["RF"]["rmse"],
            "S6_e2e": e6["rmse"],
            "S6_e2e_head": h6,
            "S9_XGB": s9["all-concat"]["XGB"]["rmse"],
            "S9_XGB_R2": s9["all-concat"]["XGB"]["r2"],
            "S9_RF": s9["all-concat"]["RF"]["rmse"],
            "S9_e2e": e9["rmse"],
            "S9_e2e_head": h9,
            "time_s": r.get("time_s") or 0.0,
        })

    stem = Path(args.summary).stem.replace("_summary", "")
    print(f"\n{'=' * 100}")
    print(f"{stem} summary ({len(ok)} splits"
          + (f", {len(errored)} errored" if errored else "")
          + f", config {CFG['n_radial']}/{CFG['radial_hidden']}/"
          f"{CFG['hidden_irreps'].split('x')[0]}ch "
          f"variant {VARIANT.split('/', 1)[1]})")
    print(f"per run: data split seed = run index, weight-init seed = "
          f"run index + 1 (complete retrain; tree fit seed fixed at "
          f"{args.seed})")
    print("-" * 100)
    print(f"{'split':>5} {'opera':>6} {'S6_XGB':>7} {'S6_R2':>6} "
          f"{'S6_RF':>6} {'S6_e2e':>6} {'S9_XGB':>7} {'S9_R2':>6} "
          f"{'S9_RF':>6} {'S9_e2e':>6} {'min':>5}")
    for row in rows:
        print(f"{row['split']:>5d} {row['opera_xgb']:>6.4f} "
              f"{row['S6_XGB']:>7.4f} {row['S6_XGB_R2']:>6.4f} "
              f"{row['S6_RF']:>6.4f} {row['S6_e2e']:>6.4f} "
              f"{row['S9_XGB']:>7.4f} {row['S9_XGB_R2']:>6.4f} "
              f"{row['S9_RF']:>6.4f} {row['S9_e2e']:>6.4f} "
              f"{row['time_s'] / 60:>5.0f}")

    def agg(key):
        v = np.array([row[key] for row in rows])
        return float(v.mean()), float(v.std())

    print("-" * 100)
    stats = {}
    for key, label in (
        ("opera_xgb", "OPERA test XGB"),
        ("S6_XGB", "SAMPL6 XGB"),
        ("S6_XGB_R2", "SAMPL6 XGB R2"),
        ("S6_RF", "SAMPL6 RF"),
        ("S6_e2e", "SAMPL6 e2e best"),
        ("S9_XGB", "SAMPL9 XGB"),
        ("S9_XGB_R2", "SAMPL9 XGB R2"),
        ("S9_RF", "SAMPL9 RF"),
        ("S9_e2e", "SAMPL9 e2e best"),
    ):
        mu, sd = agg(key)
        stats[key] = (mu, sd)
        print(f"{label:22s}: {mu:.4f} +/- {sd:.4f}   "
              f"[{min(row[key] for row in rows):.4f}, "
              f"{max(row[key] for row in rows):.4f}]")

    # variant comparison on the SAMPL sets (tree RMSE only)
    print("-" * 100)
    for v in VARIANTS:
        vname = v.split("/", 1)[1]
        vals = {
            name: np.mean([
                r["sampl"][name][vname]["XGB"]["rmse"] for r in ok
            ])
            for name in ("SAMPL6", "SAMPL9")
        }
        print(f"variant {vname:11s}: S6 {vals['SAMPL6']:.4f}  "
              f"S9 {vals['SAMPL9']:.4f}  "
              f"mean {(vals['SAMPL6'] + vals['SAMPL9']) / 2:.4f}")

    # 10-split mean prediction (tree ensemble across splits)
    for name in ("SAMPL6", "SAMPL9"):
        y_true = np.asarray(
            ok[0]["sampl"][name]["all-concat"]["y"])
        pred = np.mean([
            r["sampl"][name]["all-concat"]["XGB_pred"] for r in ok
        ], axis=0)
        m = regression_metrics(y_true, pred)
        print(f"{name} 10-split mean pred: RMSE {m['rmse']:.4f}  "
              f"MAE {m['mae']:.4f}  R2 {m['r2']:.4f}", flush=True)
        plot_scatter(
            y_true, pred, m,
            f"{name}: {stem} mean XGB prediction vs "
            f"experimental logP (n={len(y_true)})",
            HERE / f"{name.lower()}_{stem}_XGB_pred.png",
        )

    # reference comparison
    refs = {
        "v7 single split (this cfg)": {
            "SAMPL6": (0.2952, 0.8039), "SAMPL9": (0.8771, 0.8467)},
        "v7b best": {
            "SAMPL6": (0.2256, 0.8854), "SAMPL9": (0.8760, 0.8471)},
        "v3": {
            "SAMPL6": (0.5624, 0.2879), "SAMPL9": (1.0085, 0.7974)},
    }
    print("-" * 100)
    for name, key in (("SAMPL6", "S6_XGB"), ("SAMPL9", "S9_XGB")):
        mu, sd = stats[key]
        r2 = stats[key.replace("RMSE", "") + "_R2"][0]
        line = f"{name}: 10-split XGB {mu:.4f} +/- {sd:.4f} " \
               f"(R2 {r2:.4f})"
        for ref, vals in refs.items():
            line += f"  ||  {ref} {vals[name][0]:.4f}"
        print(line, flush=True)

    # summary csv
    header = ["split", "opera_xgb", "opera_best",
              "S6_XGB", "S6_XGB_R2", "S6_RF", "S6_e2e", "S6_e2e_head",
              "S9_XGB", "S9_XGB_R2", "S9_RF", "S9_e2e", "S9_e2e_head",
              "time_s"]
    num_keys = [k for k in header
                if k not in ("split", "S6_e2e_head", "S9_e2e_head")]
    with open(args.summary, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, restval="")
        w.writeheader()
        for row in rows:
            w.writerow({**row,
                        **{k: round(row[k], 4) for k in num_keys
                           if k != "time_s"},
                        "time_s": round(row["time_s"], 1)})
        for agg_name, agg_fn in (("mean", np.mean), ("std", np.std)):
            w.writerow({
                "split": agg_name,
                **{k: round(float(agg_fn(
                       [row[k] for row in rows])), 4)
                   for k in num_keys},
            })
        for r in errored:
            w.writerow({"split": r.get("split_seed"),
                        "opera_xgb": r.get("error", "")})
    print(f"summary csv: {args.summary}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(DATA_DIR / "opera.csv"))
    parser.add_argument("--limit", type=int, default=0,
                        help="smoke test: keep only the first N "
                             "OPERA molecules")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0,
                        help="tree-model fit seed (fixed across "
                             "splits)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--cutoff", type=float, default=3.5)
    parser.add_argument("--correlation", type=int, default=3,
                        help="correlation order of the MACE blocks")
    parser.add_argument("--atom-budget", type=int, default=2500)
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--backend", default="e3nn",
                        choices=["e3nn", "cueq"])
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--results",
        default=str(HERE / "v7d_10split_results.jsonl"))
    parser.add_argument(
        "--summary",
        default=str(HERE / "v7d_10split_summary.csv"))
    args = parser.parse_args()

    CFG["cutoff"] = args.cutoff
    CFG["correlation"] = args.correlation

    ctx = build_ctx(args)
    run_all_splits(ctx, args)


def build_ctx(args):
    """OPERA conformer cache + SAMPL embeddings shared by all splits."""

    k = args.conformers
    device = pick_device(args.device)
    print(f"device: {device}, backend: {args.backend}", flush=True)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # -------------------------------------------------------------
    # data: OPERA cache + split; SAMPL embeddings (shared once)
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

    ref_model = MACE_Mol()
    wn_ref = ref_model.blocks[0].radial_to_weights[-1].out_features
    del ref_model
    e_ref = edges_per_atom(groups, REF_CUTOFF)

    sampl = {}
    for name in ("SAMPL6", "SAMPL9"):
        csv_path = DATA_DIR / f"{name}_molecules.csv"
        if not csv_path.exists():
            print(f"{name}: {csv_path} not found, skipped", flush=True)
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
        sampl[name] = {
            "groups": sgroups,
            "y": np.asarray(sy, dtype=np.float64),
        }
        print(f"{name}: kept {len(sgroups)}/{len(rows)} molecules",
              flush=True)

    return SimpleNamespace(
        args=args, here=HERE, device=device, k=k, groups=groups,
        y=y, sampl=sampl, e_ref=e_ref, wn_ref=wn_ref,
    )


def run_all_splits(ctx, args):
    # -------------------------------------------------------------
    # loop splits (resume)
    # -------------------------------------------------------------

    results_path = Path(args.results)
    done = set()
    records = []
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                records.append(rec)
                if "error" not in rec:   # errored splits are retried
                    done.add(rec["split_seed"])
        print(f"resumed: {len(done)} successful splits already in "
              f"{results_path.name}", flush=True)

    for s in range(args.n_splits):
        if s in done:
            continue
        try:
            out = run_split(s, ctx)
        except Exception as e:          # noqa: BLE001
            print(f"  ERROR: {e}", flush=True)
            gc.collect()
            release_cuda(device)
            out = {"split_seed": s, "cfg": CFG, "error": str(e)}
        records.append(out)
        done.add(s)
        with open(results_path, "a") as f:
            f.write(json.dumps(out) + "\n")

    summarize(records, ctx, args)


if __name__ == "__main__":
    main()
