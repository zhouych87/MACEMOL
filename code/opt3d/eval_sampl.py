"""对 HPO 各配置臂的已保存检查点做 SAMPL6/9 外部评测。

不重新训练：加载 checkpoints/{tag}_split*.pt，按检查点内保存的归一化
统计量推理，报告逐模型 mean±std 与 10 模型集成 RMSE。
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_eval as t
from model import build_model
from run_hpo import ARMS, BASE

RESULTS = HERE / "sampl_eval_arms.jsonl"


def evaluate():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="",
                        help="checkpoint tag prefix, e.g. v2_")
    parser.add_argument("--include-old-baseline", action="store_true",
                        help="also evaluate the pre-libset opt3d_* checkpoints")
    parser.add_argument("--results",
                        default=str(HERE / "sampl_eval_arms.jsonl"))
    parser.add_argument("--summary",
                        default=str(HERE / "sampl_eval_arms_summary.csv"))
    parser.add_argument("--hpo-results",
                        default=str(HERE / "hpo_stage1_results.jsonl"))
    parser.add_argument("--baseline-file",
                        default=str(HERE / "opt3d_10split_results.jsonl"))
    cli = parser.parse_args()
    results_path = Path(cli.results)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    sampl = t.sampl_descriptors(SimpleNamespace(sl=t.DEFAULT_SL,
                                                ns=t.DEFAULT_NS))
    ckpt_dir = HERE / "checkpoints"
    records, done = [], set()
    if results_path.exists():
        with open(results_path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    records.append(record)
                    done.add((record["tag"], record["split_seed"]))

    # (checkpoint tag, arm key, config override)；arm key 用于汇总分组。
    jobs = [(f"{cli.prefix}{name}", name, ARMS[name]) for name in ARMS]
    if cli.include_old_baseline:
        jobs = [("opt3d", "opt3d", {})] + jobs
    for tag, _, override in jobs:
        config = {**BASE, **override}
        for split_seed in range(10):
            if (tag, split_seed) in done:
                continue
            ckpt_path = ckpt_dir / f"{tag}_split{split_seed}.pt"
            if not ckpt_path.exists():
                continue
            state = torch.load(ckpt_path, map_location=device,
                               weights_only=False)
            torch.manual_seed(split_seed + 1)
            model = build_model(
                device=device, desc_dim=state["desc_dim"],
                hidden_dims=tuple(state.get("desc_dims",
                                            (256, 128))),
                out_dim=int(state.get("h_dim", 64)),
                readout_hidden_dims=tuple(
                    state.get("readout_dims", (256, 128, 16))),
                dropout=float(state.get("dropout", 0.0)))
            model.load_state_dict(state["model_state_dict"])

            record = {"tag": tag, "split_seed": split_seed, "sampl": {}}
            for name, data in sampl.items():
                xs = (data["X"] - state["x_mean"]) / state["x_std"]
                pred = t.predict_normalized(model, xs, device)
                pred = pred * (state["y_max"] - state["y_min"]) + state["y_min"]
                record["sampl"][name] = {
                    **t.regression_metrics(data["y"], pred),
                    "pred": [float(v) for v in pred],
                }
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            records.append(record)
            with open(results_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            s6 = record["sampl"]["SAMPL6"]["rmse"]
            s9 = record["sampl"]["SAMPL9"]["rmse"]
            print(f"{tag:14s} split {split_seed}: S6 {s6:.4f}  S9 {s9:.4f}",
                  flush=True)

    val_by_tag = {}
    if cli.baseline_file and Path(cli.baseline_file).exists():
        for record in [json.loads(line) for line in
                       open(cli.baseline_file, encoding="utf-8")
                       if line.strip()]:
            if "error" not in record:
                val_by_tag.setdefault("opt3d", []).append(
                    record.get("val", {}).get("rmse",
                                              record["best_val_rmse"]))
    if Path(cli.hpo_results).exists():
        for record in [json.loads(line) for line in
                       open(cli.hpo_results, encoding="utf-8")
                       if line.strip()]:
            if "error" not in record:
                val_by_tag.setdefault(record["arm"], []).append(
                    record.get("val", {}).get("rmse",
                                              record["best_val_rmse"]))

    rows = []
    for tag, arm_key, _ in jobs:
        items = [r for r in records if r["tag"] == tag
                 and len(r.get("sampl", {})) == 2]
        if len(items) != 10:
            continue
        row = {"tag": tag, "n": len(items),
               "val_rmse_mean": float(
                   np.mean(val_by_tag.get(arm_key, [np.nan])))}
        for short, name in (("S6", "SAMPL6"), ("S9", "SAMPL9")):
            y_true = sampl[name]["y"]
            for key in ("rmse", "mae", "r2"):
                values = [r["sampl"][name][key] for r in items]
                row[f"{short}_{key}_mean"] = float(np.mean(values))
                row[f"{short}_{key}_std"] = float(np.std(values))
            ensemble = np.mean([r["sampl"][name]["pred"] for r in items],
                               axis=0)
            row[f"{short}_ens_rmse"] = t.regression_metrics(
                y_true, ensemble)["rmse"]
        rows.append(row)

    fields = ["tag", "n", "val_rmse_mean",
              "S6_rmse_mean", "S6_rmse_std", "S6_ens_rmse",
              "S6_mae_mean", "S6_mae_std", "S6_r2_mean", "S6_r2_std",
              "S9_rmse_mean", "S9_rmse_std", "S9_ens_rmse",
              "S9_mae_mean", "S9_mae_std", "S9_r2_mean", "S9_r2_std"]
    rows.sort(key=lambda r: r["S6_ens_rmse"])
    out = Path(cli.summary)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        import csv
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                             for k, v in row.items()})

    print(f"\n{'tag':14s} {'valRMSE':>8s} {'S6±std':>15s} {'S6ens':>7s} "
          f"{'S9±std':>15s} {'S9ens':>7s}", flush=True)
    for row in rows:
        print(f"{row['tag']:14s} {row['val_rmse_mean']:8.4f} "
              f"{row['S6_rmse_mean']:7.4f}±{row['S6_rmse_std']:.4f} "
              f"{row['S6_ens_rmse']:7.4f} "
              f"{row['S9_rmse_mean']:7.4f}±{row['S9_rmse_std']:.4f} "
              f"{row['S9_ens_rmse']:7.4f}", flush=True)
    print(f"summary csv: {out}", flush=True)
    print("SAMPL EVAL FINISHED", flush=True)


if __name__ == "__main__":
    evaluate()
