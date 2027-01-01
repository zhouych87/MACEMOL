"""OPT3D 超参数实验：所有候选使用相同 OPERA 10 次划分。

筛查和组合阶段只读取 OPERA 验证/测试指标，不计算 SAMPL，避免在外部
测试集上选模。最终结果由 train_eval.py 对最优配置重新生成。
"""

import argparse
import csv
import gc
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_eval as t

BASE = {
    "desc_dims": "256,128", "h_dim": 64,
    "readout_dims": "256,128,16", "dropout": 0.0,
    "lr": 5e-4, "weight_decay": 1e-4, "batch": 512,
}

# 单轴实验只改变一个因素；后续组合实验追加在同一字典中。
ARMS = {
    "BASELINE": {},
    "H32": {"h_dim": 32},
    "H128": {"h_dim": 128},
    "RO_128_64_16": {"readout_dims": "128,64,16"},
    "RO_128_64": {"readout_dims": "128,64"},
    "RO_256_128_64": {"readout_dims": "256,128,64"},
    "RO_512_256_64": {"readout_dims": "512,256,64"},
    "DESC_128_64": {"desc_dims": "128,64"},
    "DESC_512_256": {"desc_dims": "512,256"},
    "DROP05": {"dropout": 0.05},
    "DROP10": {"dropout": 0.10},
    "WD1E3": {"weight_decay": 1e-3},
    "LR3E4": {"lr": 3e-4},
    "LR1E3": {"lr": 1e-3},
}
DEFAULT_ARMS = ["BASELINE"] + [name for name in ARMS if name != "BASELINE"]


def load_records(path):
    records = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
    return records


def mean_std(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std())


def write_summary(records, baseline, path, n_splits):
    groups = {}
    for record in records:
        if "error" not in record:
            groups.setdefault(record["arm"], []).append(record)
    if baseline:
        groups["BASELINE"] = baseline

    rows = []
    for arm, items in groups.items():
        items = sorted(items, key=lambda r: r["split_seed"])
        val = [r.get("val", {}).get("rmse", r["best_val_rmse"])
               for r in items]
        test = [r["opera"]["rmse"] for r in items]
        row = {
            "arm": arm, "n": len(items),
            "val_rmse_mean": mean_std(val)[0],
            "val_rmse_std": mean_std(val)[1],
            "test_rmse_mean": mean_std(test)[0],
            "test_rmse_std": mean_std(test)[1],
            "test_mae_mean": np.mean([r["opera"]["mae"] for r in items]),
            "test_r2_mean": np.mean([r["opera"]["r2"] for r in items]),
            "fit_rmse_mean": (np.mean([r["fit"]["rmse"] for r in items])
                              if all("fit" in r for r in items) else np.nan),
            "params_m": (items[0].get("n_params", 0) / 1e6
                         if items[0].get("n_params") else np.nan),
            "config": json.dumps(items[0].get("config", BASE),
                                 ensure_ascii=False),
        }
        row["generalization_gap"] = row["val_rmse_mean"] - row["fit_rmse_mean"]
        rows.append(row)
    rows.sort(key=lambda r: (r["n"] != n_splits, r["val_rmse_mean"]))

    fields = ["arm", "n", "val_rmse_mean", "val_rmse_std",
              "test_rmse_mean", "test_rmse_std", "test_mae_mean",
              "test_r2_mean", "fit_rmse_mean", "generalization_gap",
              "params_m", "config"]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v
                             for k, v in row.items()})

    print("\n当前排序（按 OPERA 验证集 RMSE）", flush=True)
    print("arm                 n   val_RMSE    test_RMSE   fit_RMSE  params_M",
          flush=True)
    for row in rows:
        print(f"{row['arm']:20s} {row['n']:2d}  {row['val_rmse_mean']:.4f}"
              f"      {row['test_rmse_mean']:.4f}      "
              f"{row['fit_rmse_mean']:.4f}     {row['params_m']:.3f}",
              flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=999)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--valid-every", type=int, default=5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--tag-prefix", default="")
    parser.add_argument("--baseline-file", default=None,
                        help="外部基线 jsonl，并入汇总的 BASELINE 组；"
                             "BASELINE 实验臂在本作业内运行时无需提供")
    parser.add_argument("--results",
                        default=str(HERE / "hpo_stage1_results.jsonl"))
    parser.add_argument("--summary",
                        default=str(HERE / "hpo_stage1_summary.csv"))
    args = parser.parse_args()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    smiles, y = t.load_opera(t.LOGP_DIR / "opera.csv")
    data = t.load_conformer_cache(
        smiles, y, 3, t.CACHE_DIR / "conformers_opera_k3.npz")
    descriptor_args = SimpleNamespace(
        sl=t.DEFAULT_SL, ns=t.DEFAULT_NS, workers=args.workers,
        recompute_descriptors=False)
    x, y = t.opera_descriptors(data, descriptor_args)

    results_path = Path(args.results)
    records = load_records(results_path)
    done = {(r["arm"], r["split_seed"]) for r in records if "error" not in r}
    baseline = ([r for r in load_records(args.baseline_file)
                 if "error" not in r] if args.baseline_file else [])
    arms = [name.strip() for name in args.arms.split(",") if name.strip()]
    print(f"待运行实验臂: {arms}; 已完成记录: {len(done)}; "
          f"检查点前缀: '{args.tag_prefix}'", flush=True)

    for arm in arms:
        if arm not in ARMS:
            raise KeyError(f"未知实验臂 {arm}")
        config = {**BASE, **ARMS[arm]}
        print(f"\n{'#'*78}\n实验臂 {arm}: {config}", flush=True)
        for split_seed in range(args.n_splits):
            if (arm, split_seed) in done:
                continue
            train_args = SimpleNamespace(
                **config, tag=f"{args.tag_prefix}{arm}",
                sl=t.DEFAULT_SL, ns=t.DEFAULT_NS,
                epochs=args.epochs, patience=args.patience,
                valid_every=args.valid_every)
            try:
                record = t.train_split(split_seed, x, y, {}, train_args,
                                       device)
            except Exception as exc:
                traceback.print_exc()
                record = {"split_seed": split_seed, "error": str(exc)}
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
            record["arm"] = arm
            records.append(record)
            with open(results_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        write_summary(records, baseline, args.summary, args.n_splits)

    write_summary(records, baseline, args.summary, args.n_splits)
    print("HPO FINISHED", flush=True)


if __name__ == "__main__":
    main()
