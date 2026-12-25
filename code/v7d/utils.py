"""Devices, atom-budget batching, metrics, plots and tree models."""

import gc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from MACE_Mol import radius_graph

ATOM_BUDGET = 2500
REF_CUTOFF = 5.0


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


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {"rmse": rmse, "mae": mae, "r2": 1.0 - ss_res / ss_tot}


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
