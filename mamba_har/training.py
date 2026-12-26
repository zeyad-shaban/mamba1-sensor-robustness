"""Training, evaluation, and latency measurement for the HAR robustness study.

Protocol highlights
-------------------
* Subject-independent train/val/test splits from :mod:`mamba_har.data`.
* The official test split is touched only once per completed run, after model
  selection by validation macro-F1.
* All models use the same optimizer/schedule/epoch budget (see ``TrainConfig``).
* Corruption-aware training is *only* online augmentation of the input window;
  the model class / internal architecture is unchanged.
* Test-time corruptions are deterministic per condition and shared across all
  models and seeds (paired evaluation).
"""

from __future__ import annotations

import copy
import json
import math
import platform
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .corruptions import (
    AUGMENT_PRESETS,
    augmentation_config_for,
    AugmentConfig,
    augment_batch,
    corruption_conditions,
    apply_condition,
)
from .data import ACTIVITY_NAMES, N_CLASSES, N_CHANNELS, SEQ_LEN, load_splits
from .models import build_model, count_parameters


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic kernels are requested for reproducibility.  If a kernel
    # lacks a deterministic implementation we fall back rather than crashing.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    model_name: str = "mamba1"
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    epochs: int = 80
    patience: int = 15
    batch_size: int = 64
    eval_batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    warmup_epochs: int = 3
    min_lr_ratio: float = 0.05
    label_smoothing: float = 0.0
    aug_preset: str = "none"  # "none" or a key in AUGMENT_PRESETS
    device: str = "auto"
    max_train_samples: int | None = None  # only for smoke tests / debugging
    evaluate_test: bool = True
    compute_latency: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Accuracy, macro-F1, per-class precision/recall/F1 and confusion matrix."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(N_CLASSES)), zero_division=0
    )
    out: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion": confusion_matrix(y_true, y_pred, labels=list(range(N_CLASSES))),
    }
    for i, name in enumerate(ACTIVITY_NAMES):
        out[f"precision_{name}"] = float(precision[i])
        out[f"recall_{name}"] = float(recall[i])
        out[f"f1_{name}"] = float(f1[i])
        out[f"support_{name}"] = int(support[i])
    return out


def _predict_logits(
    model: torch.nn.Module, X: np.ndarray, batch_size: int, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predictions, mean NLL) on X."""
    model.eval()
    preds, nll_sum = [], 0.0
    total = 0
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(X[start : start + batch_size]).to(device=device, dtype=torch.float32)
            logits = model(xb)
            logp = F.log_softmax(logits, dim=-1)
            preds.append(logits.argmax(dim=-1).cpu().numpy().astype(np.int64))
            if len(logp):
                total += logp.shape[0]
    if total:
        # NLL/CE is computed separately only when labels are available.
        pass
    return np.concatenate(preds, axis=0), np.zeros(0)


def evaluate_model(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray | None,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
    return_nll: bool = True,
) -> dict[str, Any]:
    """Evaluate a classifier on X (optionally with labels y)."""
    device = resolve_device(device) if isinstance(device, str) else device
    model.eval()
    preds, nll_sum, total = [], 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            xb = torch.from_numpy(np.asarray(X[start : start + batch_size], dtype=np.float32)).to(device)
            logits = model(xb)
            preds.append(logits.argmax(dim=-1).cpu().numpy().astype(np.int64))
            if y is not None:
                yb = torch.from_numpy(np.asarray(y[start : start + batch_size], dtype=np.int64)).to(device)
                nll_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
                total += len(yb)
    preds_arr = np.concatenate(preds, axis=0)
    if y is None:
        return {"preds": preds_arr}
    out = metric_dict(np.asarray(y), preds_arr)
    out["preds"] = preds_arr
    out["nll"] = float(nll_sum / max(total, 1)) if return_nll else float("nan")
    return out


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------
def measure_latency(
    model: torch.nn.Module,
    device: torch.device,
    batch_sizes: Sequence[int] = (1, 64),
    n_warmup: int = 20,
    n_runs: int = 100,
) -> list[dict[str, Any]]:
    """Measure forward-pass latency with warmup (CUDA events on GPU)."""
    model.eval()
    rows = []
    is_cuda = device.type == "cuda"
    if not is_cuda:
        n_warmup, n_runs = min(n_warmup, 3), min(n_runs, 20)
    with torch.inference_mode():
        for bs in batch_sizes:
            x = torch.randn(bs, SEQ_LEN, N_CHANNELS, device=device)
            for _ in range(n_warmup):
                _ = model(x)
            if is_cuda:
                torch.cuda.synchronize(device)
            times_ms = []
            for _ in range(n_runs):
                if is_cuda:
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    _ = model(x)
                    end.record()
                    end.synchronize()
                    times_ms.append(float(start.elapsed_time(end)))
                else:
                    t0 = time.perf_counter()
                    _ = model(x)
                    times_ms.append((time.perf_counter() - t0) * 1e3)
            arr = np.asarray(times_ms, dtype=np.float64)
            rows.append(
                dict(
                    device_type=device.type,
                    device_name=(torch.cuda.get_device_name(device) if is_cuda else platform.processor() or "cpu"),
                    batch_size=int(bs),
                    n_runs=int(n_runs),
                    ms_per_batch_median=float(np.median(arr)),
                    ms_per_batch_mean=float(arr.mean()),
                    ms_per_batch_std=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                    ms_per_sample_median=float(np.median(arr) / bs),
                )
            )
    return rows


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def _make_scheduler(optimizer: torch.optim.Optimizer, cfg: TrainConfig):
    warmup = max(0, min(cfg.warmup_epochs, cfg.epochs - 1))

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return float(epoch + 1) / float(max(warmup, 1))
        progress = (epoch - warmup) / float(max(1, cfg.epochs - warmup))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=factor)


def _upsert_csv(path: Path, rows: list[dict[str, Any]], key_cols: Sequence[str]) -> None:
    """Append rows to a CSV, replacing any existing rows with the same keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_csv(path)
        if all(c in old.columns for c in key_cols) and all(c in new.columns for c in key_cols):
            old_keys = set(map(tuple, old[list(key_cols)].astype(str).to_numpy()))
            new_keys = set(map(tuple, new[list(key_cols)].astype(str).to_numpy()))
            old = old[~old[list(key_cols)].astype(str).apply(tuple, axis=1).isin(new_keys)]
            new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def make_run_id(cfg: TrainConfig) -> str:
    return f"{cfg.model_name}_aug-{cfg.aug_preset}_seed{cfg.seed}"


def run_training(
    cfg: TrainConfig,
    results_dir: str | Path = "results",
    splits: dict[str, np.ndarray] | None = None,
    run_id: str | None = None,
    condition_specs: Sequence[dict[str, Any]] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train one model, evaluate on clean and corrupted test sets, save artifacts.

    Returns a summary dict.  Artifacts written per run:
        <results_dir>/runs/<run_id>/history.csv
        <results_dir>/runs/<run_id>/model.pt
        <results_dir>/runs/<run_id>/meta.json
        <results_dir>/runs/<run_id>/preds.npz
        <results_dir>/runs/<run_id>/latency.csv
    and aggregate files:
        <results_dir>/runs.csv, metrics_long.csv, latency_long.csv
    """
    results_dir = Path(results_dir)
    run_id = run_id or make_run_id(cfg)
    run_dir = results_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(cfg.device)
    set_seed(cfg.seed)
    splits = load_splits() if splits is None else splits
    X_tr_all, y_tr_all = splits["X_train"], splits["y_train"].astype(np.int64)
    X_val, y_val = splits["X_val"], splits["y_val"].astype(np.int64)
    X_te, y_te = splits["X_test"], splits["y_test"].astype(np.int64)
    if cfg.max_train_samples is not None and cfg.max_train_samples < len(X_tr_all):
        # Smoke/debug only: stratified-ish prefix.  Never used for reported runs.
        X_tr_all, y_tr_all = X_tr_all[: cfg.max_train_samples], y_tr_all[: cfg.max_train_samples]

    # Model and optimizer.
    model = build_model(cfg.model_name, cfg.model_kwargs).to(device)
    n_params = count_parameters(model)
    aug_cfg = augmentation_config_for(cfg.aug_preset)  # None for "none"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _make_scheduler(optimizer, cfg)

    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)
    rng = np.random.default_rng(cfg.seed)
    n_train = len(X_tr_all)
    steps_per_epoch = math.ceil(n_train / cfg.batch_size)

    best = {"val_macro_f1": -1.0, "val_loss": float("inf"), "epoch": -1, "state": None}
    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()
    epochs_ran = 0
    stale = 0

    for epoch in range(1, cfg.epochs + 1):
        epochs_ran = epoch
        model.train()
        perm = rng.permutation(n_train)
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        t_epoch = time.perf_counter()
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            xb = X_tr_all[idx]
            if aug_cfg is not None:
                xb = augment_batch(xb, rng, aug_cfg)
            xb_t = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
            yb_t = torch.from_numpy(y_tr_all[idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb_t)
            loss = F.cross_entropy(logits, yb_t, label_smoothing=cfg.label_smoothing)
            loss.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(idx)
            tr_correct += int((logits.argmax(-1) == yb_t).sum().item())
            tr_total += len(idx)
        scheduler.step()
        train_loss = tr_loss_sum / max(tr_total, 1)
        train_acc = tr_correct / max(tr_total, 1)
        epoch_time = time.perf_counter() - t_epoch

        # Validation (clean, untouched test never seen here).
        val_res = evaluate_model(model, X_val, y_val, batch_size=cfg.eval_batch_size, device=device)
        val_loss = val_res["nll"]
        val_f1 = val_res["macro_f1"]
        val_acc = val_res["accuracy"]
        row = dict(
            run_id=run_id,
            model=cfg.model_name,
            augment=cfg.aug_preset,
            seed=int(cfg.seed),
            epoch=epoch,
            lr=float(optimizer.param_groups[0]["lr"]),
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            val_macro_f1=val_f1,
            epoch_time_sec=epoch_time,
        )
        history.append(row)
        if verbose:
            print(
                f"[{run_id}] epoch {epoch:03d} | train loss {train_loss:.4f} acc {train_acc:.4f} "
                f"| val loss {val_loss:.4f} acc {val_acc:.4f} f1 {val_f1:.4f} | {epoch_time:.1f}s",
                flush=True,
            )

        improved = (val_f1 > best["val_macro_f1"] + 1e-9) or (
            abs(val_f1 - best["val_macro_f1"]) <= 1e-9 and val_loss < best["val_loss"] - 1e-9
        )
        if improved:
            best.update(
                val_macro_f1=float(val_f1),
                val_acc=float(val_acc),
                val_loss=float(val_loss),
                epoch=epoch,
                state=copy.deepcopy(model.state_dict()),
            )
            stale = 0
        else:
            stale += 1
            if stale >= cfg.patience:
                if verbose:
                    print(f"[{run_id}] early stopping at epoch {epoch} (best epoch {best['epoch']})", flush=True)
                break

    train_time = time.perf_counter() - t_start
    if best["state"] is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best["state"])
    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dir / "history.csv", index=False)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": cfg.to_dict(),
            "model_name": cfg.model_name,
            "best_epoch": int(best["epoch"]),
            "run_id": run_id,
        },
        run_dir / "model.pt",
    )

    summary: dict[str, Any] = dict(
        run_id=run_id,
        model=cfg.model_name,
        augment=cfg.aug_preset,
        seed=int(cfg.seed),
        params=int(n_params),
        best_epoch=int(best["epoch"]),
        epochs_ran=int(epochs_ran),
        best_val_acc=float(best["val_acc"]),
        best_val_macro_f1=float(best["val_macro_f1"]),
        best_val_loss=float(best["val_loss"]),
        train_time_sec=float(train_time),
        device=str(device),
        device_name=(torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "cpu"),
        torch_version=torch.__version__,
        python_version=platform.python_version(),
    )

    latency_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    if cfg.evaluate_test:
        specs = list(corruption_conditions() if condition_specs is None else condition_specs)
        preds_all, y_true_ref = [], None
        for spec in specs:
            x_c = apply_condition(X_te, spec)
            res = evaluate_model(model, x_c, y_te, batch_size=cfg.eval_batch_size, device=device)
            if y_true_ref is None:
                y_true_ref = y_te.copy()
            preds_all.append(res["preds"].astype(np.uint8))
            meta = {k: v for k, v in spec.items() if k not in ("params", "seed")}
            meta["params_json"] = json.dumps(spec["params"], sort_keys=True)
            meta.update(
                run_id=run_id,
                model=cfg.model_name,
                augment=cfg.aug_preset,
                seed=int(cfg.seed),
                params=int(n_params),
                accuracy=res["accuracy"],
                macro_f1=res["macro_f1"],
                weighted_f1=res["weighted_f1"],
                nll=res["nll"],
            )
            for k in ("precision_", "recall_", "f1_", "support_"):
                for name in ACTIVITY_NAMES:
                    meta[f"{k}{name}"] = res[f"{k}{name}"]
            pred_rows.append(meta)
            if verbose and spec["family"] != "clean":
                print(
                    f"[{run_id}] test {spec['id']:<24} acc {res['accuracy']:.4f} f1 {res['macro_f1']:.4f}",
                    flush=True,
                )

        np.savez_compressed(
            run_dir / "preds.npz",
            condition_ids=np.asarray([s["id"] for s in specs]),
            y_true=y_true_ref.astype(np.uint8),
            preds=np.stack(preds_all, axis=0).astype(np.uint8),
        )
        metrics_df = pd.DataFrame(pred_rows)
        metrics_df.to_csv(run_dir / "metrics.csv", index=False)
        _upsert_csv(results_dir / "metrics_long.csv", pred_rows, ["run_id", "id"])

        primary = metrics_df[metrics_df["primary"].astype(bool) & (metrics_df["family"] != "clean")]
        clean_row = metrics_df[metrics_df["family"] == "clean"].iloc[0]
        summary.update(
            test_clean_acc=float(clean_row["accuracy"]),
            test_clean_macro_f1=float(clean_row["macro_f1"]),
            test_primary_corr_acc_mean=float(primary["accuracy"].mean()),
            test_primary_corr_macro_f1_mean=float(primary["macro_f1"].mean()),
            test_primary_corr_acc_worst=float(primary["accuracy"].min()),
            test_primary_corr_f1_worst=float(primary["macro_f1"].min()),
            test_primary_corr_rel_retention=float(primary["accuracy"].mean() / clean_row["accuracy"])
            if clean_row["accuracy"] > 0
            else float("nan"),
            test_all_corr_acc_mean=float(metrics_df[metrics_df["family"] != "clean"]["accuracy"].mean()),
        )

    if cfg.compute_latency:
        latency_rows = measure_latency(model, device)
        for r in latency_rows:
            r.update(run_id=run_id, model=cfg.model_name, augment=cfg.aug_preset, seed=int(cfg.seed), params=int(n_params))
        pd.DataFrame(latency_rows).to_csv(run_dir / "latency.csv", index=False)
        _upsert_csv(results_dir / "latency_long.csv", latency_rows, ["run_id", "batch_size"])

    meta = summary | dict(
        config=cfg.to_dict(),
        augment_config=(aug_cfg.to_dict() if aug_cfg is not None else None),
        n_train=int(len(X_tr_all)),
        n_val=int(len(X_val)),
        n_test=int(len(X_te)),
        n_params=int(n_params),
        val_subjects=list(np.unique(splits["subject_val"]).tolist()),
        train_subjects=list(np.unique(splits["subject_train"]).tolist()),
        test_subjects=list(np.unique(splits["subject_test"]).tolist()),
    )
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    _upsert_csv(results_dir / "runs.csv", [summary], ["run_id"])
    if verbose:
        print(f"[{run_id}] DONE: {json.dumps(summary, default=str)}", flush=True)
    return meta
