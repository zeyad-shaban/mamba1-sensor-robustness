"""Aggregation, uncertainty quantification, and paired comparisons of results."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def load_results(results_dir: str | Path = "results", include_exploratory: bool = False):
    """Load aggregate result tables.

    By default the exploratory learning-rate runs (``run_id`` containing
    ``_lr``) are excluded, so main analyses always see exactly 24 runs
    (4 architectures x 2 regimes x 3 seeds).  Pass
    ``include_exploratory=True`` when analysing the LR sensitivity runs.
    """
    results_dir = Path(results_dir)
    metrics = pd.read_csv(results_dir / "metrics_long.csv")
    runs = pd.read_csv(results_dir / "runs.csv")
    latency_path = results_dir / "latency_long.csv"
    latency = pd.read_csv(latency_path) if latency_path.is_file() else pd.DataFrame()
    if not include_exploratory:
        runs = runs[~runs["run_id"].astype(str).str.contains("_lr", na=False)].reset_index(drop=True)
        metrics = metrics[~metrics["run_id"].astype(str).str.contains("_lr", na=False)].reset_index(drop=True)
    return runs, metrics, latency


def load_predictions(results_dir: str | Path, run_id: str):
    with np.load(Path(results_dir) / "runs" / run_id / "preds.npz", allow_pickle=False) as f:
        return f["condition_ids"].astype(str), f["y_true"].astype(int), f["preds"].astype(int)


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean/std across seeds for each (model, augment, condition)."""
    keys = ["model", "augment", "id", "family", "label", "severity", "primary"]
    agg = {
        "accuracy": ["mean", "std"],
        "macro_f1": ["mean", "std"],
        "nll": ["mean", "std"],
    }
    for fam in ("WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"):
        agg[f"recall_{fam}"] = ["mean", "std"]
    out = metrics.groupby(keys, dropna=False).agg(agg)
    out.columns = ["_".join([c for c in col if c]) for col in out.columns.to_flat_index()]
    return out.reset_index()


def robustness_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Per (model, augment) robustness summary, averaged over seeds.

    ``corr_acc_mean`` is the unweighted mean across the 17 primary corrupted
    conditions (Gaussian, timestamp dropout, burst dropout, random channel
    dropout, all severities).  ``corr_acc_worst`` is the minimum across those
    conditions.  ``rel_retention`` = corr_acc_mean / clean_acc.
    """
    rows = []
    for (model, augment), df in metrics.groupby(["model", "augment"]):
        clean = df[df["family"] == "clean"]
        corr = df[(df["family"] != "clean") & (df["primary"].astype(bool))]
        structured = df[df["family"] == "channel_group_dropout"]
        fam = corr.groupby("family")["accuracy"].mean()
        rows.append(
            dict(
                model=model,
                augment=augment,
                clean_acc_mean=clean["accuracy"].mean(),
                clean_acc_std=clean["accuracy"].std(ddof=1),
                clean_f1_mean=clean["macro_f1"].mean(),
                clean_f1_std=clean["macro_f1"].std(ddof=1),
                corr_acc_mean=corr["accuracy"].mean(),
                corr_f1_mean=corr["macro_f1"].mean(),
                corr_acc_worst=corr.groupby("id")["accuracy"].mean().min(),
                corr_f1_worst=corr.groupby("id")["macro_f1"].mean().min(),
                rel_retention=corr["accuracy"].mean() / clean["accuracy"].mean(),
                structured_acc_mean=structured["accuracy"].mean(),
                gaussian_acc=fam.get("gaussian_noise", np.nan),
                timestamp_acc=fam.get("timestamp_dropout", np.nan),
                burst_acc=fam.get("burst_dropout", np.nan),
                channel_acc=fam.get("channel_dropout", np.nan),
                params=int(df["params"].iloc[0]),
            )
        )
    return pd.DataFrame(rows).sort_values(["augment", "corr_acc_mean"], ascending=[True, False])


def family_curves(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean/std accuracy across seeds for each corruption family and severity."""
    corr = metrics[metrics["family"] != "clean"].copy()
    out = corr.groupby(["model", "augment", "family", "severity"]).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        f1_mean=("macro_f1", "mean"),
        f1_std=("macro_f1", "std"),
    )
    return out.reset_index()


def bootstrap_accuracy_ci(
    preds_per_seed: Sequence[np.ndarray],
    y_true: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for accuracy, averaging over seeds per resample.

    ``preds_per_seed`` is a list (one entry per training seed) of predicted
    label vectors for the same test samples and corruption condition.  Each
    bootstrap resamples test windows and evaluates all seeds on the resampled
    windows; this respects the paired structure (same test windows, corruptions
    and seeds averaged) better than independent binomial intervals.
    """
    y_true = np.asarray(y_true)
    n = len(y_true)
    correct = np.stack([(np.asarray(p) == y_true).astype(np.float64) for p in preds_per_seed], axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_scores = correct[:, idx].mean(axis=2).mean(axis=0)
    point = correct.mean(axis=1).mean()
    return dict(
        mean=float(point),
        ci_low=float(np.quantile(boot_scores, alpha / 2)),
        ci_high=float(np.quantile(boot_scores, 1 - alpha / 2)),
        n=n,
        n_boot=n_boot,
    )


def bootstrap_difference_ci(
    preds_a: Sequence[np.ndarray],
    preds_b: Sequence[np.ndarray],
    y_true: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for accuracy(A) - accuracy(B), averaged over seeds."""
    y_true = np.asarray(y_true)
    n = len(y_true)
    ca = np.stack([(np.asarray(p) == y_true).astype(np.float64) for p in preds_a], axis=0)
    cb = np.stack([(np.asarray(p) == y_true).astype(np.float64) for p in preds_b], axis=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diff_boot = ca[:, idx].mean(axis=2).mean(axis=0) - cb[:, idx].mean(axis=2).mean(axis=0)
    point = ca.mean(axis=1).mean() - cb.mean(axis=1).mean()
    return dict(
        diff=float(point),
        ci_low=float(np.quantile(diff_boot, alpha / 2)),
        ci_high=float(np.quantile(diff_boot, 1 - alpha / 2)),
        p_two_sided_bootstrap=float(2 * min((diff_boot <= 0).mean(), (diff_boot >= 0).mean())),
    )


def predictions_for_condition(
    results_dir: str | Path, run_ids: Iterable[str], condition_id: str
) -> tuple[list[np.ndarray], np.ndarray]:
    """Collect predicted labels for one condition across runs (seeds)."""
    preds, y_true = [], None
    for rid in run_ids:
        conds, yt, pr = load_predictions(results_dir, rid)
        j = int(np.flatnonzero(conds == condition_id)[0])
        preds.append(pr[j])
        y_true = yt
    return preds, y_true


def _condition_correctness(
    results_dir: str | Path, run_ids: Sequence[str], condition_ids: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (C, S, N) correctness booleans and y_true for conditions/run seeds."""
    conds0, y_true, pr0 = load_predictions(results_dir, run_ids[0])
    idx_by_cond = {cid: int(np.flatnonzero(conds0 == cid)[0]) for cid in condition_ids}
    per_seed = []
    for rid in run_ids:
        conds, yt, pr = load_predictions(results_dir, rid)
        assert np.array_equal(yt, y_true), "test label order differs between runs"
        idx = {cid: int(np.flatnonzero(conds == cid)[0]) for cid in condition_ids}
        per_seed.append(np.stack([pr[idx[cid]] == y_true for cid in condition_ids], axis=0))
    # (C, S, N)
    return np.stack(per_seed, axis=1), y_true


def bootstrap_primary_mean_ci(
    results_dir: str | Path,
    run_ids: Sequence[str],
    condition_ids: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for mean accuracy over a set of corruption conditions.

    Resamples test windows (shared across conditions and seeds), computes mean
    accuracy over conditions for each seed, then averages the seeds within each
    resample.  This treats test windows as the sampling unit and conditions as
    repeated measurements on the same windows.
    """
    correct, y_true = _condition_correctness(results_dir, run_ids, condition_ids)
    C, S, N = correct.shape
    flat = correct.reshape(C * S, N).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    # (C*S, n_boot)
    boot = flat[:, idx].mean(axis=2).reshape(C, S, n_boot).mean(axis=0)  # average conditions, seeds
    per_seed = correct.mean(axis=(0, 2))
    return dict(
        mean=float(per_seed.mean()),
        seed_std=float(np.std(per_seed, ddof=1)),
        ci_low=float(np.quantile(boot, alpha / 2)),
        ci_high=float(np.quantile(boot, 1 - alpha / 2)),
        n_conditions=int(C),
        n_test=int(N),
    )


def bootstrap_primary_difference_ci(
    results_dir: str | Path,
    run_ids_a: Sequence[str],
    run_ids_b: Sequence[str],
    condition_ids: Sequence[str],
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired bootstrap CI for mean-over-conditions accuracy(A) - accuracy(B)."""
    ca, y_true = _condition_correctness(results_dir, run_ids_a, condition_ids)
    cb, _ = _condition_correctness(results_dir, run_ids_b, condition_ids)
    C, S, N = ca.shape
    fa = ca.reshape(C * S, N).astype(np.float64)
    fb = cb.reshape(C * S, N).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    da = fa[:, idx].mean(axis=2).reshape(C, S, n_boot).mean(axis=0)
    db = fb[:, idx].mean(axis=2).reshape(C, S, n_boot).mean(axis=0)
    diff = da - db
    point = ca.mean(axis=(0, 2)).mean() - cb.mean(axis=(0, 2)).mean()
    return dict(
        diff=float(point),
        ci_low=float(np.quantile(diff, alpha / 2)),
        ci_high=float(np.quantile(diff, 1 - alpha / 2)),
        p_two_sided_bootstrap=float(2 * min((diff <= 0).mean(), (diff >= 0).mean())),
    )


def mcnemar_counts(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, int]:
    """2x2 discordance counts between two paired correctness vectors."""
    a, b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    return dict(
        both_correct=int((a & b).sum()),
        a_only=int((a & ~b).sum()),
        b_only=int((~a & b).sum()),
        both_wrong=int((~a & ~b).sum()),
    )
