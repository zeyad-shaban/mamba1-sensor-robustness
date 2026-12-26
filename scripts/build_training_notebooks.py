"""Build notebooks 03-07 (analysis of results)."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"


def new_nb(title: str):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


SETUP = r"""
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "mamba_har").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from mamba_har.data import ACTIVITY_NAMES, CHANNEL_NAMES, CHANNEL_PRETTY
from mamba_har.corruptions import corruption_conditions, make_condition_tests, augment_batch, AUGMENT_PRESETS
from mamba_har.analysis import (
    load_results, predictions_for_condition, bootstrap_accuracy_ci,
    bootstrap_difference_ci, robustness_table, family_curves, summarize_metrics,
)
from mamba_har.models import build_model, count_parameters, MODEL_NAMES
from mamba_har.training import TrainConfig

RESULTS = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
MODELS = ["mamba1", "gru", "tcn", "transformer"]
PRETTY = {"mamba1": "Mamba-1", "gru": "GRU", "tcn": "TCN", "transformer": "Transformer"}
COLORS = {"mamba1": "#6a3d9a", "gru": "#1f78b4", "tcn": "#33a02c", "transformer": "#e31a1c"}
""".strip()


# ---------------------------------------------------------------------------
# 03 — clean baselines
# ---------------------------------------------------------------------------
nb = new_nb("clean")
C = []
C.append(md(r"""
# 03 — Clean Baselines: Subject-Independent Training

**Question.** With an identical training recipe, how well do vanilla Mamba-1,
GRU, TCN and Transformer classify **clean** raw UCI HAR windows when split by
subject?

**Protocol (fixed before confirmatory runs).**
- Train: 18 subjects / 6,334 windows. Validation: 3 subjects / 1,018 windows
  (subjects 7, 15, 28). Test: 9 official test subjects / 2,947 windows.
- Standardization statistics come from training windows only.
- No test data is touched during training, early stopping, or checkpoint
  selection. The best validation-macro-F1 checkpoint is evaluated once.
- Same optimizer, schedule, epoch budget and classifier head for every model:
  AdamW (`lr=1e-3`, `weight_decay=1e-2`), cosine schedule after 3 warmup epochs,
  batch 64, max 80 epochs, patience 15 on validation macro-F1, gradient clip 1.0.
- Seeds 0, 1, 2.

Mamba-1 training uses `torch.compile` only to speed up the reference scan; all
latency measurements reported later use eager models. Actual GPU runs were
performed in an interactive Kaggle T4 x2 notebook; this notebook analyzes the
downloaded result artifacts in `results/`.
"""))
C.append(code(SETUP))
C.append(md("## 1. Models and matched parameter budget"))
C.append(code(r"""
rows = []
for name in MODELS:
    kwargs = {"d_state": 8} if name == "mamba1" else None
    m = build_model(name, kwargs)
    rows.append(dict(model=PRETTY[name], params=count_parameters(m), trainable=count_parameters(m, trainable_only=True)))
param_table = pd.DataFrame(rows).set_index("model")
display(param_table)
print("Mamba-1 configuration:", build_model("mamba1", {"d_state": 8}).config)
"""))
C.append(md(r"""
## 2. Training invocation

The exact configuration is serialized in each run's `meta.json`. On Kaggle the
cells below were executed sequentially in an interactive notebook with a
T4 x2 GPU; locally the same calls are available behind the `RUN_TRAINING` flag
so the notebook is reproducible without silently starting a long CPU job.
"""))
C.append(code(r"""
RUN_TRAINING = False  # set True only in a GPU environment to retrain from scratch
SEEDS = [0, 1, 2]

def train_clean(model_name: str, seed: int):
    from mamba_har.training import run_training
    cfg = TrainConfig(
        model_name=model_name,
        model_kwargs=({"d_state": 8} if model_name == "mamba1" else {}),
        aug_preset="none", seed=seed, epochs=80, patience=15,
        batch_size=64, eval_batch_size=256, lr=1e-3, weight_decay=1e-2,
        warmup_epochs=3, device="cuda", evaluate_test=True, compute_latency=False,
    )
    return run_training(cfg, results_dir=RESULTS, condition_specs=corruption_conditions())

if RUN_TRAINING:
    for name in MODELS:
        for seed in SEEDS:
            train_clean(name, seed)
else:
    print("RUN_TRAINING=False: loading the 12 clean runs already saved in results/")
"""))
C.append(md("## 3. Clean test performance across seeds"))
C.append(code(r"""
runs, metrics, latency = load_results(RESULTS)
clean_runs = runs[runs["augment"] == "none"].copy()
assert len(clean_runs) == 12, f"expected 12 clean runs, found {len(clean_runs)}"
clean_runs["model"] = pd.Categorical(clean_runs["model"], categories=MODELS, ordered=True)
clean_runs = clean_runs.sort_values(["model", "seed"])

piv = clean_runs.pivot(index="model", columns="seed", values="test_clean_acc")
piv.columns = [f"seed {c}" for c in piv.columns]
piv["mean"] = piv.mean(axis=1)
piv["std"] = piv.iloc[:, :3].std(axis=1, ddof=1)
print("Clean test accuracy per seed")
display(piv.round(4))

summary = clean_runs.groupby("model", observed=True).agg(
    clean_acc_mean=("test_clean_acc", "mean"), clean_acc_std=("test_clean_acc", "std"),
    clean_f1_mean=("test_clean_macro_f1", "mean"), clean_f1_std=("test_clean_macro_f1", "std"),
    val_f1_mean=("best_val_macro_f1", "mean"), best_epoch_mean=("best_epoch", "mean"),
    best_epoch_min=("best_epoch", "min"), best_epoch_max=("best_epoch", "max"),
    params=("params", "first"),
).round(4)
display(summary)
"""))
C.append(md("## 4. Validation curves and early overfitting"))
C.append(code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for name in MODELS:
    h = pd.read_csv(RESULTS / "runs" / f"{name}_aug-none_seed0" / "history.csv")
    axes[0].plot(h["epoch"], h["val_macro_f1"], marker="o", ms=3, label=PRETTY[name], color=COLORS[name])
    axes[1].plot(h["epoch"], h["train_loss"], label=PRETTY[name], color=COLORS[name])
    best_ep = int(h.loc[h["val_macro_f1"].idxmax(), "epoch"])
    axes[0].scatter([best_ep], [h["val_macro_f1"].max()], color=COLORS[name], s=45, zorder=5, edgecolor="k")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Validation macro-F1"); axes[0].set_title("Validation macro-F1 (seed 0); dot = selected checkpoint")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Training cross-entropy"); axes[1].set_title("Training loss (seed 0)")
axes[0].set_xlim(1, 35); axes[1].set_xlim(1, 35)
axes[0].legend(frameon=True)
fig.suptitle("Clean training converges within a few epochs; validation performance then overfits", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "training_curves.png")
plt.show()
"""))
C.append(md("## 5. Clean per-class F1"))
C.append(code(r"""
key = ["run_id", "model"]
sel = metrics[(metrics["augment"] == "none") & (metrics["family"] == "clean")].copy()
f1cols = [f"f1_{a}" for a in ACTIVITY_NAMES]
sel["model"] = pd.Categorical(sel["model"], categories=MODELS, ordered=True)
class_f1 = sel.groupby("model", observed=True)[f1cols].mean()
class_f1.columns = ACTIVITY_NAMES
class_f1.index = [PRETTY[m] for m in class_f1.index]
display(class_f1.round(3))

fig, ax = plt.subplots(figsize=(8.2, 2.6))
sns.heatmap(class_f1, annot=True, fmt=".3f", cmap="Blues", vmin=0.6, vmax=1.0, cbar_kws={"label": "F1 (mean over 3 seeds)"}, ax=ax)
ax.set_title("Clean per-class F1 (test set, mean over 3 seeds)")
ax.set_xlabel("")
fig.savefig(FIG / "clean_per_class_f1.png")
plt.show()
"""))
C.append(md(r"""
## 6. Findings

- **TCN has the best clean accuracy**: 92.1 ± 1.3%, followed by vanilla
  Mamba-1 (90.7 ± 0.5%), GRU (90.1 ± 0.8%) and Transformer (89.4 ± 2.1%).
  Parameter counts are in a comparable range: Transformer 63.9K, Mamba-1
  70.5K, TCN 71.3K, GRU 87.3K.
- **Clean accuracy is not the whole story.** Later notebooks show that the
  clean-trained Mamba-1 is markedly more fragile under missing timesteps than
  its clean ranking would suggest.
- **Early overfitting is universal.** Selected checkpoints occur at epochs
  2–10 for Mamba-1, GRU, TCN and seed-0 Transformer; training loss quickly
  approaches zero while validation F1 peaks and then degrades. This reflects
  the small number of independent subjects (18 training subjects) and justifies
  both early stopping and the subject-independent evaluation protocol.
- **Seed variability is modest but non-negligible**, especially for Transformer
  (std ≈ 2.1 points). All subsequent comparisons use all three seeds and report
  mean ± std plus paired bootstrap intervals on the test windows.
"""))
nb.cells = C
nbf.write(nb, NB_DIR / "03_clean_baseline_training.ipynb")
print("wrote 03_clean_baseline_training.ipynb")
