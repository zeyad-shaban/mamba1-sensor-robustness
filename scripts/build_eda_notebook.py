"""Build notebooks/01_eda.ipynb."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python"}

C = []
C.append(nbf.v4.new_markdown_cell(r"""# 01 — Exploratory Data Analysis: Raw UCI HAR Sensor Windows

**Research project:** *Mamba-1 Robustness Against Sensor Corruption*.

This notebook inspects the **raw inertial signals** of the UCI Human Activity
Recognition dataset (9 channels × 128 timesteps), not the 561-dimensional
engineered features. It documents the subject-independent split, signal
characteristics, class/subject distributions, and data-quality checks that
motivate the corruption design.

**Provenance.** The raw data in `data/raw/kaggle_singhakash/` were downloaded
from Kaggle (`singhakash/human-activity-recognition-using-smart-phone`) and
verified byte-for-byte against the official UCI archive (see
`data/raw/DATA_PROVENANCE.md`).
"""))

C.append(nbf.v4.new_code_cell(r"""import sys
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

from mamba_har.data import (
    ACTIVITY_NAMES, CHANNEL_NAMES, CHANNEL_PRETTY, CHANNEL_GROUPS,
    OFFICIAL_TEST_SUBJECTS, VAL_SUBJECTS, class_distribution,
    load_raw_dataset, load_splits,
)

FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
print("Project root:", ROOT)
"""))

C.append(nbf.v4.new_markdown_cell("## 1. Integrity checks and subject-independent split"))

C.append(nbf.v4.new_code_cell(r"""raw = load_raw_dataset(ROOT / "data/raw/kaggle_singhakash/UCI HAR Dataset")
splits = load_splits(ROOT / "data/processed/har_splits.npz")

rows = []
for name, X, y, subj in [
    ("Official train (21 subj.)", raw["train"]["X"], raw["train"]["y"], raw["train"]["subject"]),
    ("  -> Train split (18 subj.)", splits["X_train"], splits["y_train"], splits["subject_train"]),
    ("  -> Validation split (3 subj.)", splits["X_val"], splits["y_val"], splits["subject_val"]),
    ("Official test (9 subj.)", splits["X_test"], splits["y_test"], splits["subject_test"]),
]:
    rows.append(dict(
        split=name, windows=len(X), subjects=len(np.unique(subj)),
        finite=bool(np.isfinite(X).all()), missing=int(np.isnan(X).sum()),
        min=float(X.min()), max=float(X.max()),
        duplicate_windows=int(len(X) - len(np.unique(np.round(X, 6).reshape(len(X), -1), axis=0))),
    ))
pd.DataFrame(rows)

assert np.isfinite(splits["X_train"]).all() and np.isfinite(splits["X_val"]).all() and np.isfinite(splits["X_test"]).all()
train_subj = set(np.unique(splits["subject_train"]).tolist())
val_subj = set(np.unique(splits["subject_val"]).tolist())
test_subj = set(np.unique(splits["subject_test"]).tolist())
assert train_subj.isdisjoint(val_subj) and train_subj.isdisjoint(test_subj) and val_subj.isdisjoint(test_subj)
print("Train subjects:", sorted(train_subj))
print("Validation subjects:", sorted(val_subj))
print("Test subjects:", sorted(test_subj))
print("Disjoint subject sets:", train_subj.isdisjoint(val_subj) and train_subj.isdisjoint(test_subj) and val_subj.isdisjoint(test_subj))
print("Standardization check -> train mean (max |.|):", float(np.abs(splits["X_train"].mean(axis=(0, 1))).max().round(6)),
      "| train std range:", splits["X_train"].std(axis=(0, 1)).min().round(5), splits["X_train"].std(axis=(0, 1)).max().round(5))
"""))

C.append(nbf.v4.new_markdown_cell("""**Split design.** The official UCI test subjects are kept untouched for final
evaluation. Three subjects from the official training pool (`{7, 15, 28}`) form
a subject-independent validation set used for early stopping; the other 18
subjects are used for training. Standardization statistics are estimated on
the 18 training subjects only and then applied unchanged to validation and
test. No window from the same subject appears in two splits."""))

C.append(nbf.v4.new_markdown_cell("## 2. Class and subject distributions"))

C.append(nbf.v4.new_code_cell(r"""dist = pd.DataFrame({
    "Train (6334)": [class_distribution(splits["y_train"])[a] for a in ACTIVITY_NAMES],
    "Validation (1018)": [class_distribution(splits["y_val"])[a] for a in ACTIVITY_NAMES],
    "Test (2947)": [class_distribution(splits["y_test"])[a] for a in ACTIVITY_NAMES],
}, index=ACTIVITY_NAMES)
dist["Official train total"] = dist["Train (6334)"] + dist["Validation (1018)"]
dist["Train share"] = dist["Train (6334)"] / dist["Train (6334)"].sum()
dist.round(3)
"""))

C.append(nbf.v4.new_code_cell(r"""plot_df = dist[["Train (6334)", "Validation (1018)", "Test (2947)"]].div(
    dist[["Train (6334)", "Validation (1018)", "Test (2947)"]].sum(axis=0), axis=1
).reset_index().rename(columns={"index": "activity"}).melt(id_vars="activity", var_name="split", value_name="share")

fig, ax = plt.subplots(figsize=(9, 3.8))
sns.barplot(data=plot_df, x="activity", y="share", hue="split", ax=ax)
ax.set_ylabel("Share of split")
ax.set_xlabel("")
ax.set_title("Class distribution is mildly imbalanced and similar across splits")
ax.tick_params(axis="x", rotation=18)
ax.legend(title="")
fig.savefig(FIG / "eda_class_distribution.png")
plt.show()
"""))

C.append(nbf.v4.new_code_cell(r"""subj_counts = pd.DataFrame({
    "Official train": pd.Series(raw["train"]["subject"]).value_counts().sort_index(),
    "Official test": pd.Series(raw["test"]["subject"]).value_counts().sort_index(),
})
subj_counts = subj_counts.fillna(0).astype(int)
split_of = {}
for s in train_subj: split_of[s] = "Train"
for s in val_subj: split_of[s] = "Validation"
for s in test_subj: split_of[s] = "Test"
subj_counts["Split"] = [split_of.get(int(s), "?") for s in subj_counts.index]

fig, ax = plt.subplots(figsize=(11, 3.5))
sns.barplot(x=subj_counts.index.astype(str), y=subj_counts["Official train"].fillna(0) + subj_counts["Official test"].fillna(0),
            hue=subj_counts["Split"], dodge=False, ax=ax)
ax.set_xlabel("Subject ID (official UCI numbering)")
ax.set_ylabel("Windows")
ax.set_title("Windows per subject; split is strictly by subject")
ax.legend(title="")
fig.savefig(FIG / "eda_subject_distribution.png")
plt.show()
train_subj_counts = pd.Series(raw["train"]["subject"]).value_counts()
test_subj_counts = pd.Series(raw["test"]["subject"]).value_counts()
print("Windows per subject, official train: min", int(train_subj_counts.min()), "max", int(train_subj_counts.max()))
print("Windows per subject, official test: min", int(test_subj_counts.min()), "max", int(test_subj_counts.max()))
"""))

C.append(nbf.v4.new_markdown_cell("""**Observation.** All six classes are represented in every split, with a
maximum class imbalance ratio of 1.43x in the official training pool. Subject
counts vary by 281–409 windows per person, so subject-level heterogeneity is
real; this is exactly why we split by subject rather than by window."""))

C.append(nbf.v4.new_markdown_cell("## 3. Raw channel scales and standardized distribution"))

C.append(nbf.v4.new_code_cell(r"""raw_train = raw["train"]["X"]
chan_stats = pd.DataFrame({
    "mean": raw_train.mean(axis=(0, 1)),
    "std": raw_train.std(axis=(0, 1)),
    "min": raw_train.min(axis=(0, 1)),
    "max": raw_train.max(axis=(0, 1)),
    "train_z_mean": splits["X_train"].mean(axis=(0, 1)),
    "train_z_std": splits["X_train"].std(axis=(0, 1)),
    "val_z_std": splits["X_val"].std(axis=(0, 1)),
    "test_z_std": splits["X_test"].std(axis=(0, 1)),
}, index=CHANNEL_NAMES)
print("Raw sensor units are different across channels; total_acc has a nonzero gravity component.")
display(chan_stats.round(4))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
axes[0].barh(CHANNEL_NAMES[::-1], chan_stats["std"].values[::-1], color=sns.color_palette("muted")[:3] * 3)
axes[0].set_title("Raw per-channel std (different scales)")
axes[1].barh(CHANNEL_NAMES[::-1], chan_stats["train_z_std"].values[::-1], color="tab:blue")
axes[1].set_title("Train split std after z-scoring")
axes[2].barh(CHANNEL_NAMES[::-1], chan_stats["test_z_std"].values[::-1], color="tab:orange")
axes[2].set_title("Test split std under train statistics")
axes[2].axvline(1.0, color="k", ls="--", lw=1)
for ax in axes:
    ax.set_xlabel("std")
fig.tight_layout()
fig.savefig(FIG / "eda_channel_scales.png")
plt.show()
"""))

C.append(nbf.v4.new_markdown_cell("""**Observation.** Gyroscope channels have the largest raw standard deviations
(0.26–0.41), while body-acceleration channels are an order of magnitude
smaller (0.11–0.19 in raw units); total acceleration has nonzero raw means
because gravity is still included. Per-channel standardization is therefore
necessary. After z-scoring, validation/test channel stds stay near 1 but
deviate by up to ~14% (e.g., total-acc z), a sign of subject shift rather than
leakage. A zero on the standardized scale means the *training channel mean*;
corruption operators and missing-value fills operate on this scale."""))

C.append(nbf.v4.new_markdown_cell("## 4. Representative raw signals"))

C.append(nbf.v4.new_code_cell(r"""# One representative window per activity (first training window of each class)
Xtr, ytr = splits["X_train"], splits["y_train"]
sel = [int(np.flatnonzero(ytr == c)[0]) for c in range(6)]
t = np.arange(128) / 50.0

fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
for ax, (ch, title) in zip(axes, [(0, "body_acc_x"), (3, "body_gyro_x"), (6, "total_acc_x")]):
    for c, name in enumerate(ACTIVITY_NAMES):
        ax.plot(t, Xtr[sel[c], :, ch], lw=1.2, label=name, alpha=0.9)
    ax.set_ylabel(title + "\n(standardized)")
    ax.legend(ncol=3, fontsize=7, loc="upper right")
axes[-1].set_xlabel("Time within window (s)")
axes[0].set_title("Example raw 2.56 s windows (one per activity, standardized using training statistics)")
fig.tight_layout()
fig.savefig(FIG / "eda_example_signals.png")
plt.show()

# A single-window 9-channel view for one dynamic and one static activity
fig, axes = plt.subplots(9, 2, figsize=(12, 11), sharex=True)
for col, (act, label) in enumerate([(0, "WALKING"), (5, "LAYING")]):
    idx = int(np.flatnonzero(ytr == act)[0])
    for ch in range(9):
        axes[ch, col].plot(t, Xtr[idx, :, ch], lw=1.0, color="tab:blue" if col == 0 else "tab:green")
        axes[ch, col].set_ylabel(CHANNEL_NAMES[ch], fontsize=7)
        axes[ch, col].tick_params(labelsize=7)
    axes[0, col].set_title(label)
axes[-1, 0].set_xlabel("Time (s)"); axes[-1, 1].set_xlabel("Time (s)")
fig.suptitle("All 9 standardized channels: dynamic vs static activity", y=0.995)
fig.tight_layout()
fig.savefig(FIG / "eda_example_signals_9ch.png")
plt.show()
"""))

C.append(nbf.v4.new_markdown_cell("""**Observation.** Dynamic activities (walking and stairs) show large,
oscillatory body-acceleration and gyroscope signals. Static activities have
near-zero body acceleration/rotation and differ mainly through the orientation
of total acceleration (gravity). This immediately predicts why dropping
`total_acc` hurts static-class discrimination, and why Gaussian noise or
timestamp loss can be more or less damaging depending on which cues remain."""))

C.append(nbf.v4.new_markdown_cell("## 5. Class-conditional signal energy and smoothness"))

C.append(nbf.v4.new_code_cell(r"""group_names = {"body_acc": [0, 1, 2], "body_gyro": [3, 4, 5], "total_acc": [6, 7, 8]}
records = []
for c, name in enumerate(ACTIVITY_NAMES):
    xc = Xtr[ytr == c]
    for gname, idx in group_names.items():
        rms = np.sqrt((xc[:, :, idx] ** 2).mean(axis=(1, 2)))
        records.append(dict(activity=name, group=gname, rms_mean=rms.mean(), rms_std=rms.std()))
energy = pd.DataFrame(records)
energy_pivot = energy.pivot(index="activity", columns="group", values="rms_mean").loc[ACTIVITY_NAMES, ["body_acc", "body_gyro", "total_acc"]]
display(energy_pivot.round(3))

fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(data=energy, x="activity", y="rms_mean", hue="group", ax=ax)
ax.set_ylabel("Window RMS (standardized units)")
ax.set_xlabel("")
ax.set_title("Activity energy separates dynamic and static classes; total_acc separates LAYING")
ax.tick_params(axis="x", rotation=18)
fig.savefig(FIG / "eda_activity_energy.png")
plt.show()

# Lag-1 autocorrelation (smoothness) on body_acc_x
ac = []
for c, name in enumerate(ACTIVITY_NAMES):
    xc = Xtr[ytr == c, :, 0]
    corrs = [np.corrcoef(r[:-1], r[1:])[0, 1] for r in xc]
    ac.append(dict(activity=name, lag1_autocorr=float(np.mean(corrs)), lag1_std=float(np.std(corrs))))
display(pd.DataFrame(ac).round(3))
"""))

C.append(nbf.v4.new_markdown_cell("""**Observation.** Body acceleration and gyroscope RMS is ~10x higher for
walking/stairs than for sitting/standing/laying, while `total_acc` RMS is
highest for LAYING (~1.74), reflecting gravity along the measurement axis.
Lag-1 autocorrelation of `body_acc_x` is high for every activity
(0.75–0.93), confirming that the 50 Hz windows are temporally smooth. Burst
packet loss removes contiguous segments of this smooth trajectory, whereas
i.i.d. timestamp dropout removes isolated samples."""))

C.append(nbf.v4.new_markdown_cell("## 6. Sequence and window characteristics"))

C.append(nbf.v4.new_code_cell(r"""print(f"Window length: 128 samples at 50 Hz = {128/50:.2f} s; adjacent windows overlap by 50% (1.28 s).")
print("Because official splits are subject-disjoint, windows from the same subject never cross train/val/test,")
print("even though adjacent windows within a subject share samples.")
# Estimate how many independently moving subjects contribute to each split
print("Effective independent subjects: train =", len(train_subj), "| validation =", len(val_subj), "| test =", len(test_subj))
# Check whether the validation subjects are representative (per-class counts)
for s in VAL_SUBJECTS:
    yy = splits["y_val"][splits["subject_val"] == s]
    print(f"  validation subject {s}: {len(yy)} windows, class counts {np.bincount(yy, minlength=6).tolist()}")
"""))

C.append(nbf.v4.new_markdown_cell(r"""## 7. Summary of EDA findings

1. **Raw data are complete and verified.** 10,299 raw 9-channel windows; no
   missing/non-finite entries, no exact duplicates. The Kaggle mirror is
   byte-identical to the official UCI archive (except a macOS `.DS_Store`).
2. **Splits are subject-independent.** Train = 18 subjects (6,334 windows),
   validation = 3 subjects (1,018), test = 9 official subjects (2,947).
   No subject overlap; test is never used for scaling, early stopping, or
   hyperparameter decisions.
3. **Heterogeneous channel scales require standardization.** Gyroscope channels
   have the largest raw variance; total acceleration has nonzero raw means from
   gravity. After per-channel training standardization, validation/test stds
   remain near 1 but show up to ~14% subject shift.
4. **Class cues are complementary across sensor groups.** Dynamic activities
   are high-energy in body acceleration and gyroscope; static activities are
   separated largely by total acceleration orientation. This makes complete
   channel dropout (especially `total_acc`) a meaningful stress test.
5. **Signals are temporally smooth.** Lag-1 autocorrelations are high
   (0.75–0.93), so bursty packet loss removes coherent motion segments and is
   expected to behave differently from i.i.d. timestamp dropout. Both are
   therefore evaluated separately.
6. **Design implications.** Corruptions are applied on the standardized scale
   with zero-fill = training channel mean; paired fixed test corruptions and
   multiple seeds are used to separate architecture effects from input
   distribution effects.
"""))

nb.cells = C
out = ROOT / "notebooks" / "01_eda.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
