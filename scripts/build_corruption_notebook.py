"""Build notebooks/04_corruption_evaluation.ipynb."""

from pathlib import Path
import nbformat as nbf
from nb_common import new_nb, md, code, SETUP

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

nb = new_nb("corruption")
C = []
C.append(md(r"""
# 04 — How Robust Are Clean-Trained Models to Sensor Corruption?

**Question.** When trained only on clean data, how do vanilla Mamba-1, GRU,
TCN and Transformer degrade under Gaussian noise, temporal packet loss (i.i.d.
and bursty), complete channel dropout, and structured sensor-group loss?

All corruptions are applied to the **standardized** test windows
(`(N, 128, 9)`), with missing values set to 0.0 = the training channel mean.
Each condition uses one fixed corruption seed (`20260000 + index`), so every
model and training seed is evaluated on the *same* corrupted test set.

## Corruption grid

| Family | Severities | Primary average? |
|---|---|---|
| Clean | none | reported separately |
| Gaussian noise, `N(0, σ²)` per entry | σ = 0.1, 0.25, 0.5, 1.0 (training-std units) | yes |
| Timestamp dropout (whole timesteps, i.i.d.) | p = 0.1, 0.25, 0.5, 0.75 | yes |
| Burst packet loss (8-step bursts, 0.16 s) | target fraction p = 0.1, 0.25, 0.5, 0.75 | yes |
| Random complete channel dropout | k = 1,2,3,4,5 channels per window | yes |
| Structured sensor-group dropout | body acc, body gyro, total acc, all acc, all gyro | no (reported separately) |

The **primary robustness average** is the unweighted mean accuracy over the
17 corrupted conditions in the four primary families.
"""))
C.append(code(SETUP))
C.append(md("## 1. What the corruptions look like"))
C.append(code(r"""
from mamba_har.corruptions import corruption_conditions, apply_condition
from mamba_har.data import load_splits

splits = load_splits(ROOT / "data/processed/har_splits.npz")
specs = corruption_conditions()
show_ids = ["clean", "gauss_0.5", "tdrop_0.5", "burst_0.5", "cdrop_3"]
spec_by_id = {s["id"]: s for s in specs}
y_test = splits["y_test"]
walk_idx = int(np.flatnonzero(y_test == 0)[0])
x_walk = splits["X_test"][walk_idx:walk_idx + 1]

fig, axes = plt.subplots(1, len(show_ids), figsize=(15, 3.2), sharey=True)
for ax, cid in zip(axes, show_ids):
    xc = apply_condition(x_walk, spec_by_id[cid])[0]
    im = ax.imshow(xc.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
    ax.set_title(spec_by_id[cid]["label"], fontsize=9)
    ax.set_xlabel("Timestep (50 Hz)")
axes[0].set_yticks(range(9)); axes[0].set_yticklabels(CHANNEL_PRETTY, fontsize=7)
fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="standardized value")
fig.suptitle("One WALKING test window under representative corruptions (zero = training channel mean)", y=1.04)
fig.savefig(FIG / "corruption_examples.png")
plt.show()

rows = []
Xte = splits["X_test"]
for s in specs:
    xc = apply_condition(Xte, s)
    rows.append(dict(
        condition=s["id"], family=s["family"], severity=s["severity"], primary=s["primary"],
        zero_timestep_fraction=float((xc == 0).all(axis=2).mean()),
        zero_channel_fraction=float((xc == 0).all(axis=1).mean()),
    ))
cond_table = pd.DataFrame(rows)
print("Evaluation conditions and realized zero fractions (test set):")
display(cond_table.round(3))
"""))
C.append(md(r"""
**Observation.** Gaussian noise does not create exact zeros; timestamp and
burst dropout zero all nine channels at selected timesteps (the burst version
in contiguous 8-step blocks); channel dropout zeroes selected channels for the
entire 2.56 s window. Burst target p=0.1 is implemented as 2 bursts
(12.5% of steps) because bursts must be an integer number of 8-step blocks.
"""))
C.append(md("## 2. Robustness of clean-trained models"))
C.append(code(r"""
runs, metrics, latency = load_results(RESULTS)
clean = metrics[metrics["augment"] == "none"].copy()
rob = robustness_table(clean)
main_cols = ["model", "clean_acc_mean", "clean_acc_std", "clean_f1_mean",
             "corr_acc_mean", "corr_f1_mean", "corr_acc_worst", "rel_retention",
             "gaussian_acc", "timestamp_acc", "burst_acc", "channel_acc", "structured_acc_mean"]
table = rob[main_cols].copy()
table["model"] = table["model"].map(PRETTY)
num_cols = [c for c in table.columns if c != "model"]
print("Clean-trained models: mean over 3 seeds (corr_acc_mean = 17 primary corrupted conditions)")
display(table.set_index("model")[num_cols].round(4))
"""))
C.append(md("## 3. Accuracy vs severity by corruption family (clean-trained models)"))
C.append(code(r"""
from mamba_har.corruptions import corruption_conditions as _cc
specs = _cc()
meta = pd.DataFrame([{k: v for k, v in s.items() if k not in ("params", "seed")} for s in specs])

panel_specs = [
    ("gaussian_noise", "Gaussian noise", "σ (training std units)"),
    ("timestamp_dropout", "Timestamp dropout (i.i.d.)", "drop probability p"),
    ("burst_dropout", "Burst packet loss (8-step bursts)", "target dropped fraction p"),
    ("channel_dropout", "Complete channel dropout", "k channels dropped"),
]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey=True)
for ax, (fam, title, xlabel) in zip(axes.ravel(), panel_specs):
    sub = clean[clean["family"] == fam]
    g = sub.groupby(["model", "severity"])["accuracy"].agg(["mean", "std"]).reset_index()
    for name in MODELS:
        q = g[g["model"] == name].sort_values("severity")
        ax.plot(q["severity"], q["mean"], marker="o", ms=4, label=PRETTY[name], color=COLORS[name])
        ax.fill_between(q["severity"], q["mean"] - q["std"], q["mean"] + q["std"], color=COLORS[name], alpha=0.12)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1.02)
axes[0, 0].legend(frameon=True, loc="lower left")
fig.suptitle("Clean-trained models under increasing sensor corruption (mean ± std over 3 seeds)", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "clean_robustness_curves.png")
plt.show()
"""))
C.append(md("## 4. Mamba-1 condition-level results (clean-trained)"))
C.append(code(r"""
m = clean[clean["model"] == "mamba1"].copy()
order = [s["id"] for s in specs]
tab = m.groupby(["id", "family", "label", "severity", "primary"]).agg(
    acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
    f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
).reset_index()
tab["order"] = tab["id"].map({cid: i for i, cid in enumerate(order)})
tab = tab.sort_values("order").drop(columns="order")
display(tab.round(4).to_string(index=False))

print("\nWorst conditions for clean-trained Mamba-1 (mean accuracy):")
print(tab.sort_values("acc_mean").head(8)[["id", "label", "acc_mean", "acc_std", "f1_mean"]].round(4).to_string(index=False))
"""))
C.append(md("## 5. Where does clean Mamba-1 fail? Per-class view"))
C.append(code(r"""
sel_ids = ["clean", "gauss_1", "tdrop_0.5", "tdrop_0.75", "burst_0.5", "cdrop_3", "cdrop_5", "group_total_acc", "group_accelerometer_all"]
f1cols = [f"f1_{a}" for a in ACTIVITY_NAMES]
m = clean[clean["model"] == "mamba1"]
mat = m[m["id"].isin(sel_ids)].groupby("id")[f1cols].mean()
mat.columns = ACTIVITY_NAMES
mat = mat.reindex(sel_ids)
display(mat.round(3))

fig, ax = plt.subplots(figsize=(9, 4.4))
sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "F1 (mean over seeds)"}, ax=ax)
ax.set_title("Clean-trained Mamba-1: per-class F1 under selected corruptions")
ax.set_ylabel("")
ax.set_xlabel("")
fig.savefig(FIG / "mamba_clean_perclass_corrupt.png")
plt.show()
"""))
C.append(md(r"""
## 6. Findings

- **Vanilla Mamba-1 is clean-accurate but the least robust clean-trained model
  on the primary corruption average.** It reaches 90.7% clean accuracy, yet
  only 67.6% mean on the 17 primary corrupted conditions (TCN 73.3%, GRU
  72.5%, Transformer 69.2%) and a worst-condition accuracy of 21.2%.
- **Temporal missingness is the dominant failure mode.** Under 50% timestamp
  dropout Mamba-1 falls to ≈35.6% accuracy and under 50% burst loss to ≈37.2%;
  at 75% both drop to ≈21%. The family means are 58.2% (timestamp) and 59.7%
  (burst). All dynamic-class F1 scores collapse to 0.0 at p=0.75; the model
  predicts static classes instead of recovering the motion cue from the
  remaining ~25% of timesteps.
- **Channel dropout is the family where clean Mamba-1 does relatively well.**
  Its mean channel-dropout accuracy (70.1%) is higher than TCN (66.8%), GRU
  (63.7%) and Transformer (61.6%), consistent with the per-channel gating in
  the Mamba block. Even so, dropping 5 of 9 channels leaves only ≈51.1%
  accuracy.
- **Structured loss of gravity cues is information-limited.** When the three
  `total_acc` channels are removed, clean Mamba-1 reaches only ≈58.0% overall
  and its F1 for STANDING and LAYING is ≈0.00; body acceleration and gyroscope
  cannot distinguish these static postures. Removing all accelerometer
  channels leaves only ≈32.2%.
- **Clean accuracy hides these failures.** This motivates corruption-aware
  training without architecture modification (notebook 05) and raises the
  question of which corruption families must be seen during training
  (notebook 07).
"""))
nb.cells = C
nbf.write(nb, NB_DIR / "04_corruption_evaluation.ipynb")
print("wrote 04_corruption_evaluation.ipynb")
