"""Build notebooks/07_ablations_and_error_analysis.ipynb."""

from pathlib import Path
import nbformat as nbf
from nb_common import new_nb, md, code, SETUP

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

nb = new_nb("ablations")
C = []
C.append(md(r"""
# 07 — Ablations and Error Analysis

**Questions.**
1. Which corruption families must be present in the augmentation for Mamba-1 to
   become robust, and are gains specific to the families seen in training?
2. Does mixing clean windows into training matter (p_apply = 0.5 vs 0.8 vs 1.0)?
3. What errors remain after corruption-aware training?
4. How sensitive is the clean baseline to the learning rate (exploratory)?
"""))
C.append(code(SETUP))
C.append(md(r"""
## 1. Ablation presets

All ablation models are **vanilla Mamba-1 with the same 70,518 parameters**,
same optimizer/schedule/seeds and same evaluation grid. Only the online
training augmentation changes. Each preset is run with seeds 0, 1, 2.
"""))
C.append(code(r"""
runs, metrics_all, latency = load_results(RESULTS, include_exploratory=True)
m_runs = runs[(runs["model"] == "mamba1") & (~runs["run_id"].str.contains("_lr", na=False))].copy()
m_metrics = metrics_all[(metrics_all["model"] == "mamba1") & (~metrics_all["run_id"].str.contains("_lr", na=False))].copy()
available = set(m_runs["augment"])
print("Available Mamba-1 augmentation regimes:", sorted(available))
PRESET_ORDER = ["none", "noise_only", "time_only", "timestamp_only", "burst_only", "channel_only", "all_clean50", "all", "all_no_clean"]
PRESET_PRETTY = {
    "none": "No augmentation (clean)",
    "noise_only": "Noise only",
    "time_only": "Time only (iid+burst)",
    "timestamp_only": "Timestamp iid only",
    "burst_only": "Burst only",
    "channel_only": "Channel only",
    "all_clean50": "All, p_apply=0.5",
    "all": "All, p_apply=0.8 (full)",
    "all_no_clean": "All, p_apply=1.0",
}
present = [p for p in PRESET_ORDER if p in available]
assert "none" in present and "all" in present, "clean and full augmentation runs are required"
missing = [p for p in PRESET_ORDER if p not in available]
if missing:
    print("WARNING: missing presets:", missing)

rows = []
for preset in present:
    r = m_runs[m_runs["augment"] == preset]
    assert len(r) == 3, f"preset {preset} has {len(r)} seeds"
    mm = m_metrics[m_metrics["augment"] == preset]
    clean = mm[mm["family"] == "clean"]
    prim = mm[(mm["family"] != "clean") & (mm["primary"].astype(bool))]
    fam = prim.groupby("family")["accuracy"].mean()
    grp = mm[mm["family"] == "channel_group_dropout"]["accuracy"].mean()
    rows.append(dict(
        preset=PRESET_PRETTY[preset], key=preset,
        clean_acc=clean["accuracy"].mean(),
        gaussian=fam.get("gaussian_noise", np.nan),
        timestamp=fam.get("timestamp_dropout", np.nan),
        burst=fam.get("burst_dropout", np.nan),
        channel=fam.get("channel_dropout", np.nan),
        group=grp,
        primary_mean=prim["accuracy"].mean(),
        worst=prim.groupby("id")["accuracy"].mean().min(),
        params=int(r["params"].iloc[0]),
    ))
abl = pd.DataFrame(rows)
display(abl.drop(columns=["key"]).round(4).set_index("preset"))
"""))
C.append(md("## 2. Augmentation-component × evaluation-family heatmap"))
C.append(code(r"""
heat = abl.set_index("preset")[["clean_acc", "gaussian", "timestamp", "burst", "channel", "group"]]
heat.columns = ["Clean", "Gaussian", "Timestamp\ndrop", "Burst\nloss", "Channel\ndrop", "Channel\ngroup"]
fig, ax = plt.subplots(figsize=(8.4, 5.2))
sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis", vmin=0.45, vmax=0.95, ax=ax,
            cbar_kws={"label": "Mean accuracy (3 seeds)"})
ax.set_title("Mamba-1 augmentation ablation: mean accuracy by evaluation family")
ax.set_ylabel("Training augmentation"); ax.set_xlabel("Evaluation family")
fig.savefig(FIG / "ablation_heatmap.png")
plt.show()
"""))
C.append(md("## 3. Specificity of augmentation: gains relative to clean training"))
C.append(code(r"""
base = abl[abl["key"] == "none"].iloc[0]
gain_rows = []
for _, row in abl[abl["key"] != "none"].iterrows():
    gain_rows.append(dict(
        training_aug=row["preset"],
        Clean=row["clean_acc"] - base["clean_acc"],
        Gaussian=row["gaussian"] - base["gaussian"],
        Timestamp=row["timestamp"] - base["timestamp"],
        Burst=row["burst"] - base["burst"],
        Channel=row["channel"] - base["channel"],
        ChannelGroup=row["group"] - base["group"],
        PrimaryMean=row["primary_mean"] - base["primary_mean"],
    ))
gain_df = pd.DataFrame(gain_rows).set_index("training_aug")
display(gain_df.round(3))

fig, ax = plt.subplots(figsize=(9.2, 4.6))
sns.heatmap(gain_df, annot=True, fmt="+.2f", cmap="RdBu_r", center=0, vmin=-0.2, vmax=0.65, ax=ax,
            cbar_kws={"label": "Accuracy gain vs clean-trained Mamba-1"})
ax.set_title("Gains from each augmentation component (mean over 3 seeds)")
ax.set_ylabel("Training augmentation"); ax.set_xlabel("Evaluation family")
fig.savefig(FIG / "ablation_gain_heatmap.png")
plt.show()
"""))
C.append(md("## 4. Does clean-window mixing matter?"))
C.append(code(r"""
mix = abl[abl["key"].isin(["none", "all_clean50", "all", "all_no_clean"])]
mix = mix.set_index("preset")[["clean_acc", "primary_mean", "worst"]]
display(mix.round(4))
print("Full preset details: p_apply=0.5 -> all_clean50; p_apply=0.8 -> all; p_apply=1.0 -> all_no_clean.")
"""))
C.append(md(r"""
## 5. Error analysis: what remains hard after augmentation?

Normalized confusion matrices are computed from the saved per-sample
predictions (mean over three seeds, rows = true class, columns = prediction).
"""))
C.append(code(r"""
from sklearn.metrics import confusion_matrix
from mamba_har.analysis import load_predictions

ids = lambda aug: [f"mamba1_aug-{aug}_seed{s}" for s in (0, 1, 2)]
short = ["WALK", "UP", "DOWN", "SIT", "STAND", "LAY"]
fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))
for row, cid in enumerate(["tdrop_0.75", "cdrop_5"]):
    for col, aug in enumerate(["none", "all"]):
        y_true_ref = None
        cms = []
        for rid in ids(aug):
            conds, yt, pr = load_predictions(RESULTS, rid)
            j = int(np.flatnonzero(conds == cid)[0])
            y_true_ref = yt
            cms.append(confusion_matrix(yt, pr[j], labels=range(6), normalize="true"))
        cm = np.mean(cms, axis=0)
        ax = axes[row, col]
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar=False,
                    xticklabels=short, yticklabels=short)
        ax.set_title(f"{cid} | {'clean-trained' if aug == 'none' else 'corruption-aware'}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.suptitle("Mamba-1 confusion matrices (row-normalized, mean over 3 seeds)", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "confusion_temporal_channel.png")
plt.show()
"""))
C.append(md("## 6. Learning-rate sensitivity (exploratory, seed 0)"))
C.append(code(r"""
lr_runs = runs[runs["run_id"].str.contains("_lr", na=False)].copy()
if len(lr_runs) == 0:
    print("No learning-rate sensitivity runs found in results/.")
else:
    lr_rows = []
    for _, r in lr_runs.iterrows():
        meta = json.loads((RESULTS / "runs" / r["run_id"] / "meta.json").read_text(encoding="utf-8"))
        lr_rows.append(dict(
            run_id=r["run_id"], lr=meta["config"]["lr"], best_epoch=int(r["best_epoch"]),
            clean_acc=r["test_clean_acc"], corr_acc=r["test_primary_corr_acc_mean"],
            worst=r["test_primary_corr_acc_worst"], train_time_sec=r["train_time_sec"],
        ))
    display(pd.DataFrame(lr_rows).round(4).to_string(index=False))
    print("These runs are exploratory (seed 0 only) and are not included in the main multi-seed tables.")
"""))
C.append(md(r"""
## 7. Findings

- **Timestamp-only is the strongest single temporal component.** It raises the
  timestamp family mean from 58.2% to 91.2%, generalises to burst loss
  (59.7% to 87.8%) and lifts the primary mean to 82.2%, while leaving channel
  dropout at 70.5% (clean-trained: 70.1%).
- **Channel-only is necessary for channel robustness.** It raises random channel
  dropout from 70.1% to 83.0% and structured group accuracy from 65.7% to
  74.2%, but provides little temporal protection (timestamp 66.7%).
- **Noise-only is not enough.** Gaussian accuracy rises from 81.8% to 90.9%,
  yet the primary mean is essentially unchanged (67.6% to 68.0%) and
  worst-condition accuracy falls from 21.2% to 18.3%. Gaussian robustness does
  not transfer to missing data.
- **Temporal augmentations interact.** The combined time-only preset (i.i.d.
  plus burst) reaches 84.8% timestamp / 85.2% burst but a lower primary mean
  (78.6%) than timestamp-only: splitting the augmentation budget across two
  temporal families is not automatically better.
- **The full mixture is best overall.** p_apply=0.8 reaches 88.4% primary mean
  and 71.7% worst; p_apply=0.5 gives 87.6%/71.0% and p_apply=1.0 gives
  87.3%/70.6%. Mixing clean windows helps modestly, and p_apply=0.8 is a
  reasonable pre-specified middle setting.
- **Residual errors are structural.** Even after augmentation, removing all
  `total_acc` channels leaves standing/laying nearly unrecognizable, and
  removing all accelerometer channels leaves mostly static-class confusion.
  Under 75% timestamp loss, clean-trained Mamba-1 maps most dynamic windows to
  SIT/STAND, whereas the corruption-aware model keeps the walking/stairs
  distinctions.
- **Learning-rate sensitivity is exploratory** (seed 0 only): clean Mamba-1
  reaches 66.2-76.5% primary corrupted accuracy for lr 5e-4 to 3e-3 (clean
  accuracy 90.8-92.4%), never approaching the augmented 88.4%.
"""))
nb.cells = C
nbf.write(nb, NB_DIR / "07_ablations_and_error_analysis.ipynb")
print("wrote 07_ablations_and_error_analysis.ipynb")
