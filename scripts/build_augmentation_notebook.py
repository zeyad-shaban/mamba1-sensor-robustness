"""Build notebooks/05_corruption_aware_training.ipynb."""

from pathlib import Path
import nbformat as nbf
from nb_common import new_nb, md, code, SETUP

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

nb = new_nb("augmentation")
C = []
C.append(md(r"""
# 05 — Corruption-Aware Training: Same Mamba-1, Different Input Distribution

**Question.** Can we improve robustness of the *same* vanilla Mamba-1
architecture by only augmenting the training inputs with sensor corruptions?

**Proposed intervention (input-only, no architecture change).** For every
training window independently:
- with probability 0.2 the window stays clean;
- otherwise one family is chosen uniformly from
  {Gaussian noise, timestamp dropout, burst dropout, channel dropout} and a
  severity is drawn uniformly from its training range;
- the corrupted window replaces the clean window for that training step.

| Family | Severity range during training |
|---|---|
| Gaussian noise | σ ~ U(0.05, 1.0) training-std units |
| Timestamp dropout | p ~ U(0.05, 0.75) |
| Burst dropout | target fraction ~ U(0.1, 0.75), bursts of 8 timesteps |
| Channel dropout | k ~ U{1, 2, 3, 4, 5} channels |

The model class, parameters, optimizer, schedule, early stopping, splits and
test-corruption grid are unchanged from notebook 03/04. The same `all`
augmentation is also applied to GRU, TCN and Transformer for a fair
architecture comparison (notebook 06). **No test-time corruption or test-time
adaptation is used.**
"""))
C.append(code(SETUP))
C.append(md("## 1. Augmentation presets and illustrative examples"))
C.append(code(r"""
rows = []
for name, cfg in AUGMENT_PRESETS.items():
    rows.append(dict(preset=name, families="+".join(cfg.families), p_apply=cfg.p_apply,
                     noise=f"{cfg.noise_sigma_min:g}-{cfg.noise_sigma_max:g}",
                     timestamp=f"{cfg.timestamp_p_min:g}-{cfg.timestamp_p_max:g}",
                     burst=f"{cfg.burst_rate_min:g}-{cfg.burst_rate_max:g}",
                     channel=f"{cfg.channel_k_min}-{cfg.channel_k_max}"))
display(pd.DataFrame(rows).set_index("preset"))

# Illustrative single-window augmentations (same operators, fixed severities for plotting)
from mamba_har.corruptions import gaussian_noise, timestamp_dropout, burst_dropout, random_channel_dropout
from mamba_har.data import load_splits
splits = load_splits(ROOT / "data/processed/har_splits.npz")
x0 = splits["X_train"][int(np.flatnonzero(splits["y_train"] == 1)[0])]
rng = np.random.default_rng(3)
examples = [
    ("Clean", x0),
    ("Gaussian σ=0.5", gaussian_noise(x0[None], 0.5, rng)[0]),
    ("Timestamp p=0.5", timestamp_dropout(x0[None], 0.5, rng)[0]),
    ("Burst p=0.5", burst_dropout(x0[None], 0.5, rng)[0]),
    ("Channel k=3", random_channel_dropout(x0[None], 3, rng)[0]),
]
fig, axes = plt.subplots(1, 5, figsize=(15, 3.1), sharey=True)
for ax, (title, xx) in zip(axes, examples):
    im = ax.imshow(xx.T, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest")
    ax.set_title(title, fontsize=9); ax.set_xlabel("Timestep")
axes[0].set_yticks(range(9)); axes[0].set_yticklabels(CHANNEL_PRETTY, fontsize=7)
fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="standardized value")
fig.suptitle("Illustrative training corruptions (one WALKING_UPSTAIRS window)", y=1.04)
fig.savefig(FIG / "augmentation_examples.png")
plt.show()
"""))
C.append(md(r"""
## 2. Training runs and aggregate comparison

Twenty-four runs are analyzed here: 4 architectures × 2 training regimes
(clean vs `all`) × 3 seeds. The clean runs are the same runs analyzed in
notebook 04. The augmentations are generated online on CPU and only alter the
training input; parameter counts are identical between regimes.
"""))
C.append(code(r"""
runs, metrics, latency = load_results(RESULTS)
aug_runs = runs[runs["augment"].isin(["none", "all"])].copy()
assert len(aug_runs) == 24, len(aug_runs)
rob = robustness_table(metrics[metrics["augment"].isin(["none", "all"])])
rob["model"] = rob["model"].map(PRETTY)
rob["regime"] = rob["augment"].map({"none": "Clean-trained", "all": "Corruption-aware"})
cols = ["model", "regime", "clean_acc_mean", "clean_acc_std", "clean_f1_mean",
        "corr_acc_mean", "corr_f1_mean", "corr_acc_worst", "rel_retention",
        "gaussian_acc", "timestamp_acc", "burst_acc", "channel_acc", "structured_acc_mean"]
display(rob[cols].round(4).set_index(["regime", "model"]))
"""))
C.append(md(r"""
## 3. Mamba-1 clean vs corruption-aware: uncertainty and paired gains

Bootstrap intervals resample the 2,947 test windows (2,000 resamples), keeping
conditions and seeds paired. For a single condition, accuracy is computed per
seed and averaged; for the primary mean, accuracy is averaged over the 17
corrupted conditions and then over seeds within each bootstrap resample. These
intervals quantify test-window sampling uncertainty given the fixed training
runs; seed variability is reported separately as mean ± std across the three
training seeds.
"""))
C.append(code(r"""
from mamba_har.analysis import bootstrap_primary_mean_ci, bootstrap_primary_difference_ci
specs = corruption_conditions()
PRIMARY_IDS = [s["id"] for s in specs if s["primary"] and s["family"] != "clean"]
ids = lambda model, aug: [f"{model}_aug-{aug}_seed{s}" for s in (0, 1, 2)]

print("Mamba-1 primary robustness average (17 corrupted conditions):")
b_clean = bootstrap_primary_mean_ci(RESULTS, ids("mamba1", "none"), PRIMARY_IDS)
b_aug = bootstrap_primary_mean_ci(RESULTS, ids("mamba1", "all"), PRIMARY_IDS)
d_all = bootstrap_primary_difference_ci(RESULTS, ids("mamba1", "all"), ids("mamba1", "none"), PRIMARY_IDS)
display(pd.DataFrame([
    dict(regime="Clean-trained Mamba-1", mean=b_clean["mean"], seed_std=b_clean["seed_std"], ci_low=b_clean["ci_low"], ci_high=b_clean["ci_high"]),
    dict(regime="Corruption-aware Mamba-1", mean=b_aug["mean"], seed_std=b_aug["seed_std"], ci_low=b_aug["ci_low"], ci_high=b_aug["ci_high"]),
]).round(4).to_string(index=False))
print(f"Paired primary-average gain: {d_all['diff']:+.4f}  95% bootstrap CI [{d_all['ci_low']:+.4f}, {d_all['ci_high']:+.4f}]")

key_ids = ["clean", "gauss_0.5", "gauss_1", "tdrop_0.25", "tdrop_0.5", "tdrop_0.75",
           "burst_0.5", "burst_0.75", "cdrop_3", "cdrop_5", "group_total_acc", "group_accelerometer_all"]
rows = []
for cid in key_ids:
    pa, yt = predictions_for_condition(RESULTS, ids("mamba1", "all"), cid)
    pb, _ = predictions_for_condition(RESULTS, ids("mamba1", "none"), cid)
    ca = bootstrap_accuracy_ci(pa, yt); cb = bootstrap_accuracy_ci(pb, yt)
    dd = bootstrap_difference_ci(pa, pb, yt)
    rows.append(dict(condition=cid, clean_acc=cb["mean"], clean_ci=f"[{cb['ci_low']:.3f}, {cb['ci_high']:.3f}]",
                     aug_acc=ca["mean"], aug_ci=f"[{ca['ci_low']:.3f}, {ca['ci_high']:.3f}]",
                     gain=dd["diff"], gain_ci=f"[{dd['ci_low']:+.3f}, {dd['ci_high']:+.3f}]"))
display(pd.DataFrame(rows).round(4).to_string(index=False))
"""))
C.append(md("## 4. Robustness curves: Mamba-1 clean vs corruption-aware"))
C.append(code(r"""
meta = pd.DataFrame([{k: v for k, v in s.items() if k not in ("params", "seed")} for s in specs])
panel_specs = [
    ("gaussian_noise", "Gaussian noise", "σ (training std units)"),
    ("timestamp_dropout", "Timestamp dropout (i.i.d.)", "drop probability p"),
    ("burst_dropout", "Burst packet loss (8-step bursts)", "target dropped fraction p"),
    ("channel_dropout", "Complete channel dropout", "k channels dropped"),
]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharey=True)
style = {"none": ("o", "--", "Clean-trained Mamba-1"), "all": ("s", "-", "Corruption-aware Mamba-1")}
for ax, (fam, title, xlabel) in zip(axes.ravel(), panel_specs):
    sub = metrics[(metrics["model"] == "mamba1") & (metrics["family"] == fam)]
    for aug in ["none", "all"]:
        marker, ls, label = style[aug]
        q = sub[sub["augment"] == aug].groupby("severity")["accuracy"].agg(["mean", "std"]).reset_index().sort_values("severity")
        ax.plot(q["severity"], q["mean"], marker=marker, ls=ls, lw=2, label=label)
        ax.fill_between(q["severity"], q["mean"] - q["std"], q["mean"] + q["std"], alpha=0.15)
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("Test accuracy"); ax.set_ylim(0, 1.02)
axes[0, 0].legend(frameon=True, loc="lower left")
fig.suptitle("Vanilla Mamba-1: effect of corruption-aware training across corruption families", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "mamba_robustness_curves.png")
plt.show()
"""))
C.append(md("## 5. Condition-level gains: where augmentation helps and where it cannot"))
C.append(code(r"""
m = metrics[(metrics["model"] == "mamba1") & (metrics["augment"].isin(["none", "all"]))]
piv = m.pivot_table(index=["id", "family", "label", "primary"], columns="augment", values="accuracy", aggfunc="mean").reset_index()
piv["gain"] = piv["all"] - piv["none"]
piv = piv.sort_values("gain")
print("Sorted by augmentation gain (mean over 3 seeds):")
display(piv.round(4).to_string(index=False))

# Dumbbell-style plot
fig, ax = plt.subplots(figsize=(8.2, 7.2))
ypos = np.arange(len(piv))
ax.hlines(y=ypos, xmin=piv["none"], xmax=piv["all"], color="#bbbbbb", lw=2)
ax.scatter(piv["none"], ypos, color="tab:gray", label="Clean-trained", zorder=3)
ax.scatter(piv["all"], ypos, color="#6a3d9a", label="Corruption-aware", zorder=4)
ax.set_yticks(ypos); ax.set_yticklabels(piv["id"], fontsize=8)
ax.set_xlabel("Test accuracy (mean over 3 seeds)"); ax.set_xlim(0, 1.0)
ax.set_title("Mamba-1: clean-trained vs corruption-aware accuracy for all 23 conditions")
ax.legend(loc="lower right", frameon=True)
fig.tight_layout()
fig.savefig(FIG / "mamba_condition_gains.png")
plt.show()
"""))
C.append(md("## 6. Per-class effects"))
C.append(code(r"""
from mamba_har.corruptions import corruption_conditions as _cc
specs = _cc()
sel_ids = ["clean", "gauss_1", "tdrop_0.5", "tdrop_0.75", "burst_0.5", "cdrop_3", "cdrop_5", "group_total_acc", "group_accelerometer_all"]
m = metrics[metrics["model"] == "mamba1"]
f1cols = [f"f1_{a}" for a in ACTIVITY_NAMES]
for cid in sel_ids:
    sub = m[m["id"] == cid]
    a = sub[sub["augment"] == "all"][f1cols].mean(); b = sub[sub["augment"] == "none"][f1cols].mean()
    if cid in ("clean", "tdrop_0.75", "cdrop_5", "group_total_acc"):
        print(f"\n{cid}: per-class F1 (mean over 3 seeds)")
        display(pd.DataFrame({"clean-trained": b.values, "corruption-aware": a.values, "gain": (a - b).values}, index=ACTIVITY_NAMES).round(3))

# Heatmap of augmentation gain in per-class F1
gains = []
for cid in sel_ids:
    sub = m[m["id"] == cid]
    gains.append(sub[sub["augment"] == "all"][f1cols].mean().values - sub[sub["augment"] == "none"][f1cols].mean().values)
gain_df = pd.DataFrame(gains, index=sel_ids, columns=ACTIVITY_NAMES)
fig, ax = plt.subplots(figsize=(9, 4.2))
sns.heatmap(gain_df, annot=True, fmt="+.2f", cmap="RdBu_r", center=0, vmin=-0.1, vmax=0.8, ax=ax,
            cbar_kws={"label": "F1 gain (corruption-aware minus clean-trained)"})
ax.set_title("Per-class F1 gain from corruption-aware training (Mamba-1, mean over 3 seeds)")
ax.set_ylabel(""); ax.set_xlabel("")
fig.savefig(FIG / "mamba_perclass_f1_gain.png")
plt.show()
"""))
C.append(md(r"""
## 7. Findings (objective)

- **Corruption-aware training dramatically improves vanilla Mamba-1.** Mean
  primary corrupted accuracy rises from ≈67.6% to ≈88.4% (+20.8 points), the
  worst-condition accuracy from ≈21.2% to ≈71.7%, and clean test accuracy from
  ≈90.7% to ≈92.1%. The latter is a small but consistent improvement, not an
  accuracy–robustness trade-off in this setup.
- **The largest gains are exactly where clean training collapsed.** At 50–75%
  timestamp dropout accuracy increases by ≈55–65 points; burst loss behaves
  similarly. At σ=1 Gaussian noise the gain is ≈28 points, and at 5-channel
  dropout ≈21 points. Mamba-1 under 75% timestamp loss no longer predicts only
  static classes; every activity F1 exceeds 0.8.
- **Not all failures disappear.** When all three `total_acc` channels are
  removed, accuracy rises only from ≈58% to ≈63%, and STANDING/LAYING F1 stays
  below 0.1. The missing gravity-orientation cue is information-theoretically
  unavailable from the remaining body channels. Augmentation cannot create
  information that was destroyed; it can only teach the model to use what is
  left.
- **Clean-class trade-offs are small.** Clean per-class F1 for SITTING dips
  slightly (≈0.82 → ≈0.81); dynamic classes and LAYING improve. No class
  collapses cleanly.
- **This is an input-distribution effect, not an architecture change.** The
  network has the same parameters as the clean-trained Mamba-1; only the
  training inputs changed. The next notebook checks whether the same
  intervention helps the three baseline architectures.
"""))
nb.cells = C
nbf.write(nb, NB_DIR / "05_corruption_aware_training.ipynb")
print("wrote 05_corruption_aware_training.ipynb")
