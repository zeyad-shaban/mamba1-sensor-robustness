"""Build notebooks/06_architecture_comparison_and_cost.ipynb."""

from pathlib import Path
import nbformat as nbf
from nb_common import new_nb, md, code, SETUP

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

nb = new_nb("comparison")
C = []
C.append(md(r"""
# 06 — Architecture Comparison and Computational Cost

**Question.** Is the robustness gain specific to Mamba-1, or does the same
corruption-aware input augmentation help GRU, TCN and Transformer as well? How
do the architectures compare in accuracy, robustness, parameter count and
inference latency?

All four architectures were trained with the same recipe in both regimes
(clean vs `all` augmentation), three seeds each (24 runs). Latencies are
measured on the eager implementations (no `torch.compile`) on the same Kaggle
T4 GPU with CUDA events: 20 warm-up calls followed by 100 timed calls; median
per-batch latency is reported. Because Mamba's scan here is a readable PyTorch
reference implementation rather than a fused CUDA kernel, latency numbers
characterize this implementation, not an optimized Mamba deployment.
"""))
C.append(code(SETUP))
C.append(md("## 1. Main comparison table"))
C.append(code(r"""
runs, metrics, latency = load_results(RESULTS)
sub = runs[runs["augment"].isin(["none", "all"])].copy()
assert len(sub) == 24
rob = robustness_table(metrics[metrics["augment"].isin(["none", "all"])])
rob["model_pretty"] = rob["model"].map(PRETTY)
rob["regime"] = rob["augment"].map({"none": "Clean-trained", "all": "Corruption-aware"})
cols = ["model_pretty", "regime", "clean_acc_mean", "clean_acc_std", "clean_f1_mean",
        "corr_acc_mean", "corr_acc_worst", "rel_retention", "params"]
display(rob[cols].round(4).set_index(["regime", "model_pretty"]))
"""))
C.append(md("## 2. Accuracy, robustness and worst case"))
C.append(code(r"""
agg = sub.groupby(["model", "augment"], as_index=False).agg(
    clean_mean=("test_clean_acc", "mean"), clean_std=("test_clean_acc", "std"),
    corr_mean=("test_primary_corr_acc_mean", "mean"), corr_std=("test_primary_corr_acc_mean", "std"),
    worst_mean=("test_primary_corr_acc_worst", "mean"), worst_std=("test_primary_corr_acc_worst", "std"),
)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
metrics_plot = [("clean_mean", "clean_std", "Clean test accuracy"),
                ("corr_mean", "corr_std", "Mean primary corrupted accuracy"),
                ("worst_mean", "worst_std", "Worst primary condition accuracy")]
xpos = np.arange(len(MODELS))
for ax, (mcol, scol, title) in zip(axes, metrics_plot):
    width = 0.36
    for j, aug in enumerate(["none", "all"]):
        vals, errs = [], []
        for name in MODELS:
            row = agg[(agg["model"] == name) & (agg["augment"] == aug)]
            vals.append(float(row[mcol].iloc[0])); errs.append(float(row[scol].iloc[0]))
        offset = (-width / 2 if j == 0 else width / 2)
        ax.bar(xpos + offset, vals, width=width, yerr=errs, capsize=3,
               label=("Clean-trained" if aug == "none" else "Corruption-aware"),
               color=("#9e9e9e" if aug == "none" else "#6a3d9a"), edgecolor="k", linewidth=0.5)
    ax.set_xticks(xpos); ax.set_xticklabels([PRETTY[m] for m in MODELS], rotation=12)
    ax.set_ylim(0, 1.05); ax.set_title(title); ax.set_ylabel("Accuracy (mean ± std over 3 seeds)")
axes[0].legend(frameon=True, loc="lower left", fontsize=8)
fig.suptitle("Architecture comparison under matched training recipe", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "architecture_comparison.png")
plt.show()
"""))
C.append(md("## 3. Per-family mean accuracy (heatmap)"))
C.append(code(r"""
fam_order = ["gaussian_noise", "timestamp_dropout", "burst_dropout", "channel_dropout", "channel_group_dropout"]
fam_names = {"gaussian_noise": "Gaussian", "timestamp_dropout": "Timestamp drop", "burst_dropout": "Burst loss",
             "channel_dropout": "Channel drop (random)", "channel_group_dropout": "Channel group drop"}
fm = metrics[metrics["augment"].isin(["none", "all"]) & (metrics["family"] != "clean")].groupby(
    ["model", "augment", "family"])["accuracy"].mean().unstack().reindex(columns=fam_order)
fm.columns = [fam_names[c] for c in fm.columns]
rows = []
for aug in ["none", "all"]:
    for name in MODELS:
        r = fm.loc[(name, aug)].rename(f"{PRETTY[name]} ({'clean-trained' if aug == 'none' else 'corruption-aware'})")
        rows.append(r)
heat = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8.0, 5.0))
sns.heatmap(heat, annot=True, fmt=".3f", cmap="viridis", vmin=0.45, vmax=0.95, ax=ax,
            cbar_kws={"label": "Mean accuracy over severities and seeds"})
ax.set_title("Per-family accuracy: architecture × training regime")
ax.set_xlabel(""); ax.set_ylabel("")
fig.savefig(FIG / "family_heatmap.png")
plt.show()
display(heat.round(3))
"""))
C.append(md("## 4. Paired bootstrap comparison of the primary robustness average"))
C.append(code(r"""
from mamba_har.analysis import bootstrap_primary_mean_ci, bootstrap_primary_difference_ci
specs = corruption_conditions()
PRIMARY_IDS = [s["id"] for s in specs if s["primary"] and s["family"] != "clean"]
ids = lambda model, aug: [f"{model}_aug-{aug}_seed{s}" for s in (0, 1, 2)]

rows = []
for aug in ["none", "all"]:
    for name in MODELS:
        b = bootstrap_primary_mean_ci(RESULTS, ids(name, aug), PRIMARY_IDS)
        rows.append(dict(model=PRETTY[name], regime=("Clean-trained" if aug == "none" else "Corruption-aware"),
                         mean=b["mean"], seed_std=b["seed_std"], ci_low=b["ci_low"], ci_high=b["ci_high"]))
display(pd.DataFrame(rows).round(4).set_index(["regime", "model"]))

print("\nPaired gain from corruption-aware training within each architecture (17-condition mean):")
rows = []
for name in MODELS:
    d = bootstrap_primary_difference_ci(RESULTS, ids(name, "all"), ids(name, "none"), PRIMARY_IDS)
    rows.append(dict(model=PRETTY[name], gain=d["diff"], ci_low=d["ci_low"], ci_high=d["ci_high"], p_boot=d["p_two_sided_bootstrap"]))
display(pd.DataFrame(rows).round(4).to_string(index=False))

print("\nCorruption-aware models: paired difference in 17-condition mean vs corruption-aware Mamba-1:")
rows = []
for name in MODELS[1:]:
    d = bootstrap_primary_difference_ci(RESULTS, ids("mamba1", "all"), ids(name, "all"), PRIMARY_IDS)
    rows.append(dict(comparison=f"Mamba-1 - {PRETTY[name]}", diff=d["diff"], ci_low=d["ci_low"], ci_high=d["ci_high"], p_boot=d["p_two_sided_bootstrap"]))
display(pd.DataFrame(rows).round(4).to_string(index=False))
"""))
C.append(md("## 5. Parameter count and inference latency"))
C.append(code(r"""
# GPU latency is written by the latency-measurement cell in the interactive Kaggle notebook.
lat_path = RESULTS / "latency_long.csv"
if lat_path.is_file():
    lat = pd.read_csv(lat_path)
    display(lat[lat["batch_size"].isin([1, 64, 256])][
        ["model", "batch_size", "params", "ms_per_batch_median", "ms_per_sample_median", "device_name"]
    ].round(3).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sub = lat[lat["batch_size"] == 1].set_index("model")
    order = [m for m in MODELS if m in sub.index]
    axes[0].bar([PRETTY[m] for m in order], sub.loc[order, "ms_per_sample_median"], color=[COLORS[m] for m in order], edgecolor="k", lw=0.5)
    axes[0].set_ylabel("Median latency per window (ms, batch 1)"); axes[0].set_title("T4 GPU, eager implementation, batch 1")
    sub64 = lat[lat["batch_size"] == 64].set_index("model")
    axes[1].bar([PRETTY[m] for m in order], sub64.loc[order, "ms_per_sample_median"], color=[COLORS[m] for m in order], edgecolor="k", lw=0.5)
    axes[1].set_ylabel("Median latency per window (ms, batch 64)"); axes[1].set_title("T4 GPU, eager implementation, batch 64")
    fig.suptitle("Latency of the readable PyTorch implementation (not a fused Mamba kernel)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "latency_params.png")
    plt.show()
else:
    print("results/latency_long.csv not found yet - run the latency cell in the Kaggle notebook and re-download results.")

cpu_path = RESULTS / "latency_cpu.csv"
if cpu_path.is_file():
    print("\nLocal CPU latency (4-core Intel i7-1165G7, eager, median of 20 runs):")
    cpu = pd.read_csv(cpu_path)
    display(cpu[cpu["batch_size"].isin([1, 64])][["model", "batch_size", "ms_per_batch_median", "ms_per_sample_median", "device_name"]].round(3).to_string(index=False))
"""))
C.append(md(r"""
## 6. Findings

- **Corruption-aware training helps every architecture**, not just Mamba-1:
  mean primary corrupted accuracy improves by 13.5–20.8 points for all four
  models, and every paired bootstrap interval for the gain excludes zero.
- **After augmentation, Mamba-1 has the highest primary corrupted average**
  (88.4%), slightly ahead of GRU (87.9%), TCN (86.8%) and Transformer (83.9%),
  and is tied for the highest clean accuracy (92.1% vs. 92.0% for GRU). The
  margin over GRU is not resolved: paired difference +0.6 points, 95% CI
  [-0.2, +1.7]. The honest conclusion is that Mamba-1 becomes competitive
  rather than uniquely robust.
- **Clean-trained rankings differ sharply from robust rankings.** Clean-trained
  TCN has the best clean accuracy and best primary corrupted average (73.3%),
  while clean-trained Mamba-1 is last on the primary average (67.6%) despite
  being second on clean accuracy. Architecture conclusions therefore depend on
  whether corrupted deployment is part of the evaluation.
- **Transformer is consistently the weakest on accuracy** in both regimes
  (clean 89.4%, clean-trained corr 69.2%, corruption-aware corr 83.9%). Its
  latency is lower than Mamba-1 and TCN at batch 1 (1.42 ms vs. 5.51 and
  2.06 ms) but higher than GRU (0.47 ms).
- **Cost caveat.** The Mamba-1 numbers use our readable PyTorch doubling scan.
  With a fused CUDA selective-scan kernel, Mamba's latency would be lower;
  these measurements should not be read as an optimized Mamba-vs-GRU speed
  benchmark. Parameter counts are comparable: Transformer 63.9K, Mamba-1
  70.5K, TCN 71.3K, GRU 87.3K.
- **Structured channel-group failures remain hard for every model.** Dropping
  all `total_acc` channels or all accelerometer channels removes information
  needed for static posture classes; no architecture fully overcomes this.
"""))
nb.cells = C
nbf.write(nb, NB_DIR / "06_architecture_comparison_and_cost.ipynb")
print("wrote 06_architecture_comparison_and_cost.ipynb")
