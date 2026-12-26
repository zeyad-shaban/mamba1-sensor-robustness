"""Generate LaTeX tables and a JSON of key numbers from results/."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mamba_har.analysis import (  # noqa: E402
    bootstrap_primary_difference_ci,
    bootstrap_primary_mean_ci,
    load_predictions,
    load_results,
    robustness_table,
)
from mamba_har.corruptions import corruption_conditions  # noqa: E402
from mamba_har.data import ACTIVITY_NAMES  # noqa: E402

RESULTS = ROOT / "results"
TABLES = ROOT / "paper" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
PRETTY = {"mamba1": "Mamba-1", "gru": "GRU", "tcn": "TCN", "transformer": "Transformer"}
MODELS = ["mamba1", "gru", "tcn", "transformer"]
REGIME = {"none": "Clean-trained", "all": "Corruption-aware"}


def pm(mean, std, nd=1):
    return f"{mean*100:.{nd}f} $\\pm$ {std*100:.{nd}f}"


def pct(x, nd=1):
    return f"{x*100:.{nd}f}"


runs, metrics, _ = load_results(RESULTS)
specs = corruption_conditions()
PRIMARY_IDS = [s["id"] for s in specs if s["primary"] and s["family"] != "clean"]
rob = robustness_table(metrics[metrics["augment"].isin(["none", "all"])])
rob_idx = rob.set_index(["model", "augment"])

# ---------------------------------------------------------------------------
# Table: main results
# ---------------------------------------------------------------------------
lines = [
    r"\begin{tabular}{llcccccc}",
    r"\toprule",
    r"Model & Training & Clean Acc. & Clean F1 & Corr. Acc. & Worst & Ret. & Params \\",
    r"\midrule",
]
for aug in ["none", "all"]:
    for m in MODELS:
        r = rob_idx.loc[(m, aug)]
        lines.append(
            f"{PRETTY[m]} & {REGIME[aug]} & {pm(r['clean_acc_mean'], r['clean_acc_std'])} & "
            f"{pct(r['clean_f1_mean'])} & {pct(r['corr_acc_mean'])} & {pct(r['corr_acc_worst'])} & "
            f"{r['rel_retention']:.3f} & {int(r['params']):,} \\\\"
        )
    if aug == "none":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "tab_main_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: per-family means
# ---------------------------------------------------------------------------
lines = [
    r"\begin{tabular}{llccccc}",
    r"\toprule",
    r"Model & Training & Gaussian & Timestamp & Burst & Channel & Structured \\",
    r"\midrule",
]
for aug in ["none", "all"]:
    for m in MODELS:
        r = rob_idx.loc[(m, aug)]
        lines.append(
            f"{PRETTY[m]} & {REGIME[aug]} & {pct(r['gaussian_acc'])} & {pct(r['timestamp_acc'])} & "
            f"{pct(r['burst_acc'])} & {pct(r['channel_acc'])} & {pct(r['structured_acc_mean'])} \\\\"
        )
    if aug == "none":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "tab_family_results.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: primary robustness with bootstrap CIs
# ---------------------------------------------------------------------------
ids = lambda model, aug: [f"{model}_aug-{aug}_seed{s}" for s in (0, 1, 2)]
lines = [
    r"\begin{tabular}{llccc}",
    r"\toprule",
    r"Model & Training & Mean Corr. Acc. & 95\% CI & Seed std \\",
    r"\midrule",
]
ci_rows = []
for aug in ["none", "all"]:
    for m in MODELS:
        b = bootstrap_primary_mean_ci(RESULTS, ids(m, aug), PRIMARY_IDS)
        ci_rows.append(dict(model=m, augment=aug, **b))
        lines.append(
            f"{PRETTY[m]} & {REGIME[aug]} & {pct(b['mean'])} & [{pct(b['ci_low'])}, {pct(b['ci_high'])}] & {pct(b['seed_std'])} \\\\"
        )
    if aug == "none":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "tab_primary_ci.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: augmentation gains within each architecture
# ---------------------------------------------------------------------------
gain_rows = []
for m in MODELS:
    d = bootstrap_primary_difference_ci(RESULTS, ids(m, "all"), ids(m, "none"), PRIMARY_IDS)
    gain_rows.append(dict(model=m, **d))
lines = [
    r"\begin{tabular}{lccc}",
    r"\toprule",
    r"Model & Gain (Corr. Acc.) & 95\% CI & Bootstrap p \\",
    r"\midrule",
]
for g in gain_rows:
    lines.append(
        f"{PRETTY[g['model']]} & {g['diff']*100:+.1f} & [{g['ci_low']*100:+.1f}, {g['ci_high']*100:+.1f}] & {g['p_two_sided_bootstrap']:.3f} \\\\"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "tab_augmentation_gains.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: per-class F1 for Mamba-1 under selected conditions
# ---------------------------------------------------------------------------
mm = metrics[metrics["model"] == "mamba1"]
cond_show = [("clean", "Clean"), ("tdrop_0.75", "T-drop 0.75"), ("cdrop_5", "Ch-drop 5"), ("group_total_acc", "Drop total acc")]
lines = [
    r"\begin{tabular}{lcccc}",
    r"\toprule",
    r"Class & Clean (C/A) & T-drop 0.75 (C/A) & Ch-drop 5 (C/A) & Drop total acc (C/A) \\",
    r"\midrule",
]
for act in ACTIVITY_NAMES:
    cells = []
    for cid, _ in cond_show:
        sub = mm[mm["id"] == cid]
        c = sub[sub["augment"] == "none"][f"f1_{act}"].mean()
        a = sub[sub["augment"] == "all"][f"f1_{act}"].mean()
        cells.append(f"{c:.2f} / {a:.2f}")
    lines.append(f"{act.replace('_', ' ').title()} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TABLES / "tab_perclass.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: ablation
# ---------------------------------------------------------------------------
PRESET_ORDER = ["none", "noise_only", "time_only", "timestamp_only", "burst_only", "channel_only", "all_clean50", "all", "all_no_clean"]
PRESET_PRETTY = {
    "none": "No augmentation",
    "noise_only": "Noise only",
    "time_only": "Time only (iid+burst)",
    "timestamp_only": "Timestamp iid only",
    "burst_only": "Burst only",
    "channel_only": "Channel only",
    "all_clean50": "All, p=0.5",
    "all": "All, p=0.8",
    "all_no_clean": "All, p=1.0",
}
abl_rows = []
for preset in PRESET_ORDER:
    r = runs[(runs["model"] == "mamba1") & (runs["augment"] == preset)]
    if len(r) != 3:
        continue
    mm = metrics[(metrics["model"] == "mamba1") & (metrics["augment"] == preset)]
    prim = mm[(mm["family"] != "clean") & (mm["primary"].astype(bool))]
    fam = prim.groupby("family")["accuracy"].mean()
    abl_rows.append(dict(
        key=preset, preset=PRESET_PRETTY[preset], clean=mm[mm["family"] == "clean"]["accuracy"].mean(),
        gaussian=fam.get("gaussian_noise", np.nan), timestamp=fam.get("timestamp_dropout", np.nan),
        burst=fam.get("burst_dropout", np.nan), channel=fam.get("channel_dropout", np.nan),
        primary=prim["accuracy"].mean(), worst=prim.groupby("id")["accuracy"].mean().min(),
    ))
abl = pd.DataFrame(abl_rows)
if len(abl) >= 2:
    lines = [
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Training augmentation & Clean & Gaussian & Timestamp & Burst & Channel & Primary mean & Worst \\",
        r"\midrule",
    ]
    for _, r in abl.iterrows():
        lines.append(
            f"{r['preset']} & {pct(r['clean'])} & {pct(r['gaussian'])} & {pct(r['timestamp'])} & "
            f"{pct(r['burst'])} & {pct(r['channel'])} & {pct(r['primary'])} & {pct(r['worst'])} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tab_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: latency
# ---------------------------------------------------------------------------
lat_path = RESULTS / "latency_long.csv"
if lat_path.is_file():
    lat = pd.read_csv(lat_path)
    lat = lat[lat["model"].isin(MODELS)]
    # collapse duplicate rows per model/batch if rerun; take median value
    lat = lat.groupby(["model", "batch_size"], as_index=False).agg(
        params=("params", "first"), ms_per_batch=("ms_per_batch_median", "median"),
        ms_per_sample=("ms_per_sample_median", "median"),
    )
    lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Params & \multicolumn{2}{c}{Batch 1} & \multicolumn{2}{c}{Batch 64} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
        r" & & ms/batch & ms/window & ms/batch & ms/window \\",
        r"\midrule",
    ]
    for m in MODELS:
        a = lat[(lat["model"] == m) & (lat["batch_size"] == 1)]
        b = lat[(lat["model"] == m) & (lat["batch_size"] == 64)]
        if len(a) and len(b):
            lines.append(
                f"{PRETTY[m]} & {int(a['params'].iloc[0]):,} & {a['ms_per_batch'].iloc[0]:.2f} & {a['ms_per_sample'].iloc[0]:.2f} & "
                f"{b['ms_per_batch'].iloc[0]:.2f} & {b['ms_per_sample'].iloc[0]:.3f} \\\\"
            )
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tab_latency.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# Table: all conditions for Mamba-1
# ---------------------------------------------------------------------------
mm = metrics[metrics["model"] == "mamba1"]
if {"none", "all"}.issubset(set(mm["augment"])):
    lines = [
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Condition & Family & Clean-trained & Corruption-aware \\",
        r"\midrule",
    ]
    for spec in specs:
        sub = mm[mm["id"] == spec["id"]]
        c = sub[sub["augment"] == "none"]["accuracy"].mean()
        a = sub[sub["augment"] == "all"]["accuracy"].mean()
        label = spec["label"].replace("σ", "$\\sigma$").replace(">=", "$\\geq$")
        fam = spec["family"].replace("_", " ")
        lines.append(f"{label} & {fam} & {pct(c)} & {pct(a)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "tab_conditions.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---------------------------------------------------------------------------
# JSON of key numbers for the manuscript
# ---------------------------------------------------------------------------
numbers = {
    "clean_acc": {f"{m}_{aug}": dict(mean=float(rob_idx.loc[(m, aug), "clean_acc_mean"]), std=float(rob_idx.loc[(m, aug), "clean_acc_std"])) for m in MODELS for aug in ("none", "all")},
    "corr_mean": {f"{m}_{aug}": float(rob_idx.loc[(m, aug), "corr_acc_mean"]) for m in MODELS for aug in ("none", "all")},
    "corr_worst": {f"{m}_{aug}": float(rob_idx.loc[(m, aug), "corr_acc_worst"]) for m in MODELS for aug in ("none", "all")},
    "family": {f"{m}_{aug}": {fam: float(rob_idx.loc[(m, aug), ("structured_acc_mean" if fam == "structured" else f"{fam}_acc")]) for fam in ("gaussian", "timestamp", "burst", "channel", "structured")} for m in MODELS for aug in ("none", "all")},
    "primary_ci": ci_rows,
    "augmentation_gains": gain_rows,
    "ablation": abl.to_dict(orient="records") if len(abl) else [],
}
(ROOT / "paper" / "numbers.json").write_text(json.dumps(numbers, indent=2, default=float), encoding="utf-8")
print("tables written to", TABLES)
print("ablation rows:", len(abl))
