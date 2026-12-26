"""Build notebooks/08_reproducibility_checklist.ipynb."""

from pathlib import Path
import nbformat as nbf
from nb_common import new_nb, md, code, SETUP

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"

nb = new_nb("reproducibility")
C = []
C.append(md(r"""
# 08 — Reproducibility and Integrity Checklist

This notebook verifies the artifacts behind the paper claims: unit tests,
subject-independent split invariants, absence of engineered-feature usage,
expected run and condition counts, multiple seeds, and regeneration of the
LaTeX tables from `results/`.

## Provenance in one paragraph

Raw UCI HAR inertial signals were obtained from the Kaggle mirror
`singhakash/human-activity-recognition-using-smart-phone` and verified
byte-for-byte against the official UCI archive (28/28 real files identical;
only a macOS `.DS_Store` is absent from the mirror). Training used an
interactive Kaggle T4 x2 notebook (`zeyadcode/mamba-1-har-robustness-interactive-study`)
with the private dataset `zeyadcode/mamba-har-code`. Results were downloaded
as `results_bundle.zip` and extracted to `results/`. Seeds are 0, 1, 2.
"""))
C.append(code(SETUP))
C.append(md("## 1. Unit tests"))
C.append(code(r"""
import subprocess
proc = subprocess.run([sys.executable, "-m", "pytest", "tests/test_mamba1.py", "-q"], cwd=str(ROOT), capture_output=True, text=True)
print(proc.stdout[-1200:])
assert proc.returncode == 0, proc.stderr[-2000:]
"""))
C.append(md("## 2. Data and split invariants"))
C.append(code(r"""
from mamba_har.data import load_splits

s = load_splits(ROOT / "data/processed/har_splits.npz")
tr = set(np.unique(s["subject_train"]).tolist()); va = set(np.unique(s["subject_val"]).tolist()); te = set(np.unique(s["subject_test"]).tolist())
assert len(s["X_train"]) == 6334 and len(s["X_val"]) == 1018 and len(s["X_test"]) == 2947
assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
assert te == {2, 4, 9, 10, 12, 13, 18, 20, 24}
assert np.isfinite(s["X_train"]).all() and np.isfinite(s["X_val"]).all() and np.isfinite(s["X_test"]).all()
assert abs(float(s["X_train"].mean())) < 1e-3 and np.allclose(s["X_train"].std(axis=(0, 1)), 1, atol=2e-3)
print("train/val/test windows:", len(s["X_train"]), len(s["X_val"]), len(s["X_test"]))
print("subjects:", len(tr), len(va), len(te), "| disjoint: True")

# Ensure the package never reads the 561 engineered feature files (check executable code, not docstrings).
import ast
package_src = "\n".join((ROOT / "mamba_har" / f).read_text(encoding="utf-8") for f in ["data.py", "mamba1.py", "models.py", "corruptions.py", "training.py", "analysis.py"])
tree = ast.parse(package_src)
for node in ast.walk(tree):
    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:] or [ast.Pass()]
code_only = ast.unparse(tree)
assert "X_train.txt" not in code_only and "X_test.txt" not in code_only
print("engineered-feature files are not read by package code: True")

# Data provenance: all 28 real files in the Kaggle mirror match the official archive.
import hashlib
def manifest(root):
    root = Path(root)
    base = [p.parent for p in root.rglob("README.txt")][0]
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in base.rglob("*") if p.is_file()}
a = manifest(ROOT / "data/raw/kaggle_singhakash")
b = manifest(ROOT / "data/raw/official_uci/extracted/inner")
assert set(b) - set(a) == {".DS_Store"} and not (set(a) - set(b)) and all(a[k] == b[k] for k in a)
print("Kaggle raw mirror vs official UCI archive: 28/28 real files identical")
"""))
C.append(md("## 3. Expected runs, seeds and conditions"))
C.append(code(r"""
runs, metrics, latency = load_results(RESULTS, include_exploratory=True)
specs = corruption_conditions()
n_conditions = len(specs)
n_primary = sum(1 for x in specs if x["primary"] and x["family"] != "clean")
assert n_conditions == 23 and n_primary == 17

# Main 24 runs: 4 models x 2 regimes x 3 seeds
main = runs[runs["augment"].isin(["none", "all"]) & (~runs["run_id"].str.contains("_lr", na=False))]
assert len(main) == 24 and set(main["seed"]) == {0, 1, 2}
assert set(main["model"]) == {"mamba1", "gru", "tcn", "transformer"}
assert main.groupby(["model", "augment"]).size().eq(3).all()

# Ablations: 7 presets x 3 seeds (+ clean and all = 9 regimes total for Mamba-1)
abl_presets = ["noise_only", "time_only", "timestamp_only", "burst_only", "channel_only", "all_no_clean", "all_clean50"]
m = runs[(runs["model"] == "mamba1") & (~runs["run_id"].str.contains("_lr", na=False))]
for preset in abl_presets + ["none", "all"]:
    assert len(m[m["augment"] == preset]) == 3, f"missing/extra seeds for {preset}"
# LR sensitivity: 3 exploratory seed-0 runs
lr_runs = runs[runs["run_id"].str.contains("_lr", na=False)]
assert len(lr_runs) == 3, len(lr_runs)
print("runs per model/regime:")
print(main.groupby(["model", "augment"]).size())
print("ablation regimes:", sorted(m["augment"].unique()))
print("exploratory LR runs:", sorted(lr_runs["run_id"].tolist()))

# Every run has 23 conditions and a prediction file with matching shapes.
from mamba_har.analysis import load_predictions
for run_id in runs["run_id"]:
    conds, yt, pr = load_predictions(RESULTS, run_id)
    assert len(conds) == 23 and pr.shape == (23, 2947) and len(yt) == 2947, run_id
    assert set(conds) == {x["id"] for x in specs}, run_id
# Every run-condition appears exactly once in the long metrics table.
assert len(metrics) == len(runs) * 23, (len(metrics), len(runs) * 23)
print(f"{len(runs)} runs x 23 conditions = {len(metrics)} metric rows verified")
print("Latency file present:", (RESULTS / "latency_long.csv").is_file(), "| CPU latency present:", (RESULTS / "latency_cpu.csv").is_file())
"""))
C.append(md("## 4. Regenerate paper tables from results"))
C.append(code(r"""
proc = subprocess.run([sys.executable, "scripts/make_paper_tables.py"], cwd=str(ROOT), capture_output=True, text=True)
print(proc.stdout[-1000:])
assert proc.returncode == 0, proc.stderr[-2000:]
print("LaTeX tables:", sorted(p.name for p in (ROOT / "paper" / "tables").glob("*.tex")))
"""))
C.append(md(r"""
## 5. Artifact map

| Artifact | Location |
|---|---|
| Raw data (verified Kaggle mirror) | `data/raw/kaggle_singhakash/UCI HAR Dataset/` |
| Provenance and SHA-256 check | `data/raw/DATA_PROVENANCE.md` |
| Subject-independent splits | `data/processed/har_splits.npz` |
| Mamba-1 implementation and tests | `mamba_har/mamba1.py`, `tests/test_mamba1.py` |
| Baselines, data, corruptions, training | `mamba_har/models.py`, `data.py`, `corruptions.py`, `training.py` |
| Fixed protocol and change log | `docs/experimental_protocol.md` |
| Literature review and novelty statement | `docs/literature_review.md` |
| Kaggle interactive notebook notes | `docs/kaggle_interactive_notebook.md` |
| Per-run histories, predictions, metrics | `results/runs/`, `results/runs.csv`, `results/metrics_long.csv` |
| Latency (GPU and CPU) | `results/latency_long.csv`, `results/latency_cpu.csv` |
| Analysis notebooks | `notebooks/01_*.ipynb` … `notebooks/08_*.ipynb` |
| Paper source, figures, tables | `paper/main.tex`, `paper/figures/`, `paper/tables/`, `paper/references.bib` |
| Key numbers JSON | `paper/numbers.json` |

## 6. Things that are intentionally *not* claimed

- No claim that corruption-aware augmentation is novel; it is a simple,
  architecture-agnostic intervention tested rigorously.
- No claim that Mamba-1 is uniquely robust; after augmentation it is
  competitive with GRU/TCN, not dominant.
- No claim that the reported latency represents an optimized fused Mamba
  kernel; it measures our readable PyTorch implementation.
- No claim that synthetic corruptions cover all real sensor faults.
- No claim about subject-population uncertainty beyond the fixed 9-subject
  official test set; intervals resample test windows.
"""))
nb.cells = C
nbf.write(nb, NB_DIR / "08_reproducibility_checklist.ipynb")
print("wrote 08_reproducibility_checklist.ipynb")
