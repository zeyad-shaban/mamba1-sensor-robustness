"""Rebuild and execute all analysis notebooks from the saved results.

Usage:  python scripts/build_all_notebooks.py
Requires: data/processed/har_splits.npz, results/ (downloaded from the Kaggle
interactive run), and the packages in requirements.txt.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

NOTEBOOKS = [
    ("build_eda_notebook.py", "01_eda.ipynb"),
    ("build_mamba_notebook.py", "02_mamba1_implementation.ipynb"),
    ("build_training_notebooks.py", "03_clean_baseline_training.ipynb"),
    ("build_corruption_notebook.py", "04_corruption_evaluation.ipynb"),
    ("build_augmentation_notebook.py", "05_corruption_aware_training.ipynb"),
    ("build_comparison_notebook.py", "06_architecture_comparison_and_cost.ipynb"),
    ("build_ablations_notebook.py", "07_ablations_and_error_analysis.ipynb"),
    ("build_repro_notebook.py", "08_reproducibility_checklist.ipynb"),
]


def main() -> None:
    for builder, name in NOTEBOOKS:
        print("building", name)
        subprocess.run([sys.executable, str(ROOT / "scripts" / builder)], check=True, cwd=str(ROOT))
        print("executing", name)
        subprocess.run(
            [
                sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                str(ROOT / "notebooks" / name), "--ExecutePreprocessor.timeout=600",
            ],
            check=True, cwd=str(ROOT),
        )
    print("all notebooks rebuilt and executed")


if __name__ == "__main__":
    main()
