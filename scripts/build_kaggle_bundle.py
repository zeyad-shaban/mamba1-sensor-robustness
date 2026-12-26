"""Assemble the private Kaggle dataset bundle (package source + processed splits).

The bundle is attached to the interactive Kaggle notebook as
``zeyadcode/mamba-har-code``.  Upload with:

    kaggle datasets create -p kaggle_bundle            # first time
    kaggle datasets version -p kaggle_bundle -m "..."  # later updates
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ROOT / "kaggle_bundle"


def main() -> None:
    if (BUNDLE / "mamba_har").exists():
        shutil.rmtree(BUNDLE / "mamba_har")
    shutil.copytree(ROOT / "mamba_har", BUNDLE / "mamba_har", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(ROOT / "data/processed/har_splits.npz", BUNDLE / "har_splits.npz")
    (BUNDLE / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "Mamba HAR Code and Splits",
                "id": "zeyadcode/mamba-har-code",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("bundle ready at", BUNDLE)


if __name__ == "__main__":
    main()
