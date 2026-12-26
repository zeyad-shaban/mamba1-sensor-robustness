"""Rebuild data/processed/har_splits.npz from the verified raw UCI HAR files."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mamba_har.data import (  # noqa: E402
    OFFICIAL_TEST_SUBJECTS,
    VAL_SUBJECTS,
    class_distribution,
    prepare_splits,
)


def main() -> None:
    out = ROOT / "data" / "processed" / "har_splits.npz"
    arrays = prepare_splits(ROOT / "data/raw/kaggle_singhakash/UCI HAR Dataset", out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print({k: arrays[k].shape for k in ("X_train", "X_val", "X_test")})
    print("validation subjects:", VAL_SUBJECTS)
    print("test subjects:", OFFICIAL_TEST_SUBJECTS)
    print("validation classes:", class_distribution(arrays["y_val"]))
    print("test classes:", class_distribution(arrays["y_test"]))


if __name__ == "__main__":
    main()
