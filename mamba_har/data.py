"""UCI HAR raw inertial-signal loading and subject-independent splitting.

Data source
-----------
Raw 9-channel windows (128 timesteps each) from the UCI "Human Activity
Recognition Using Smartphones" dataset.  The local copy was obtained from the
Kaggle mirror ``singhakash/human-activity-recognition-using-smart-phone`` and
verified byte-for-byte against the official UCI archive (all 28 real files
match; see ``data/raw/DATA_PROVENANCE.md``).

Only the raw ``Inertial Signals`` files are read here.  ``X_train.txt`` /
``X_test.txt`` (the 561 engineered features) are never used.

Channels (fixed order):
    body_acc_x, body_acc_y, body_acc_z,
    body_gyro_x, body_gyro_y, body_gyro_z,
    total_acc_x, total_acc_y, total_acc_z

Each channel file has shape (N, 128); rows are 2.56 s windows at 50 Hz with
50% overlap.  Labels 1..6 are converted to 0..5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

CHANNEL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]

CHANNEL_PRETTY = [
    "Body acc. x",
    "Body acc. y",
    "Body acc. z",
    "Body gyro. x",
    "Body gyro. y",
    "Body gyro. z",
    "Total acc. x",
    "Total acc. y",
    "Total acc. z",
]

ACTIVITY_NAMES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

N_CHANNELS = 9
N_CLASSES = 6
SEQ_LEN = 128
SAMPLE_RATE_HZ = 50.0
WINDOW_SECONDS = 2.56

# Fixed, subject-independent validation split carved out of the *official
# training subjects only*.  Chosen before any model training; all six classes
# are represented.  The official test subjects are never used for tuning.
VAL_SUBJECTS = (7, 15, 28)

# Official UCI test subjects, recorded here for documentation / assertions.
OFFICIAL_TEST_SUBJECTS = (2, 4, 9, 10, 12, 13, 18, 20, 24)
OFFICIAL_TRAIN_SUBJECTS = (
    1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30,
)

CHANNEL_GROUPS: dict[str, list[int]] = {
    "body_acc": [0, 1, 2],
    "body_gyro": [3, 4, 5],
    "total_acc": [6, 7, 8],
    "accelerometer_all": [0, 1, 2, 6, 7, 8],
    "gyroscope_all": [3, 4, 5],
}


def default_raw_root() -> Path:
    """Locate the extracted raw UCI HAR folder in the usual places."""
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "data" / "raw" / "kaggle_singhakash" / "UCI HAR Dataset",
        Path("/kaggle/input/human-activity-recognition-using-smart-phone/UCI HAR Dataset"),
        Path("/kaggle/input/uci-har-raw/UCI HAR Dataset"),
        Path.cwd() / "data" / "raw" / "kaggle_singhakash" / "UCI HAR Dataset",
    ]
    for c in candidates:
        if (c / "train" / "Inertial Signals").is_dir():
            return c
    raise FileNotFoundError(
        "Raw UCI HAR directory not found. Expected one of: "
        + ", ".join(str(c) for c in candidates)
    )


def _find_uci_root(root: str | Path) -> Path:
    root = Path(root)
    if (root / "train" / "Inertial Signals").is_dir():
        return root
    # Search one/two levels down (Kaggle mirrors sometimes add a wrapper dir).
    for pattern in ("*/train/Inertial Signals", "*/*/train/Inertial Signals"):
        hits = sorted(root.glob(pattern))
        if hits:
            return hits[0].parent.parent
    raise FileNotFoundError(f"Could not find UCI HAR train/Inertial Signals under {root}")


def _load_split(split_dir: Path, split: str) -> dict[str, np.ndarray]:
    sig_dir = split_dir / "Inertial Signals"
    channels = []
    for name in CHANNEL_NAMES:
        arr = np.loadtxt(sig_dir / f"{name}_{split}.txt", dtype=np.float32)
        channels.append(arr)
    # (C, N, L) -> (N, L, C)
    X = np.stack(channels, axis=0).transpose(1, 2, 0).astype(np.float32)
    y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64) - 1
    subject = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64)
    if X.shape[1:] != (SEQ_LEN, N_CHANNELS):
        raise ValueError(f"unexpected {split} shape {X.shape}")
    if not (len(X) == len(y) == len(subject)):
        raise ValueError(f"{split}: X/y/subject length mismatch")
    return {"X": X, "y": y, "subject": subject}


def load_raw_dataset(root: str | Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Load raw windows and labels without any preprocessing.

    Returns a dict with ``train`` and ``test`` entries.  Shapes:
    X (N, 128, 9) float32 in raw sensor units; y (N,) int64 in 0..5;
    subject (N,) int64.
    """
    base_dir = _find_uci_root(root if root is not None else default_raw_root())
    raw = {
        "train": _load_split(base_dir / "train", "train"),
        "test": _load_split(base_dir / "test", "test"),
    }

    assert tuple(sorted(np.unique(raw["test"]["subject"]).tolist())) == OFFICIAL_TEST_SUBJECTS
    assert tuple(sorted(np.unique(raw["train"]["subject"]).tolist())) == OFFICIAL_TRAIN_SUBJECTS
    assert set(OFFICIAL_TEST_SUBJECTS).isdisjoint(set(OFFICIAL_TRAIN_SUBJECTS))
    assert set(VAL_SUBJECTS).issubset(set(OFFICIAL_TRAIN_SUBJECTS))

    for split in ("train", "test"):
        X = raw[split]["X"]
        if not np.isfinite(X).all():
            raise ValueError(f"non-finite raw values in {split}")
    return raw


def prepare_splits(
    root: str | Path | None = None,
    out_path: str | Path = "data/processed/har_splits.npz",
    val_subjects: tuple[int, ...] = VAL_SUBJECTS,
) -> dict[str, Any]:
    """Create standardized train/val/test arrays with subject-independent splits.

    Standardization statistics (per channel, over all timesteps) are computed
    *only* on the training-subject split.  Validation and test arrays are
    standardized with those same statistics.  No test data is used anywhere in
    this function except the final transform.
    """
    raw = load_raw_dataset(root)
    tr_all, te = raw["train"], raw["test"]

    val_mask = np.isin(tr_all["subject"], val_subjects)
    train_mask = ~val_mask
    assert not set(tr_all["subject"][train_mask]).intersection(set(tr_all["subject"][val_mask]))

    X_train_raw = tr_all["X"][train_mask]
    # Per-channel scalar statistics over N and L of the training subjects only.
    mean = X_train_raw.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = X_train_raw.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)

    def z(arr: np.ndarray) -> np.ndarray:
        return ((arr - mean[None, None, :]) / std[None, None, :]).astype(np.float32)

    arrays = {
        "X_train": z(X_train_raw),
        "y_train": tr_all["y"][train_mask].astype(np.int64),
        "subject_train": tr_all["subject"][train_mask].astype(np.int64),
        "X_val": z(tr_all["X"][val_mask]),
        "y_val": tr_all["y"][val_mask].astype(np.int64),
        "subject_val": tr_all["subject"][val_mask].astype(np.int64),
        "X_test": z(te["X"]),
        "y_test": te["y"].astype(np.int64),
        "subject_test": te["subject"].astype(np.int64),
        "mean": mean,
        "std": std,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    return arrays


def load_splits(path: str | Path = "data/processed/har_splits.npz") -> dict[str, np.ndarray]:
    """Load the standardized splits produced by :func:`prepare_splits`."""
    path = Path(path)
    if not path.is_file():
        # Kaggle bundle fallback.
        alt = Path("/kaggle/input/mamba-har-code/har_splits.npz")
        if alt.is_file():
            path = alt
        else:
            raise FileNotFoundError(f"Processed splits not found at {path}")
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def class_distribution(y: np.ndarray) -> dict[str, int]:
    counts = np.bincount(y, minlength=N_CLASSES)
    return {name: int(c) for name, c in zip(ACTIVITY_NAMES, counts)}
