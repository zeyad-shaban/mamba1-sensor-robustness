# Raw data provenance

## What was used

- **Dataset:** UCI Machine Learning Repository, *Human Activity Recognition
  Using Smartphones* (ID 240), DOI `10.24432/C54S4K`.
- **Files used:** the raw `Inertial Signals` files for train and test (9 channels
  × 128 timesteps), plus `y_*.txt`, `subject_*.txt`, `activity_labels.txt`,
  `README.txt`. The engineered feature files `X_train.txt` / `X_test.txt` are
  never read by the project code.
- **Kaggle mirror used for convenience:**
  `singhakash/human-activity-recognition-using-smart-phone`
  (downloaded with `kaggle datasets download -d singhakash/human-activity-recognition-using-smart-phone`).
  The dataset linked in the project brief
  (`uciml/human-activity-recognition-with-smartphones`) contains only the
  561-feature CSVs and no raw inertial signals, so it could not satisfy the
  "raw 9 channels × 128 timesteps" requirement.

## Integrity verification against the official UCI archive

Official archive downloaded from
`https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip`
(wrapper containing `UCI HAR Dataset.zip`).

- Official wrapper size: 61,005,872 bytes
- Official wrapper SHA-256:
  `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`
- Extracted real files: 29 (including a macOS `.DS_Store`)
- Kaggle mirror files: 28 (the same 28 real files; `.DS_Store` omitted)
- SHA-256 mismatches between the 28 common files: **0**
- Missing from Kaggle relative to official: `.DS_Store` only
- Extra in Kaggle: none
- Example `README.txt` SHA-256 (both copies):
  `eaee53f45825f349681a1a1b92a997a0082648f9b5bf93ddb3290caeede4b3a8`

The verification was performed with:

```python
def files(root):
    root = Path(root)
    base = [p.parent for p in root.rglob("README.txt")][0]
    return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in base.rglob("*") if p.is_file()}

a = files("data/raw/kaggle_singhakash")
b = files("data/raw/official_uci/extracted/inner")
assert set(b) - set(a) == {".DS_Store"}
assert not (set(a) - set(b))
assert all(a[k] == b[k] for k in a)
```

## Local paths

- Kaggle raw mirror (used by `mamba_har.data.default_raw_root()`):
  `data/raw/kaggle_singhakash/UCI HAR Dataset/`
- Official archive downloaded for verification only:
  `data/raw/official_uci/UCI_HAR_public.zip`
- Processed, subject-independent splits (standardized using training subjects
  only): `data/processed/har_splits.npz`
