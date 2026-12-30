# Mamba-1 Robustness Against Sensor Corruption

This repository studies how vanilla Mamba-1 behaves on raw 9-channel,
128-timestep windows from the UCI Human Activity Recognition (HAR) dataset
when sensor data are corrupted, and whether training with corruption-aware
input augmentation improves robustness without changing the architecture.

Trained on clean data, Mamba-1 reaches 90.7% clean accuracy but only 67.6% on
the 17-condition corrupted average (worst condition 21.2%), the lowest of four
parameter-matched models. At 50–75% timestamp or burst loss, accuracy drops to
21–37% and F1 for all three dynamic classes falls to zero. Training the same
architecture with corruption-aware augmentation raises it to 92.1% clean and
88.4% corrupted accuracy (+20.8 points). The intervention also helps GRU, TCN
and Transformer. Some failures stay information-limited: removing all
total-acceleration channels leaves standing and laying nearly unrecognizable
even after augmentation.

- Paper: [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- Protocol: [`docs/experimental_protocol.md`](docs/experimental_protocol.md)
- Literature review: [`docs/literature_review.md`](docs/literature_review.md)
- Data provenance: [`data/raw/DATA_PROVENANCE.md`](data/raw/DATA_PROVENANCE.md)

## Repository layout

```
mamba_har/                 research package
  mamba1.py                vanilla Mamba-1 (SelectiveSSM, MambaBlock, MambaModel)
  models.py                parameter-matched GRU, TCN and Transformer baselines
  data.py                  raw UCI HAR loading and subject-independent splits
  corruptions.py           corruption operators and online augmentation
  training.py              training, evaluation, prediction artifacts, latency
  analysis.py              aggregation, bootstrap intervals, paired comparisons
notebooks/                 executed analysis notebooks (primary workspace)
  01_eda.ipynb
  02_mamba1_implementation.ipynb
  03_clean_baseline_training.ipynb
  04_corruption_evaluation.ipynb
  05_corruption_aware_training.ipynb
  06_architecture_comparison_and_cost.ipynb
  07_ablations_and_error_analysis.ipynb
  08_reproducibility_checklist.ipynb
paper/                     manuscript PDF and LaTeX source, figures, tables, references
results/                   per-run histories, predictions, metrics, latency tables
data/                      processed splits and provenance; raw data downloaded separately
docs/                      protocol, literature review, provenance, Kaggle notes
scripts/                   notebook builders, table generation, reproducibility helpers
tests/                     17 unit tests for Mamba-1, corruptions and the data splits
```

## Notebooks

The eight executed analysis notebooks are in [`notebooks/`](notebooks):

1. [`01_eda.ipynb`](notebooks/01_eda.ipynb): dataset, splits, signal examples, class balance
2. [`02_mamba1_implementation.ipynb`](notebooks/02_mamba1_implementation.ipynb): scan verification, gradients, causality, tests
3. [`03_clean_baseline_training.ipynb`](notebooks/03_clean_baseline_training.ipynb): clean Mamba-1 and baseline training
4. [`04_corruption_evaluation.ipynb`](notebooks/04_corruption_evaluation.ipynb): clean-trained robustness
5. [`05_corruption_aware_training.ipynb`](notebooks/05_corruption_aware_training.ipynb): main augmentation results
6. [`06_architecture_comparison_and_cost.ipynb`](notebooks/06_architecture_comparison_and_cost.ipynb): architecture comparison and latency
7. [`07_ablations_and_error_analysis.ipynb`](notebooks/07_ablations_and_error_analysis.ipynb): ablations and error analysis
8. [`08_reproducibility_checklist.ipynb`](notebooks/08_reproducibility_checklist.ipynb): reproducibility checks and provenance

Two Kaggle notebooks cover the Mamba-1 HAR implementation and training: the
[initial attempt](https://www.kaggle.com/code/zeyadcode/mambahar-initial-attempt)
and the [cleaned-up version](https://www.kaggle.com/code/zeyadcode/mamba-1-har-robustness-interactive-study)
used for the reported GPU runs. See
[`docs/kaggle_interactive_notebook.md`](docs/kaggle_interactive_notebook.md) for details.

## Data

The raw UCI HAR inertial signals (10,299 windows; 128 timesteps × 9 channels)
come from the Kaggle mirror
`singhakash/human-activity-recognition-using-smart-phone`. The dataset linked
in the original project brief, `uciml/human-activity-recognition-with-smartphones`,
contains only the 561 engineered features and not the raw inertial signals.
We checked the mirror byte-for-byte against the official UCI archive: all 28
real files have matching SHA-256 hashes, and only a macOS `.DS_Store` is absent
from the mirror. The 561-feature files are never read. Details are in
[`data/raw/DATA_PROVENANCE.md`](data/raw/DATA_PROVENANCE.md).

Raw files are not committed to this repository. To download them:

```bash
kaggle datasets download -d singhakash/human-activity-recognition-using-smart-phone \
  -p data/raw/kaggle_singhakash --unzip
```

The processed, standardized splits in `data/processed/har_splits.npz` are
included so that tests and most analysis notebooks run without the raw data.
Notebook 01 and the provenance check in notebook 08 also use the raw files.

**Subject-independent split.** The official test subjects
`{2,4,9,10,12,13,18,20,24}` (2,947 windows) are held out. Three validation
subjects `{7,15,28}` (1,018 windows) are taken from the official training
subjects, and the remaining 18 subjects form the training set (6,334 windows).
Standardization statistics are computed on training subjects only.

## Quick start

```bash
python -m pip install -r requirements.txt
# optional: download raw data as shown above
python scripts/prepare_data.py        # rebuild data/processed/har_splits.npz
python -m pytest tests -q             # 17 tests
python scripts/build_all_notebooks.py # rebuild and execute notebooks 01-08
python scripts/make_paper_tables.py   # LaTeX tables + paper/numbers.json
```

Local CPU is enough for EDA, unit tests and the analysis notebooks. The main
GPU runs were done in an interactive Kaggle notebook with a T4; the local
4-core CPU needed about 11.4 minutes per epoch for the eager 80K-parameter
Mamba scan. See
[`docs/kaggle_interactive_notebook.md`](docs/kaggle_interactive_notebook.md).

## Models and training

| Model | Configuration | Params |
|---|---|---:|
| Mamba-1 | `d_model=48`, `d_inner=96`, `d_state=8`, 4 pre-norm Mamba blocks, `d_conv=4`, `dt_rank=3`, mean pool, dropout 0.1 | 70,518 |
| GRU | 2 layers, hidden 96, mean pool, dropout 0.1 | 87,270 |
| TCN | 48 channels, 5 residual causal-conv blocks, dilations 1–16, kernel 3, mean pool, dropout 0.1 | 71,334 |
| Transformer | `d_model=48`, 4 heads, 3 pre-norm layers, FFN 96, mean pool, dropout 0.1 | 63,894 |

All models use AdamW (`lr=1e-3`, `weight_decay=1e-2`), batch 64, 3 warmup
epochs, cosine decay, gradient clip 1.0, at most 80 epochs, and early stopping
(patience 15) on validation macro-F1. Seeds are 0, 1 and 2. `torch.compile`
speeds up Mamba training only; latency is measured on eager models.

## Key results

Tables are in [`paper/tables/`](paper/tables), figures in
[`paper/figures/`](paper/figures), and the numbers behind the text in
[`paper/numbers.json`](paper/numbers.json). Values below are means over three
seeds.

- Clean-trained Mamba-1: 90.7% clean accuracy, 67.6% on the 17-condition
  corrupted average, 21.2% on the worst primary condition.
- Corruption-aware Mamba-1 (input augmentation only): 92.1% clean, 88.4%
  corrupted, 71.7% worst condition (+20.8 points paired).
- Clean-trained baselines (clean/corrupted): TCN 92.1/73.3, GRU 90.1/72.5,
  Transformer 89.4/69.2.
- Corruption-aware baselines (clean/corrupted): GRU 92.0/87.9, TCN 91.8/86.8,
  Transformer 89.5/83.9.
- At 75% timestamp dropout, Mamba-1 rises from 21.2% to 86.0% and every class
  F1 exceeds 0.8. When all total-acceleration channels are removed, accuracy
  moves only from 58.0% to 62.8%, and STANDING/LAYING F1 stay below 0.1.
- Ablations (Mamba-1, three seeds): timestamp-only augmentation recovers
  temporal robustness (timestamp 91.2%, burst 87.8%, primary mean 82.2%) but
  not channel dropout; channel-only recovers channel dropout (83.0%) but not
  temporal loss; noise-only leaves the primary mean almost unchanged (68.0%
  vs. 67.6%) despite Gaussian accuracy rising to 90.9%. The full mixture is
  best overall (88.4%).
- Exploratory learning-rate checks (seed 0, clean Mamba-1, lr 5e-4 to 3e-3)
  give 66.2–76.5% corrupted accuracy, well below the augmented 88.4%.
- Eager GPU latency (T4, batch 64): Mamba-1 0.449 ms/window, GRU 0.021, TCN
  0.034, Transformer 0.052. This measures our readable PyTorch scan, not a
  fused CUDA kernel.

## Scope and caveats

- The study uses one dataset (UCI HAR) and one official 9-subject test set.
  Bootstrap intervals resample test windows, not subjects.
- Corruptions are synthetic: Gaussian noise, i.i.d. and burst zero-fill on the
  standardized scale, random channel removal and structured group removal.
- The models are small (64K–87K parameters) and trained from scratch with one
  shared recipe.
- Latency uses a readable PyTorch doubling-scan Mamba, not a fused CUDA kernel.
- The augmentation preset was fixed in advance and not exhaustively tuned.
- After augmentation, Mamba-1 is competitive with GRU and TCN, not uniquely
  robust. Corruption-aware augmentation itself is an existing idea; the
  contribution here is the controlled evaluation of vanilla Mamba-1.

## Environment used

- Local analysis: Windows, Python 3.13, torch 2.16.0+cpu, numpy, pandas,
  scikit-learn, matplotlib, seaborn, nbclient, pytest.
- GPU training: Kaggle interactive notebook, T4 x2, torch 2.11.0+cu130,
  CUDA 13.0, Python 3.13.
