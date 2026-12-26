# Experimental protocol

This protocol was fixed before the multi-seed confirmatory runs. Any change
made after inspecting results is recorded in the change log at the bottom.

## 1. Research question

How robust is a vanilla Mamba-1 classifier to corrupted wearable-sensor
windows, and can corruption-aware input augmentation improve its robustness
without changing Mamba's internal architecture?

## 2. Data

- **Dataset:** UCI Human Activity Recognition Using Smartphones (Anguita et
  al., 2013), raw inertial signals only.
- **Windows:** 10,299 samples, 128 timesteps (~2.56 s at 50 Hz, 50% overlap),
  9 channels: tri-axial body acceleration (3), body angular velocity (3), and
  total acceleration (3). The 561-dimensional engineered feature files are
  **not** used.
- **Labels:** six activities: WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS,
  SITTING, STANDING, LAYING.
- **Source verification:** the raw data were downloaded from the Kaggle mirror
  `singhakash/human-activity-recognition-using-smart-phone` and compared
  byte-for-byte against the official UCI archive. All 28 real files (all
  `Inertial Signals`, labels, subject IDs, README, feature metadata) have
  identical SHA-256 hashes; the Kaggle mirror only omits `.DS_Store`. The
  `uciml/human-activity-recognition-with-smartphones` Kaggle dataset contains
  only the 561-feature CSVs and is therefore not suitable for this study.
- **Subject-independent splits:** Official test subjects
  `{2, 4, 9, 10, 12, 13, 18, 20, 24}` (2,947 windows) form the untouched test
  set. Three validation subjects `{7, 15, 28}` (1,018 windows) are carved out
  of the official training subjects for early stopping and model selection.
  The remaining 18 training subjects contribute 6,334 windows.
  No subject appears in more than one split.
- **Preprocessing:** per-channel mean and standard deviation computed over the
  6,334 training windows only; the same statistics standardize validation and
  test windows. No other filtering or feature engineering is applied.
- **Data-quality observations:** no missing values, no non-finite values; class
  and subject distributions are documented in `notebooks/01_eda.ipynb`.

## 3. Models

All models consume `(B, 128, 9)` standardized windows, use mean pooling over
time, dropout 0.1, and a linear classifier to six classes. No model sees
subject IDs.

| Model | Configuration | Params |
|---|---|---:|
| Mamba-1 (vanilla) | input Linear(9→48); 4 pre-norm Mamba blocks; `d_inner=96`, `d_state=8`, `d_conv=4`, `dt_rank=3`; RMSNorm; time mean; dropout; Linear(48→6). | 70,518 |
| GRU | 2 layers, hidden 96, dropout 0.1; time mean; dropout; Linear(96→6). | 87,270 |
| TCN | causal 1D conv stem (48 ch); 5 residual blocks with dilations 1,2,4,8,16, kernel 3, two convolutions per block, BatchNorm, GELU, dropout 0.1; time mean; Linear(48→6). Receptive field 125. | 71,334 |
| Transformer | Linear(9→48); learned positional embedding; 3 pre-norm encoder layers (`d_model=48`, 4 heads, FFN 96, GELU, dropout 0.1); LayerNorm; time mean; dropout; Linear(48→6). | 63,894 |

**Mamba-1 fidelity.** `mamba_har/mamba1.py` preserves the structure of the
original notebook (`SelectiveSSM`, `MambaBlock`, `MambaModel`, doubling scan)
and implements the Mamba-1 equations: low-rank `dt` projection with learnable
bias and softplus, shared projection for `Δ`, `B`, `C`, `A = -exp(A_log)` with
`A_log = log(1..N)`, zero-order-hold discretization, depthwise causal conv,
SiLU gating, pre-norm residual blocks, RMSNorm. The SSM state size is `N=8`
instead of the 16 used in large language models; this is a hyperparameter
chosen for compute feasibility on a T4 GPU and is fixed for all seeds and
Mamba conditions. No mask inputs, imputation modules, bidirectionality, or
Mamba-2 components are used. During training only, `torch.compile` is used to
speed up the reference scan; it does not change the architecture or the
mathematics. Latency is measured on the eager (uncompiled) models.

## 4. Training protocol

- Optimizer: AdamW, `lr=1e-3`, `weight_decay=1e-2`.
- Batch size 64 (train), 256 (evaluation).
- Linear warmup 3 epochs, cosine decay to 5% of the base LR, 80 epochs max.
- Gradient clipping 1.0, cross-entropy loss with no label smoothing.
- Early stopping: patience 15 epochs on validation macro-F1 (ties broken by
  validation cross-entropy). The best validation checkpoint is restored for
  test evaluation.
- Seeds `{0, 1, 2}` control parameter initialization, data order, and online
  augmentation randomness. The split, test corruptions, and test labels are
  identical across seeds and models.
- Same recipe for all architectures and both training regimes. No per-model
  test-set tuning was performed.

## 5. Corruption evaluation

Corruptions are applied to the standardized test tensor; missing entries are
filled with 0.0 (the training channel mean). Corrupted test tensors are
generated once per condition with a fixed seed (`20260000 + condition index`)
and shared across all runs (paired comparisons).

| Family | Definition | Severities |
|---|---|---|
| Gaussian noise | i.i.d. `N(0, σ²)` added to every value; σ in training-std units | 0.1, 0.25, 0.5, 1.0 |
| Timestamp dropout | each whole timestep (all 9 channels) dropped independently with prob. p | 0.1, 0.25, 0.5, 0.75 |
| Burst packet loss | contiguous bursts of 8 timesteps (0.16 s) on a randomly shifted circular grid; dropped fraction ≈ p | 0.1, 0.25, 0.5, 0.75 |
| Random channel dropout | complete loss of k channels for the whole window, chosen per window without replacement | k = 1,2,3,4,5 |
| Structured sensor-group dropout | zero a fixed anatomical group: body acc (3), body gyro (3), total acc (3), all accelerometer channels (6), all gyroscope channels (3) | fixed groups |

The **primary robustness average** is the unweighted mean over the 17
conditions belonging to the four primary families above. Structured
sensor-group dropout conditions are reported separately. Clean test accuracy
is always reported alongside corrupted accuracy; relative retention is
`mean primary corrupted accuracy / clean accuracy`.

Metrics: accuracy, macro-F1, per-class precision/recall/F1, NLL, confusion
matrices (derived from saved per-sample predictions), parameter count, eager
inference latency (CUDA events, median over 100 runs after 20 warmup runs, batch
sizes 1, 64 and 256), and bootstrap 95% confidence intervals from paired
resampling of test windows (2,000 resamples for single conditions; 1,000 for
the 17-condition average).

## 6. Corruption-aware training (proposed, architecture-agnostic)

Online augmentation of the input window before each training forward pass. For
each training sample independently:

1. with probability 0.2 the sample is left clean;
2. otherwise one family is drawn uniformly from
   {Gaussian noise, timestamp dropout, burst dropout, channel dropout} and
   applied with severity drawn uniformly within its training range.

| Family | Training severity range |
|---|---|
| Gaussian noise | σ ~ U(0.05, 1.0) |
| Timestamp dropout | p ~ U(0.05, 0.75) |
| Burst dropout | target rate ~ U(0.1, 0.75) (1–12 bursts of 8 steps) |
| Channel dropout | k ~ U{1,...,5} channels per window |

No architecture changes, no test-time corruption, no extra parameters. The
same `all` augmentation preset is applied to GRU, TCN and Transformer for the
augmented comparison condition.

## 7. Experimental conditions

- **Clean baselines:** 4 architectures × 3 seeds, `aug_preset="none"` (12 runs).
- **Augmented comparison:** 4 architectures × 3 seeds, `aug_preset="all"` (12 runs).
- **Augmentation ablations (Mamba-1 only):** presets `noise_only`,
  `time_only` (timestamp + burst), `timestamp_only`, `burst_only`,
  `channel_only`, `all_no_clean` (p_apply=1.0), `all_clean50` (p_apply=0.5),
  each × 3 seeds (21 runs).
- **Learning-rate sensitivity (exploratory):** clean-trained Mamba-1, seed 0,
  lr ∈ {5e-4, 2e-3, 3e-3} (3 runs).

## 8. Change log / deviations

- The first local prototype/attempt used `d_state=16`, 4 layers, 79,734
  parameters. On the available CPU it took ~11.4 min/epoch; on a Kaggle T4 the
  eager doubling scan took ~40 s/epoch (≈400 ms per training step). The
  confirmatory hardware is a Kaggle T4 x2 interactive session (GPU), and the
  state size was reduced to `d_state=8` (70,518 parameters, ≈3.3 s/epoch with
  `torch.compile` during training), before the confirmatory multi-seed runs.
  The seed-0 Mamba clean run called "probe" in the interactive Kaggle notebook
  uses the final configuration and is included as the seed-0 clean baseline;
  no test result was used to select hyperparameters or the model.
- The planned batch script kernels were abandoned because the GPU queue did
  not start; experiments were run in an interactive Kaggle notebook instead.
