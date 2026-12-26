# Literature review and novelty positioning

*Scope.* This review positions the present study. Citation metadata were
checked against arXiv, journal pages or DOI records where possible; uncertain
venue details are omitted rather than guessed.

## 1. Human activity recognition from wearable inertial sensors

The UCI HAR benchmark was introduced by Anguita et al. (2013) and contains
waist-mounted accelerometer and gyroscope recordings from 30 volunteers
performing six activities. It provides 50 Hz sampling, 2.56 s windows with 50%
overlap, and an official subject-disjoint train/test split. The release
includes both raw 128-timestep signals and 561 hand-engineered features. Deep
models can operate on the raw windows, which avoids feature-engineering
leakage and allows end-to-end robustness tests.

Deep architectures for wearable HAR are commonly grouped into recurrent,
convolutional, and attention-based families. Chung et al. (2014) evaluated
GRUs and LSTMs on sequence modelling; Bai et al. (2018) showed that causal
temporal convolutional networks (TCNs) are a strong generic sequence baseline;
Vaswani et al. (2017) introduced the Transformer. For sensor HAR specifically,
Lara & Labrador (2013) and Chen et al. (2021) survey the field and identify
missing data, sensor noise, placement variation, and limited labelled data as
recurring deployment challenges.

## 2. Mamba and state-space models for time series and HAR

Structured state-space models (S4; Gu et al., 2022) provide linear-time
sequence modelling. Mamba-1 (Gu & Dao, 2023) made the SSM parameters
input-dependent via a selective scan, and Mamba-2 (Dao & Gu, 2024) connected
selective SSMs to structured attention. Mamba-1 is the architecture studied
here because it is the model family in the project's starting notebook and
because its simple recurrence makes corruption effects easier to interpret.

Mamba has been applied to several time-series tasks:

- **TSCMamba** (Ahamed & Cheng, 2024) uses multi-view Mamba components for
  multivariate time-series classification (UEA benchmarks); it is an
  architecture contribution, not a corruption study.
- **MambaSL** (Jung & Kim, ICLR 2026) re-evaluates single-layer Mamba designs and
  20 baselines across all 30 UEA datasets, arguing for more reproducible TSC
  benchmarking. It is relevant to our clean-baseline protocol but does not
  evaluate sensor corruptions.
- **HARMamba** (Li et al., *IEEE Internet of Things Journal*, 2025) combines
  bidirectional selective SSMs, patching and hardware-aware design for wearable
  HAR and reports 97.01% F1 on UCI HAR. Its modifications differ from vanilla
  Mamba-1 and robustness to synthetic corruption is not the focus.
- **MASCIT** (Jung et al., APIEMS 2026) is a mask-aware state-space classifier
  for naturally irregular time series; it uses observation masks and gated
  temporal aggregation. **MCSTN** (Fan et al., arXiv 2026) adds a
  missingness-conditioned spatio-temporal encoder with a selective SSM branch,
  a structured imperfection generator, and teacher-student consistency for
  low-quality HAR. These concurrent works show that Mamba-style models are being
  adapted for missing data, but they change the model architecture and do not
  isolate what a vanilla Mamba-1 does under sensor corruption.
- **GRAM-MAMBA** (Yang et al., arXiv 2025) uses Mamba for wireless HAR and
  low-rank adaptation for missing modalities; it targets multimodal fusion and
  cross-modal alignment rather than single-window corruption robustness.

## 3. Robustness of HAR models to corrupted sensor data

The image-corruption literature established standardised corruption benchmarks
and showed that accuracy under clean conditions is a poor proxy for robustness
(Hendrycks & Dietterich, 2019). Analogous benchmarks for wearable HAR are less
standardised.

- **Centaur** (Xaviar et al., *IEEE Sensors Journal*, 2024) trains a
  convolutional denoising autoencoder plus attention fusion with a stochastic
  corruption scheme, and reports large gains under consecutive missing data and
  noise compared with robust fusion baselines. Its architecture includes
  explicit denoising and fusion modules; our study deliberately keeps the
  classifier architecture fixed and varies only the input distribution during
  training.
- **MHNN** (Liu et al., arXiv 2024) uses wavelet decomposition and heterogeneous
  feature extractors and reports robustness to missing values and noise. It is
  a multi-scale architecture contribution.
- **Saha et al.** (arXiv 2025) simulate missing sensor values on UCI HAR and
  compare KNN/PCA imputation for an LSTM classifier. They focus on imputation
  pipelines rather than end-to-end corruption-aware training.
- **Liu et al.** (PerFail workshop, 2025) report a negative result: timestamp
  jitter and random point dropout degrade static HAR models, and continuous-time
  models do not automatically solve the problem. This motivates testing both
  i.i.d. and bursty missingness rather than assuming one missingness pattern
  represents all.
- **MCSTN** (2026) and **Centaur** (2024) both use corruption-aware training.
  Augmentation with corrupted inputs is therefore not novel by itself; our
  question is whether it transfers across architectures and which corruption
  families it actually helps.

## 4. Data augmentation for time-series classification

Wen et al. (IJCAI 2021) and Iwana & Uchida (2021) survey time-series
augmentation but cover classification mainly on UCR/UEA-style datasets, with
limited treatment of sensor packet loss or complete channel failure. Um et al.
(2017) showed that simple wearable-sensor augmentations (jittering, scaling,
rotation, permutation) improve CNN Parkinson's monitoring. AugMix (Hendrycks et
al., 2020) demonstrated that input-space augmentation can improve corruption
robustness without architecture changes in vision. Our augmentation is a
domain-specific analogue: additive Gaussian noise, timestamp dropout, burst
dropout, and whole-channel dropout, sampled online per training window.

## 5. Gap and contribution

Existing work leaves three gaps that this study addresses together:

1. **Architecture-specific robustness of vanilla Mamba-1 is not isolated.**
   HARMamba, MASCIT and MCSTN modify the architecture (bidirectional scans,
   masks, gating, fusion, teacher-student training); they cannot tell us how a
   plain Mamba-1 classifier behaves when its input is corrupted.
2. **Corruption families are usually studied separately.** Gaussian noise,
   i.i.d. timestamp loss, burst packet loss, and complete channel dropout have
   different physical causes and different effects on a state-space recurrence;
   a common evaluation grid enables paired comparisons.
3. **Augmentation benefits are rarely ablated across architectures and
   corruption families.** We test whether the same input-only augmentation
   helps GRU, TCN and Transformer baselines, and which augmentation components
   drive any gain for Mamba-1.

**Novelty statement.** Mamba, raw-UCI-HAR classification, corruption-aware
training and missing-sensor HAR all predate this work. What is new here is a
controlled study of *vanilla Mamba-1* under a multi-family sensor-corruption
grid, with subject-independent splits, paired test corruptions, multiple seeds,
matched baseline architectures, component ablations and uncertainty intervals.
To our knowledge, this specific combination has not been reported for Mamba-1
on raw UCI HAR.

## References

- Ahamed, M. A., & Cheng, Q. (2024). TSCMamba: Mamba Meets Multi-View Learning
  for Time Series Classification. arXiv:2406.04419.
- Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013). A
  Public Domain Dataset for Human Activity Recognition Using Smartphones.
  *ESANN 2013*.
- Bai, S., Kolter, J. Z., & Koltun, V. (2018). An Empirical Evaluation of
  Generic Convolutional and Recurrent Networks for Sequence Modeling.
  arXiv:1803.01271.
- Chen, K., Zhang, D., Yao, L., Guo, B., Yu, Z., & Liu, Y. (2021). Deep
  Learning for Sensor-Based Human Activity Recognition: Overview, Challenges,
  and Opportunities. *ACM Computing Surveys*, 54(4), 77.
- Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical Evaluation
  of Gated Recurrent Neural Networks on Sequence Modeling. arXiv:1412.3555.
- Dao, T., & Gu, A. (2024). Transformers are SSMs: Generalized Models and
  Efficient Algorithms Through Structured State Space Duality. *ICML 2024*.
- Fan, J., Jindal, A., & Atapour-Abarghouei, A. (2026). Missingness-Conditioned
  Spatio-Temporal Fusion for Human Activity Recognition from Low-Quality
  Wearable Sensor Data. arXiv:2605.00913.
- Gu, A., & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective
  State Spaces. arXiv:2312.00752.
- Gu, A., Goel, K., & Ré, C. (2022). Efficiently Modeling Long Sequences with
  Structured State Spaces. *ICLR 2022*.
- Hendrycks, D., & Dietterich, T. (2019). Benchmarking Neural Network
  Robustness to Common Corruptions and Perturbations. *ICLR 2019*.
- Hendrycks, D., Mu, N., Cubuk, E. D., Zoph, B., Gilmer, J., & Lakshminarayanan,
  B. (2020). AugMix: A Simple Data Processing Method to Improve Robustness and
  Uncertainty. *ICLR 2020*.
- Iwana, B. K., & Uchida, S. (2021). An empirical survey of data augmentation
  for time series classification with neural networks. *PLOS ONE*, 16(7),
  e0254841.
- Jung, Y.-M., & Kim, L. (2026). MambaSL: Exploring Single-Layer Mamba for Time
  Series Classification. *ICLR 2026* (accepted); arXiv:2604.15174.
- Jung, Y.-M., Kim, H.-G., & Park, J. (2026). MASCIT: A Mask-Aware State Space
  Classifier for Naturally Irregular Time Series. *APIEMS 2026* (accepted);
  arXiv:2609.34409.
- Lara, O. D., & Labrador, M. A. (2013). A Survey on Human Activity Recognition
  using Wearable Sensors. *IEEE Communications Surveys & Tutorials*, 15(3),
  1192–1209.
- Li, S., Zhu, T., Duan, F., Chen, L., Ning, H., Nugent, C., & Wan, Y. (2025).
  HARMamba: Efficient and Lightweight Wearable Sensor Human Activity Recognition
  Based on Bidirectional Mamba. *IEEE Internet of Things Journal*, 12(3),
  2373–2384.
- Liu, M., Geißler, D., Bian, S., Zhou, B., & Lukowicz, P. (2025). Assessing the
  Impact of Sampling Irregularity in Time Series Data: Human Activity
  Recognition As A Case Study. *PerFail Workshop 2025*; arXiv:2501.15330.
- Liu, M., Xiang, D., Cheng, X., Liu, X., Zhang, D., Chen, S., & Jensen, C. S.
  (2024). Disentangling Imperfect: A Wavelet-Infused Multilevel Heterogeneous
  Network for Human Activity Recognition in Flawed Wearable Sensor Data.
  arXiv:2402.09434.
- Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human
  Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C54S4K
- Saha, D., Malik, P., & Saha, A. (2025). Activity and Subject Detection for
  UCI HAR Dataset with & without missing Sensor Data. arXiv:2505.06730.
- Um, T. T., Pfister, F. M. J., Pichler, D., Endo, S., Lang, M., Hirche, S.,
  Fietzek, U., & Kulić, D. (2017). Data Augmentation of Wearable Sensor Data for
  Parkinson's Disease Monitoring using Convolutional Neural Networks.
  *ICMI 2017*, 216–220.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N.,
  Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need.
  *NeurIPS 2017*.
- Wen, Q., Sun, L., Yang, F., Song, X., Gao, J., Wang, W., & Jin, R. (2021).
  Time Series Data Augmentation for Deep Learning: A Survey. *IJCAI 2021*.
- Xaviar, S., Yang, X., & Ardakanian, O. (2024). Centaur: Robust Multimodal
  Fusion for Human Activity Recognition. *IEEE Sensors Journal*, 24(11),
  18578–18591. (Preprint arXiv:2303.04636.)
- Yang, W., Zhou, X., Guan, J., Du, H., Bai, T., et al. (2025). GRAM-MAMBA:
  Holistic Feature Alignment for Wireless Perception with Adaptive Low-Rank
  Compensation. arXiv:2507.13803.
