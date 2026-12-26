# Kaggle interactive run notes

The GPU experiments for this study were run **interactively** in a Kaggle
Jupyter notebook, not via batch/script kernels or the "Save Version" queue.

- Notebook: `https://www.kaggle.com/code/zeyadcode/mamba-1-har-robustness-interactive-study/edit`
- Accelerator: GPU T4 x2 (operations use `cuda:0`, a single Tesla T4)
- Environment: Kaggle Python image, torch 2.11.0+cu130, CUDA available
- Attached private data: `zeyadcode/mamba-har-code` (contains `mamba_har/`
  package source and `har_splits.npz`)
- Working directory: `/kaggle/working/results`

All training/evaluation cells in that notebook call the same package functions
as the local notebooks (`mamba_har.training.run_training`). The Kaggle notebook
was used because the local 4-core CPU required about 11.4 minutes per epoch for
the 80K-parameter eager Mamba scan.

Results were exported by zipping `/kaggle/working/results` (excluding `.pt`
checkpoints) to `results_bundle.zip` and downloading it. The extracted files
live in `results/` in this repository.

The earlier script kernels `mamba-har-gpu-smoke`, `mamba-har-probe`,
`mamba-har-clean`, `mamba-har-aug`, `mamba-har-abl`, `mamba-har-lr` were
abandoned because the batch GPU queue did not start; they are not part of the
reported results.
