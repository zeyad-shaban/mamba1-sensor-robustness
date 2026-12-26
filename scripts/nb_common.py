"""Shared helpers for building analysis notebooks."""
from __future__ import annotations

import nbformat as nbf


def new_nb(title: str = ""):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


SETUP = r"""
import sys
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "mamba_har").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from mamba_har.data import ACTIVITY_NAMES, CHANNEL_NAMES, CHANNEL_PRETTY
from mamba_har.corruptions import corruption_conditions, make_condition_tests, augment_batch, AUGMENT_PRESETS
from mamba_har.analysis import (
    load_results, predictions_for_condition, bootstrap_accuracy_ci,
    bootstrap_difference_ci, robustness_table, family_curves, summarize_metrics,
)
from mamba_har.models import build_model, count_parameters, MODEL_NAMES
from mamba_har.training import TrainConfig

RESULTS = ROOT / "results"
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight"})
MODELS = ["mamba1", "gru", "tcn", "transformer"]
PRETTY = {"mamba1": "Mamba-1", "gru": "GRU", "tcn": "TCN", "transformer": "Transformer"}
COLORS = {"mamba1": "#6a3d9a", "gru": "#1f78b4", "tcn": "#33a02c", "transformer": "#e31a1c"}
""".strip()
