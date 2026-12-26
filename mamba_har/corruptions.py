"""Synthetic sensor-corruption operators and the corruption-aware augmentation.

All arrays are standardized tensors of shape (N, L=128, C=9).  A missing
measurement is encoded as 0.0 on the standardized scale (i.e. the training
channel mean), which is also exactly what the online augmentation does.

Corruption families
-------------------
* ``gaussian_noise``: additive i.i.d. Gaussian noise, sigma in units of the
  training channel std (inputs are standardized, so sigma=1 is one std).
* ``timestamp_dropout``: i.i.d. whole-timestep packet loss at rate p; all 9
  channels of a dropped timestep are set to 0.
* ``burst_dropout``: contiguous whole-timestep bursts of length 8 (0.16 s at
  50 Hz); bursts are placed on a randomly shifted circular grid so the dropped
  fraction is exactly n_bursts * 8 / 128.
* ``channel_dropout``: complete loss of k sensor channels for the whole window
  (k chosen uniformly without replacement per window for random conditions, or
  a fixed sensor group for structured conditions).

Test-time corruptions are deterministic functions of a fixed seed per
condition, generated once and reused for every model/seed (paired comparison).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from .data import CHANNEL_GROUPS, N_CHANNELS, SEQ_LEN

BURST_LEN = 8
CORRUPTION_BASE_SEED = 20260000
DEFAULT_FAMILIES = ("gaussian", "timestamp", "burst", "channel")


# ---------------------------------------------------------------------------
# Basic operators
# ---------------------------------------------------------------------------
def gaussian_noise(x: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return (x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)).astype(np.float32)


def timestamp_dropout(x: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    """Drop whole timesteps independently with probability p (zero-fill)."""
    out = x.copy()
    mask = rng.random((x.shape[0], x.shape[1])) < p
    out[mask] = 0.0
    return out


def burst_dropout(
    x: np.ndarray, target_rate: float, rng: np.random.Generator, burst_len: int = BURST_LEN
) -> np.ndarray:
    """Contiguous missing-timestep bursts on a randomly shifted grid."""
    n, length, _ = x.shape
    if length % burst_len != 0:
        raise ValueError(f"sequence length {length} must be divisible by burst_len {burst_len}")
    n_slots = length // burst_len
    n_bursts = int(round(target_rate * length / burst_len))
    n_bursts = int(min(max(n_bursts, 1), n_slots))
    out = x.copy()
    offsets = rng.integers(0, burst_len, size=n)
    base = np.arange(burst_len)
    for i in range(n):
        slots = rng.choice(n_slots, size=n_bursts, replace=False)
        idx = (offsets[i] + slots[:, None] * burst_len + base[None, :]) % length
        out[i, idx.reshape(-1)] = 0.0
    return out


def random_channel_dropout(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """For each window, independently zero k channels chosen without replacement."""
    if not 1 <= k < x.shape[-1]:
        raise ValueError(f"k must be in [1, {x.shape[-1] - 1}], got {k}")
    out = x.copy()
    for i in range(x.shape[0]):
        ch = rng.choice(x.shape[-1], size=k, replace=False)
        out[i, :, ch] = 0.0
    return out


def group_channel_dropout(x: np.ndarray, group: str) -> np.ndarray:
    """Zero a fixed sensor group (e.g. all body_gyro channels) for every window."""
    if group not in CHANNEL_GROUPS:
        raise KeyError(f"unknown channel group {group!r}")
    out = x.copy()
    out[:, :, CHANNEL_GROUPS[group]] = 0.0
    return out


# ---------------------------------------------------------------------------
# Evaluation condition grid
# ---------------------------------------------------------------------------
def corruption_conditions(include_structured: bool = True) -> list[dict[str, Any]]:
    """Return the fixed, ordered list of test conditions.

    ``primary`` is True for the three required corruption families (Gaussian,
    timestamp/burst packet loss, random complete channel dropout) which make
    up the pre-specified robustness average.  Structured sensor-group dropout
    conditions are marked ``primary=False`` and reported separately.
    """
    specs: list[dict[str, Any]] = [
        dict(id="clean", family="clean", label="Clean", severity=0.0, primary=True, params={})
    ]
    for sigma in (0.1, 0.25, 0.5, 1.0):
        specs.append(
            dict(
                id=f"gauss_{sigma:g}",
                family="gaussian_noise",
                label=f"Gaussian σ={sigma:g}",
                severity=sigma,
                primary=True,
                params=dict(sigma=sigma),
            )
        )
    for p in (0.1, 0.25, 0.5, 0.75):
        specs.append(
            dict(
                id=f"tdrop_{p:g}",
                family="timestamp_dropout",
                label=f"Timestamp drop p={p:g}",
                severity=p,
                primary=True,
                params=dict(p=p),
            )
        )
    for p in (0.1, 0.25, 0.5, 0.75):
        specs.append(
            dict(
                id=f"burst_{p:g}",
                family="burst_dropout",
                label=f"Burst loss p={p:g}",
                severity=p,
                primary=True,
                params=dict(target_rate=p, burst_len=BURST_LEN),
            )
        )
    for k in (1, 2, 3, 4, 5):
        specs.append(
            dict(
                id=f"cdrop_{k}",
                family="channel_dropout",
                label=f"Channel drop k={k}",
                severity=float(k),
                primary=True,
                params=dict(k=k),
            )
        )
    if include_structured:
        for group, pretty in (
            ("body_acc", "Drop body acc (3ch)"),
            ("body_gyro", "Drop body gyro (3ch)"),
            ("total_acc", "Drop total acc (3ch)"),
            ("accelerometer_all", "Drop all acc (6ch)"),
            ("gyroscope_all", "Drop all gyro (3ch)"),
        ):
            specs.append(
                dict(
                    id=f"group_{group}",
                    family="channel_group_dropout",
                    label=pretty,
                    severity=float(len(CHANNEL_GROUPS[group])),
                    primary=False,
                    params=dict(group=group),
                )
            )
    for i, spec in enumerate(specs):
        spec["seed"] = CORRUPTION_BASE_SEED + i
    return specs


def apply_condition(x: np.ndarray, spec: dict[str, Any], seed: int | None = None) -> np.ndarray:
    """Apply one condition spec to a copy of x with a deterministic seed."""
    fam, params = spec["family"], spec["params"]
    if fam == "clean":
        return x.copy()
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)
    if fam == "gaussian_noise":
        return gaussian_noise(x, params["sigma"], rng)
    if fam == "timestamp_dropout":
        return timestamp_dropout(x, params["p"], rng)
    if fam == "burst_dropout":
        return burst_dropout(x, params["target_rate"], rng, params.get("burst_len", BURST_LEN))
    if fam == "channel_dropout":
        return random_channel_dropout(x, params["k"], rng)
    if fam == "channel_group_dropout":
        return group_channel_dropout(x, params["group"])
    raise ValueError(f"unknown corruption family {fam!r}")


def make_condition_tests(
    X_test: np.ndarray, specs: Sequence[dict[str, Any]] | None = None
) -> dict[str, np.ndarray]:
    """Pre-generate all corrupted test tensors (deterministic, paired across models)."""
    specs = corruption_conditions() if specs is None else specs
    return {spec["id"]: apply_condition(X_test, spec) for spec in specs}


def condition_meta() -> dict[str, dict[str, Any]]:
    return {spec["id"]: spec for spec in corruption_conditions()}


# ---------------------------------------------------------------------------
# Corruption-aware online augmentation
# ---------------------------------------------------------------------------
@dataclass
class AugmentConfig:
    """Online corruption-aware augmentation hyperparameters (architecture-agnostic)."""

    families: tuple[str, ...] = DEFAULT_FAMILIES
    p_apply: float = 0.8
    noise_sigma_min: float = 0.05
    noise_sigma_max: float = 1.0
    timestamp_p_min: float = 0.05
    timestamp_p_max: float = 0.75
    burst_rate_min: float = 0.1
    burst_rate_max: float = 0.75
    burst_len: int = BURST_LEN
    channel_k_min: int = 1
    channel_k_max: int = 5

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["families"] = list(self.families)
        return d


AUGMENT_PRESETS: dict[str, AugmentConfig] = {
    "all": AugmentConfig(),
    "all_no_clean": AugmentConfig(p_apply=1.0),
    "all_clean50": AugmentConfig(p_apply=0.5),
    "noise_only": AugmentConfig(families=("gaussian",)),
    "time_only": AugmentConfig(families=("timestamp", "burst")),
    "channel_only": AugmentConfig(families=("channel",)),
    "timestamp_only": AugmentConfig(families=("timestamp",)),
    "burst_only": AugmentConfig(families=("burst",)),
}


def augment_batch(
    x: np.ndarray, rng: np.random.Generator, cfg: AugmentConfig = AugmentConfig()
) -> np.ndarray:
    """Corrupt a mini-batch of standardized windows for corruption-aware training.

    Each sample independently receives at most one corruption family: with
    probability ``1 - p_apply`` it is left clean; otherwise one family is drawn
    uniformly from ``cfg.families`` and its severity is drawn uniformly from
    the configured range.  Because each sample gets one family, the model sees
    single, well-identified corruptions rather than only mixtures.
    """
    x = np.asarray(x, dtype=np.float32)
    n, length, n_ch = x.shape
    out = x.copy()
    families = tuple(cfg.families)
    if not families:
        return out
    if not 0.0 <= cfg.p_apply <= 1.0:
        raise ValueError("p_apply must be in [0, 1]")

    applied = rng.random(n) < cfg.p_apply
    choice = rng.integers(0, len(families), size=n)

    # Gaussian noise.
    if "gaussian" in families:
        fam_idx = families.index("gaussian")
        idx = np.flatnonzero(applied & (choice == fam_idx))
        if len(idx):
            sigmas = rng.uniform(cfg.noise_sigma_min, cfg.noise_sigma_max, size=len(idx)).astype(np.float32)
            noise = rng.normal(0.0, 1.0, size=(len(idx), length, n_ch)).astype(np.float32)
            out[idx] = x[idx] + noise * sigmas[:, None, None]

    # i.i.d. timestep dropout.
    if "timestamp" in families:
        fam_idx = families.index("timestamp")
        idx = np.flatnonzero(applied & (choice == fam_idx))
        if len(idx):
            ps = rng.uniform(cfg.timestamp_p_min, cfg.timestamp_p_max, size=len(idx))
            mask = rng.random((len(idx), length)) < ps[:, None]
            block = out[idx]
            block[mask] = 0.0
            out[idx] = block

    # Bursty packet loss.
    if "burst" in families:
        fam_idx = families.index("burst")
        idx = np.flatnonzero(applied & (choice == fam_idx))
        if len(idx):
            rates = rng.uniform(cfg.burst_rate_min, cfg.burst_rate_max, size=len(idx))
            n_slots = length // cfg.burst_len
            base = np.arange(cfg.burst_len)
            for j, i in enumerate(idx):
                n_bursts = int(round(rates[j] * length / cfg.burst_len))
                n_bursts = int(min(max(n_bursts, 1), n_slots))
                offset = int(rng.integers(0, cfg.burst_len))
                slots = rng.choice(n_slots, size=n_bursts, replace=False)
                bidx = (offset + slots[:, None] * cfg.burst_len + base[None, :]) % length
                out[i, bidx.reshape(-1)] = 0.0

    # Complete channel dropout.
    if "channel" in families:
        fam_idx = families.index("channel")
        idx = np.flatnonzero(applied & (choice == fam_idx))
        if len(idx):
            ks = rng.integers(cfg.channel_k_min, cfg.channel_k_max + 1, size=len(idx))
            for j, i in enumerate(idx):
                ch = rng.choice(n_ch, size=int(ks[j]), replace=False)
                out[i, :, ch] = 0.0

    return out.astype(np.float32)


def family_to_preset(name: str) -> AugmentConfig:
    if name not in AUGMENT_PRESETS:
        raise KeyError(f"unknown augmentation preset {name!r}; choose from {sorted(AUGMENT_PRESETS)}")
    cfg = AUGMENT_PRESETS[name]
    # Return a copy so callers cannot mutate the registry.
    d = cfg.to_dict()
    d["families"] = tuple(d["families"])
    return AugmentConfig(**d)


def augmentation_config_for(name: str | None) -> AugmentConfig | None:
    """Resolve a preset name; ``None`` / ``"none"`` means no augmentation."""
    if name is None or str(name).lower() == "none":
        return None
    return family_to_preset(str(name))
