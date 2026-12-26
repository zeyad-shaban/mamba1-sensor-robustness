import numpy as np
import pytest
import torch

from mamba_har.corruptions import (
    AUGMENT_PRESETS,
    augmentation_config_for,
    augment_batch,
    burst_dropout,
    corruption_conditions,
    make_condition_tests,
    random_channel_dropout,
    timestamp_dropout,
)
from mamba_har.mamba1 import MambaBlock, MambaModel, SelectiveSSM, selective_scan_reference
from mamba_har.models import build_model, count_parameters
from mamba_har.data import load_splits


@pytest.mark.parametrize("length", [1, 7, 11, 32, 128])
@pytest.mark.parametrize("use_h0", [False, True])
def test_parallel_scan_matches_sequential_reference(length, use_h0):
    torch.manual_seed(0)
    ssm = SelectiveSSM(D=6, N=4, dt_rank=2)
    x = torch.randn(2, length, 6)
    proj = ssm.x_proj(x)
    dt_raw, B, C = torch.split(proj, [2, 4, 4], dim=-1)
    delta = torch.nn.functional.softplus(ssm.delta_linear(dt_raw) + ssm.dt_bias)
    h0 = torch.randn(2, 6, 4) if use_h0 else None
    out = ssm(x, h0)
    ref = selective_scan_reference(x, delta, -torch.exp(ssm.A_log), B, C, ssm.D_skip, h0)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), (out - ref).abs().max()


def test_gradients_flow_through_scan():
    torch.manual_seed(0)
    ssm = SelectiveSSM(D=4, N=3, dt_rank=2)
    x = torch.randn(2, 9, 4, requires_grad=True)
    out = ssm(x).pow(2).mean()
    out.backward()
    for name, p in ssm.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_mamba_block_and_model_shapes():
    torch.manual_seed(0)
    block = MambaBlock(D_embed=48, D=96, N=8, kernel_size=4, dt_rank=3)
    x = torch.randn(3, 128, 48)
    y = block(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()

    model = MambaModel(d_state=8)
    logits = model(torch.randn(5, 128, 9))
    assert logits.shape == (5, 6)
    assert torch.isfinite(logits).all()


def test_mamba_token_outputs_are_causal():
    """Token t must not depend on inputs after t (before global time pooling)."""
    torch.manual_seed(0)
    block = MambaBlock(D_embed=16, D=32, N=4, kernel_size=4, dt_rank=2).eval()
    x = torch.randn(2, 20, 16)
    x2 = x.clone()
    x2[:, 12:] = torch.randn_like(x2[:, 12:]) * 5.0
    with torch.no_grad():
        y1, y2 = block(x), block(x2)
    assert torch.allclose(y1[:, :12], y2[:, :12], atol=1e-5), (y1[:, :12] - y2[:, :12]).abs().max()


def test_parameter_counts_are_matched():
    counts = {name: count_parameters(build_model(name, {"d_state": 8} if name == "mamba1" else None)) for name in ("mamba1", "gru", "tcn", "transformer")}
    assert counts["mamba1"] == 70_518, counts
    assert all(50_000 <= c <= 100_000 for c in counts.values()), counts


def test_augmentation_is_deterministic_and_bounded():
    rng_state = np.random.default_rng(42)
    x = rng_state.normal(size=(32, 128, 9)).astype(np.float32)
    for preset in ("all", "noise_only", "time_only", "channel_only", "all_no_clean"):
        a = augment_batch(x, np.random.default_rng(7), AUGMENT_PRESETS[preset])
        b = augment_batch(x, np.random.default_rng(7), AUGMENT_PRESETS[preset])
        assert a.shape == x.shape and np.isfinite(a).all()
        assert np.allclose(a, b), preset
        changed = (np.abs(a - x).reshape(len(x), -1).max(axis=1) > 1e-7).mean()
        if preset == "all_no_clean":
            # With p_apply=1 all rows change except rare zero-drawn severity.
            assert changed > 0.8
        else:
            assert 0.0 <= changed <= 1.0
    assert augmentation_config_for("none") is None


def test_corruption_rates_and_determinism():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 128, 9)).astype(np.float32)
    assert np.isclose((timestamp_dropout(x, 0.5, np.random.default_rng(1)) == 0).all(axis=2).mean(), 0.5, atol=0.03)
    b = burst_dropout(x, 0.5, np.random.default_rng(1))
    assert np.isclose((b == 0).all(axis=2).mean(), 0.5, atol=1e-6)
    c = random_channel_dropout(x, 3, np.random.default_rng(1))
    assert np.isclose((c == 0).all(axis=1).mean(), 3 / 9, atol=1e-6)

    specs = corruption_conditions()
    tests1 = make_condition_tests(x[:8], specs)
    tests2 = make_condition_tests(x[:8], specs)
    for spec in specs:
        assert np.array_equal(tests1[spec["id"]], tests2[spec["id"]])
    assert len([s for s in specs if s["primary"] and s["family"] != "clean"]) == 17


def test_subject_independent_splits():
    s = load_splits()
    tr, va, te = (set(np.unique(s[k]).tolist()) for k in ("subject_train", "subject_val", "subject_test"))
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert te == {2, 4, 9, 10, 12, 13, 18, 20, 24}
    assert np.allclose(s["X_train"].mean(axis=(0, 1)), 0, atol=1e-4)
    assert np.allclose(s["X_train"].std(axis=(0, 1)), 1, atol=2e-3)
