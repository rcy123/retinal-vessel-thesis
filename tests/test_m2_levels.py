"""Unit tests for multi-level physical band scale conditioning (M2: x12 / x123)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from udgw.models import build_model  # noqa: E402


def test_m1_x1_keys_and_strict_loading_preserved():
    base_params = {"in_channels": 1, "out_channels": 1, "base_channels": 64, "down": "maxpool",
                   "phys_n_bands": 6, "phys_n_orient": 4}
    m_m1 = build_model("unet", {**base_params, "phys_band_filter": "x1"})
    m_m2_x1 = build_model("unet", {**base_params, "phys_band_filter": "x1"})
    m_m2_x1.load_state_dict(m_m1.state_dict(), strict=True)
    # pbf attribute name unchanged for x1
    assert m_m1.pbf is not None and m_m1.pbf_x2 is None and m_m1.pbf_x3 is None
    n_pbf_only = sum(p.numel() for p in m_m1.pbf.parameters())
    # Exact formula: center_logits (6) + log_widths (6) + gain_real (64*24) + gain_imag (64*24)
    assert n_pbf_only == 6 + 6 + 2 * (64 * 24) == 3084


def test_multi_level_param_counts_and_k_stride_scaling():
    base = {"in_channels": 1, "out_channels": 1, "base_channels": 64, "down": "maxpool"}
    m12 = build_model("unet", {**base, "phys_band_filter": "x12", "phys_n_bands": 6, "phys_n_orient": 4})
    m123 = build_model("unet", {**base, "phys_band_filter": "x123", "phys_n_bands": 6, "phys_n_orient": 4})
    n12 = sum(p.numel() for p in m12.parameters() if p.requires_grad)
    n123 = sum(p.numel() for p in m123.parameters() if p.requires_grad)
    assert n12 - 31_036_481 == 3084 + (6 + 6 + 2 * 128 * 24)
    assert n123 - 31_036_481 == 3084 + (6 + 6 + 2 * 128 * 24) + (6 + 6 + 2 * 256 * 24)

    captured = {}
    for mod, tag in ((m12.pbf, "x1"), (m12.pbf_x2, "x2"),
                     (m123.pbf, "x1_123"), (m123.pbf_x2, "x2_123"), (m123.pbf_x3, "x3_123")):
        orig_fwd = mod.forward
        def make_wrap(f, t):
            def wrap(x, k=None):
                captured[t] = None if k is None else k.detach().clone()
                return f(x, k=k)
            return wrap
        mod.forward = make_wrap(orig_fwd, tag)

    x = torch.randn(2, 1, 64, 64)
    k = torch.tensor([1.5, 3.0])
    out12 = m12(x, k=k)
    assert out12.shape == (2, 1, 64, 64)
    assert torch.allclose(captured["x1"], k)
    assert torch.allclose(captured["x2"], k / 2.0)
    captured.clear()

    out123 = m123(x, k=k)
    assert out123.shape == (2, 1, 64, 64)
    assert torch.allclose(captured["x1_123"], k)
    assert torch.allclose(captured["x2_123"], k / 2.0)
    assert torch.allclose(captured["x3_123"], k / 4.0)

    # k=None defaults to identity-scale 1.0 inside each filter without error
    out_default = m123(x)
    assert out_default.shape == (2, 1, 64, 64)
    assert torch.isfinite(out_default).all()


def test_saved_m1_slim_checkpoint_loads_strictly_if_present():
    ck_p = ROOT / "runs/m1_phys_x1/fold_0/best_infer.pt"
    if not ck_p.exists():
        return
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    m = build_model(ck["config"]["model"]["name"], ck["config"]["model"]["params"])
    m.load_state_dict(ck["model_state"], strict=True)
