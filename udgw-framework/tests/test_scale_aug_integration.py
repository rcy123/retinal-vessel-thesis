"""End-to-end regression tests: scale_aug must reach training batches inside fit()."""

from __future__ import annotations

import numpy as np
import torch

import udgw.data as data_mod
from udgw.models import build_model
from udgw.train import fit


def test_fit_actually_applies_scale_aug(config_factory, monkeypatch):
    real_fn = data_mod._scale_sample_window
    calls = []

    def spy(full_img, full_mask, cy0, cx0, scale, p):
        calls.append(float(scale))
        return real_fn(full_img, full_mask, cy0, cx0, scale, p)

    monkeypatch.setattr(data_mod, "_scale_sample_window", spy)
    cfg_dict = config_factory(
        name="it_scale_on",
        train={"epochs": 1, "patches_per_epoch": 8, "batch_size": 2, "grad_accum": 2,
               "amp": False, "num_workers": 0, "early_stop_patience": 0, "ema_decay": 0.0,
               "deterministic": True, "save_every": 1},
        scale_aug={"mode": "uniform", "scale_min": 0.5, "scale_max": 2.0},
    )
    cfg = __import__("udgw.config", fromlist=["RunConfig"]).RunConfig.from_dict(cfg_dict)
    fit(cfg, device="cpu")
    assert len(calls) == 8, f"expected 8 scaled training patches, got {len(calls)}"
    assert all(0.5 - 1e-6 <= s <= 2.0 + 1e-6 for s in calls)
    assert max(calls) - min(calls) > 1e-3  # truly random across patches

    calls.clear()
    cfg_off = config_factory(
        name="it_scale_off",
        train={"epochs": 1, "patches_per_epoch": 8, "batch_size": 2, "grad_accum": 2,
               "amp": False, "num_workers": 0, "early_stop_patience": 0, "ema_decay": 0.0,
               "deterministic": True, "save_every": 1},
        scale_aug={"mode": "none"},
    )
    fit(__import__("udgw.config", fromlist=["RunConfig"]).RunConfig.from_dict(cfg_off), device="cpu")
    assert len(calls) == 0, "scale_aug=none must never resample windows"


def test_phys_band_filter_identity_and_frequency_direction():
    from udgw.models.unet import PhysicalBandScaleFilter

    torch.manual_seed(0)
    f = PhysicalBandScaleFilter(4, n_bands=1, n_orient=1)
    x = torch.randn(3, 4, 32, 32)
    k = torch.tensor([0.5, 1.0, 2.5])
    y0 = f(x, k=k)
    assert torch.allclose(y0, x, atol=1e-5), "identity init must reproduce input exactly"

    # set narrow band at centre 0.4 to inspect passband position in r
    f.center_logits.data.fill_(torch.logit(torch.tensor(0.4)))
    f.log_widths.data.fill_(float(np.log(0.02)))
    b = f.response(64, 64, 2, torch.tensor([1.0, 2.0]), torch.device("cpu"), torch.float32)
    # basis[sample, basis_id, iy, ix]: radial peak should satisfy k*r == 0.4
    # along row iy=0 (fy=0, positive fx -> theta=0 where n_orient=1 angular lobe peaks at 1)
    rad_profile_1 = b[0, 0, 0, :].abs().detach()
    pos_idx = int(np.argmax(rad_profile_1.numpy()))
    fxr = np.fft.rfftfreq(64)
    r_at_peak = float(fxr[pos_idx]) * 2.0
    assert abs(r_at_peak - 0.4) < 0.04, f"k=1 peak should be near r=0.4, got {r_at_peak}"

    # for k=2 peak should be at r ~= 0.4/2 = 0.2 (lower pixel frequency)
    rad_profile_2 = b[1, 0, 0, :].abs().detach()
    pos_idx2 = int(np.argmax(rad_profile_2.numpy()))
    r_at_peak2 = float(fxr[pos_idx2]) * 2.0
    assert abs(r_at_peak2 - 0.2) < 0.04, f"k=2 peak should shift to r~=0.2, got {r_at_peak2}"

    # non-identity gains: different k yields different filtered features
    f.gain_real.data.fill_(0.5)
    out_a = f(x, k=torch.ones(3) * 1.0)
    out_b = f(x, k=torch.ones(3) * 2.5)
    assert not torch.allclose(out_a, out_b, atol=1e-3)

    # full UNet with k conditioning trains and runs sliding window (k=None default)
    net = build_model("unet", {"in_channels": 1, "out_channels": 1, "base_channels": 4,
                               "phys_band_filter": "x1"})
    logits = net(torch.randn(2, 1, 32, 32), k=torch.tensor([1.5, 0.7]))
    assert logits.shape == (2, 1, 32, 32)
    logits2 = net(torch.randn(1, 1, 32, 32))  # k=None path
    assert logits2.shape == (1, 1, 32, 32)


def test_fit_with_k_conditioned_model(config_factory):
    from udgw.config import RunConfig
    cfg_d = config_factory(
        name="it_k_model",
        model={"name": "unet", "params": {"base_channels": 4, "in_channels": 1, "out_channels": 1,
                                         "phys_band_filter": "x1"}},
        preprocess={"mode": "green"},
        scale_aug={"mode": "uniform", "scale_min": 0.6, "scale_max": 1.5},
        train={"epochs": 1, "patches_per_epoch": 4, "batch_size": 2, "grad_accum": 2,
               "amp": False, "num_workers": 0, "early_stop_patience": 0, "ema_decay": 0.0,
               "deterministic": True, "save_every": 1},
    )
    res = fit(RunConfig.from_dict(cfg_d), device="cpu")
    assert res["best"]["epoch"] == 1
