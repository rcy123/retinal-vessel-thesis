import pytest
import torch

from udgw.config import LossConfig
from udgw.losses import BCEDiceBandLoss, BCEDiceLoss, DiceLoss, HaarDetailLoss, build_criterion
from udgw.models import UnknownModelError, available_models, build_model


def test_registry_and_unet_forward_shape():
    assert "unet" in available_models()
    model = build_model("unet", {"base_channels": 4})
    x = torch.randn(2, 3, 32, 32)
    y = model(x)
    assert y.shape == (2, 1, 32, 32)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_registry_rejects_unknown_model_and_params():
    with pytest.raises(UnknownModelError):
        build_model("no_such_model")
    with pytest.raises(ValueError, match="unknown params"):
        build_model("unet", {"base_channels": 4, "bogus": 1})


def test_dice_loss_perfect_prediction_is_near_zero():
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    logits = torch.where(target > 0.5, 10.0, -10.0)
    loss = DiceLoss()(logits, target)
    assert float(loss) < 1e-3


def test_bce_dice_is_differentiable_and_finite():
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss = BCEDiceLoss(1.0)(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_build_criterion_names():
    assert isinstance(build_criterion(LossConfig(name="bce")), torch.nn.BCEWithLogitsLoss)
    assert isinstance(build_criterion(LossConfig(name="dice")), DiceLoss)
    assert isinstance(build_criterion(LossConfig(name="bce_dice", dice_weight=0.5)), BCEDiceLoss)


# --------------------------------------------- downsampling arms of the S2 ladder
@pytest.mark.parametrize("down", ["maxpool", "blurpool", "dwt"])
def test_downsampling_variants_keep_output_shape(down):
    model = build_model("unet", {"base_channels": 4, "down": down})
    x = torch.randn(2, 3, 32, 32)
    assert model(x).shape == (2, 1, 32, 32)


def test_blurpool_adds_no_learnable_parameters():
    """Anti-aliasing must be isolable from capacity: the blur is fixed."""
    base = build_model("unet", {"base_channels": 4, "down": "maxpool"})
    blur = build_model("unet", {"base_channels": 4, "down": "blurpool"})
    n_base = sum(p.numel() for p in base.parameters())
    n_blur = sum(p.numel() for p in blur.parameters())
    assert n_blur == n_base
    # the blur kernel is a buffer, not a parameter
    assert any("kernel" in name for name, _ in blur.named_buffers())


def test_dwt_adds_projection_parameters_and_they_are_reported():
    base = build_model("unet", {"base_channels": 4, "down": "maxpool"})
    dwt = build_model("unet", {"base_channels": 4, "down": "dwt"})
    n_base = sum(p.numel() for p in base.parameters())
    n_dwt = sum(p.numel() for p in dwt.parameters())
    assert n_dwt > n_base
    # four 1x1 projections of 4C->C at C = 4, 8, 16, 32
    assert n_dwt - n_base == sum(4 * c * c for c in (4, 8, 16, 32))


def test_haar_dwt_is_lossless():
    from udgw.models.unet import HaarDWT2d

    x = torch.randn(2, 3, 16, 16, dtype=torch.float64)
    bands = HaarDWT2d()(x)
    assert bands.shape == (2, 12, 8, 8)
    ll, lh, hl, hh = bands.chunk(4, dim=1)
    out = torch.zeros_like(x)
    for sub, pattern in ((ll, (1, 1, 1, 1)), (lh, (1, -1, 1, -1)),
                         (hl, (1, 1, -1, -1)), (hh, (1, -1, -1, 1))):
        s = sub * 0.5
        out[:, :, 0::2, 0::2] += s * pattern[0]
        out[:, :, 0::2, 1::2] += s * pattern[1]
        out[:, :, 1::2, 0::2] += s * pattern[2]
        out[:, :, 1::2, 1::2] += s * pattern[3]
    assert torch.allclose(out, x, atol=1e-12)


def test_dwt_handles_odd_spatial_sizes():
    from udgw.models.unet import HaarDWT2d

    x = torch.randn(1, 2, 15, 17)
    assert HaarDWT2d()(x).shape == (1, 8, 8, 9)


def test_default_downsampling_is_unchanged():
    """Existing configs and checkpoints must keep their structure and weights."""
    torch.manual_seed(0)
    explicit = build_model("unet", {"base_channels": 4, "down": "maxpool"})
    torch.manual_seed(0)
    default = build_model("unet", {"base_channels": 4})
    sd_a, sd_b = explicit.state_dict(), default.state_dict()
    assert list(sd_a) == list(sd_b)
    assert all(a.shape == b.shape for a, b in zip(sd_a.values(), sd_b.values()))
    assert all(torch.equal(a, b) for a, b in zip(sd_a.values(), sd_b.values()))


def test_unknown_downsampling_is_rejected():
    with pytest.raises(ValueError, match="unsupported down"):
        build_model("unet", {"base_channels": 4, "down": "avgpool"})


# ------------------------------------ fine-band (Haar detail) loss of S3 arms
def test_haar_detail_loss_is_zero_for_perfect_prediction():
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    logits = torch.where(target > 0.5, 8.0, -8.0)
    assert float(HaarDetailLoss()(logits, target)) < 1e-3


def test_haar_detail_loss_positive_for_flat_prediction_and_differentiable():
    target = torch.zeros(1, 1, 16, 16)
    target[:, :, 7, 2:14] = 1.0  # a 1-px line: all of its energy is in the fine band
    logits = torch.zeros(1, 1, 16, 16, requires_grad=True)
    loss = HaarDetailLoss()(logits, target)
    assert float(loss) > 0
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum()) > 0


def test_build_criterion_bce_dice_band_and_weighting():
    crit = build_criterion(LossConfig(name="bce_dice_band", dice_weight=1.0, band_weight=3.0))
    assert isinstance(crit, BCEDiceBandLoss)
    target = (torch.rand(2, 1, 16, 16) > 0.7).float()
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    loss = crit(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


# --------------------------- learnable spectral band filter (S3b arm)
def test_spectral_band_filter_identity_at_init_and_param_count():
    from udgw.models.unet import SpectralBandFilter

    sf = SpectralBandFilter(16, 4)
    x = torch.randn(2, 16, 8, 8)
    assert torch.allclose(sf(x), x, atol=1e-5)
    assert sum(p.numel() for p in sf.parameters()) == 2 * 16 * 4 + 2 * 4


def test_unet_spectral_filter_adds_only_band_gains_and_keeps_shape():
    base = build_model("unet", {"base_channels": 4, "in_channels": 1})
    band = build_model("unet", {"base_channels": 4, "in_channels": 1, "spectral_filter": "band"})
    assert band(torch.randn(1, 1, 32, 32)).shape == (1, 1, 32, 32)
    n_base = sum(p.numel() for p in base.parameters())
    n_band = sum(p.numel() for p in band.parameters())
    assert n_band - n_base == 2 * 64 * 8 + 2 * 8  # bottleneck 16*4, default 8 bands
    assert list(build_model("unet", {"base_channels": 4, "in_channels": 1, "spectral_filter": "none"}).state_dict()) == list(base.state_dict())


# ---------------- directional x radial spectral filter (S4a arm, full-res x1)
def test_directional_band_filter_identity_and_param_count():
    from udgw.models.unet import DirectionalBandFilter

    df = DirectionalBandFilter(8, 6, 4, 2.0)
    x = torch.randn(1, 8, 16, 16)
    y = df(x)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-5)
    assert sum(p.numel() for p in df.parameters()) == 2 * 8 * 24 + 2 * 6


def test_unet_directional_filter_adds_expected_params_and_keeps_shape():
    base = build_model("unet", {"base_channels": 4, "in_channels": 1})
    d1 = build_model("unet", {"base_channels": 4, "in_channels": 1, "directional_filter": "x1"})
    assert d1(torch.randn(1, 1, 32, 32)).shape == (1, 1, 32, 32)
    n_base = sum(p.numel() for p in base.parameters())
    n_d1 = sum(p.numel() for p in d1.parameters())
    assert n_d1 - n_base == 2 * 4 * 24 + 2 * 6  # x1 channels = c = 4, bases = 6*4


def test_band_spec_loss_is_shift_tolerant_scale_invariant_and_differentiable():
    from udgw.losses import BandSpecLoss

    loss = BandSpecLoss()
    target = torch.zeros(1, 1, 32, 32)
    target[:, :, 12:20, 4:8] = 1.0
    # exact match -> ~0
    logits = (target * 20 - 10).clone().requires_grad_(True)
    assert float(loss(logits, target)) < 0.05
    # pure translation by 4 px: phase changes, magnitude changes little
    shifted = torch.roll(target, shifts=4, dims=2)
    flat = torch.zeros_like(logits, requires_grad=True)
    l_shift = float(loss(shifted * 20 - 10, target))
    l_flat_t = loss(flat, target)
    assert l_shift < 0.5 * float(l_flat_t)
    l_flat_t.backward()
    assert flat.grad is not None and torch.isfinite(flat.grad).all()
