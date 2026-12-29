"""Frozen F04 full-image features, fusion heads, and inference helpers."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import nn

TRAIN_ARMS = ("spatial", "tied", "band", "physical", "global", "tied_g", "band_g")
SEED = 3407
FIXED_SIGMA = 2.0


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REFLECT_101)


def decompose(a: np.ndarray, b: np.ndarray, sigma: float):
    """Return M, D, L and H in native image coordinates."""
    a, b = probability_arrays(a, b)
    mean = (a + b) * np.float32(0.5)
    delta = (a - b) * np.float32(0.5)
    low = blur(delta, sigma)
    return mean, delta, low, delta - low


def probability_arrays(a: np.ndarray, b: np.ndarray):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("A and B must be congruent H × W probability maps.")
    return a, b


def prepare_green(rgb: np.ndarray):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("The RGB features require an H × W × 3 uint8 RGB image.")
    green = rgb[:, :, 1].astype(np.float32) / np.float32(255)
    return green, green - blur(green, FIXED_SIGMA)


@dataclass(frozen=True)
class FeatureMaps:
    inputs: np.ndarray
    delta: np.ndarray
    low: np.ndarray | None
    high: np.ndarray | None

    @property
    def mean(self):
        return self.inputs[2]


def make_features(a, b, sigma=None, *, green=None):
    a, b = probability_arrays(a, b)
    mean = (a + b) * np.float32(0.5)
    delta = (a - b) * np.float32(0.5)
    channels = (a, b, mean, np.abs(delta))
    if green is not None:
        channels += tuple(green)
    low = blur(delta, sigma) if sigma is not None else None
    high = delta - low if low is not None else None
    return FeatureMaps(np.stack(channels), delta, low, high)


class FusionHead(nn.Module):
    """Two local convolutional layers, or the two learned global scalars."""

    def __init__(self, arm: str, seed: int = SEED):
        super().__init__()
        if arm not in TRAIN_ARMS:
            raise ValueError(f"Unknown trainable arm: {arm}")
        self.arm = arm
        self.uses_green = arm.endswith("_g")
        self.uses_bands = arm in ("band", "physical", "global", "band_g")
        self.input_channels = 6 if self.uses_green else 4
        if arm == "global":
            self.scalar_logits = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        else:
            self.conv1 = nn.Conv2d(self.input_channels, 12, 3, padding=1)
            self.conv2 = nn.Conv2d(12, 12, 3, padding=1)
            self.output = nn.Conv2d(12, 1 if arm == "spatial" else 2, 1)
            self._init_local(seed)

    @torch.no_grad()
    def _init_local(self, seed: int):
        # Draw the four shared input channels and both common feature layers
        # identically. Draw the optional green channels after those tensors.
        rng = torch.Generator(device="cpu").manual_seed(seed)
        first_bound = (4 * 3 * 3) ** -0.5
        second_bound = (12 * 3 * 3) ** -0.5
        self.conv1.weight[:, :4].uniform_(-first_bound, first_bound, generator=rng)
        self.conv1.bias.uniform_(-first_bound, first_bound, generator=rng)
        self.conv2.weight.uniform_(-second_bound, second_bound, generator=rng)
        self.conv2.bias.uniform_(-second_bound, second_bound, generator=rng)
        if self.uses_green:
            self.conv1.weight[:, 4:].uniform_(-first_bound, first_bound, generator=rng)
        self.output.weight.zero_()
        self.output.bias.zero_()

    def gates(self, inputs):
        if self.arm == "global":
            z = self.scalar_logits.reshape(1, 2, 1, 1)
        else:
            z = self.output(torch.relu(self.conv2(torch.relu(self.conv1(inputs)))))
        if self.uses_bands:
            return z[:, 0:1].tanh(), z[:, 1:2].tanh()
        weight = z if self.arm == "spatial" else (z[:, 0:1] - z[:, 1:2]) * 0.5
        weight = weight.tanh()
        return weight, -weight

    def forward(self, inputs, mean, delta, low=None, high=None):
        low_weight, high_weight = self.gates(inputs)
        if self.uses_bands:
            if low is None or high is None:
                raise ValueError("This head requires the two residual frequency bands.")
            raw = mean + low_weight * low - high_weight * high
        else:
            raw = mean + low_weight * delta
        return raw, low_weight, high_weight


def load_head(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    head = FusionHead(checkpoint["arm"], checkpoint["seed"])
    head.load_state_dict(checkpoint["state_dict"], strict=True)
    return head.to(device).eval()


def _gate_stats(prefix, weight, valid):
    selected = weight[valid]
    lo, median, hi = np.quantile(selected, [0.05, 0.5, 0.95])
    return {
        f"{prefix}_mean": float(selected.mean()),
        f"{prefix}_sd": float(selected.std()),
        f"{prefix}_p05": float(lo),
        f"{prefix}_p50": float(median),
        f"{prefix}_p95": float(hi),
        f"{prefix}_saturated_fraction": float(np.mean(np.abs(selected) >= 0.95)),
    }


@torch.inference_mode()
def predict_full(head, a, b, sigma=FIXED_SIGMA, rgb=None, *, fov=None, device="cpu", details=False):
    """Run one FP32 head from cached probabilities through a native-grid score."""
    if head.uses_green and rgb is None:
        raise ValueError("An RGB image is required for this head.")
    green = prepare_green(rgb) if head.uses_green else None
    maps = make_features(a, b, sigma if head.uses_bands else None, green=green)

    def image_tensor(array):
        if array is None:
            return None
        return torch.from_numpy(array[None, None]).to(device)

    features = torch.from_numpy(maps.inputs[None]).to(device)
    raw, low_weight, high_weight = head(
        features, features[:, 2:3], image_tensor(maps.delta),
        image_tensor(maps.low), image_tensor(maps.high),
    )
    score = raw.clamp(0, 1)[0, 0].cpu().numpy()
    if not details:
        return score, {}

    raw = raw[0, 0].cpu().numpy()
    low_weight = np.broadcast_to(low_weight[0, 0].cpu().numpy(), score.shape)
    high_weight = np.broadcast_to(high_weight[0, 0].cpu().numpy(), score.shape)
    valid = np.ones_like(score, dtype=bool) if fov is None else np.asarray(fov, dtype=bool)
    if valid.shape != score.shape or not valid.any():
        raise ValueError("Diagnostics require a nonempty FOV matching the score shape.")
    a, b = maps.inputs[:2]
    lower = np.minimum(a, b)
    upper = np.maximum(a, b)
    outside_inputs = (raw < lower - 1e-6) | (raw > upper + 1e-6)
    same_side_flip = ((upper < 0.5) & (score >= 0.5)) | ((lower >= 0.5) & (score < 0.5))
    diagnostics = {
        "raw": raw,
        "low_weight": low_weight,
        "high_weight": high_weight,
        "raw_outside_unit_fraction": float(np.mean(((raw < 0) | (raw > 1))[valid])),
        "raw_outside_inputs_fraction": float(np.mean(outside_inputs[valid])),
        "same_side_flip_fraction": float(np.mean(same_side_flip[valid])),
        **_gate_stats("low_weight", low_weight, valid),
        **_gate_stats("high_weight", high_weight, valid),
    }
    return score, diagnostics


def validate_formulas():
    """Verify initialization, limiting cases, and output bounds before training."""
    rng = np.random.default_rng(SEED)
    a, b = rng.random((2, 15, 19), dtype=np.float32)
    rgb = rng.integers(0, 256, (*a.shape, 3), dtype=np.uint8)
    mean, delta, low, high = decompose(a, b, FIXED_SIGMA)
    np.testing.assert_allclose(low + high, delta, atol=1e-7, rtol=0)

    heads = {arm: FusionHead(arm) for arm in TRAIN_ARMS}
    for arm, head in heads.items():
        score, _ = predict_full(head, a, b, rgb=rgb)
        np.testing.assert_array_equal(score, mean, err_msg=arm)
        if arm == "global":
            with torch.no_grad():
                head.scalar_logits[:] = torch.tensor([-1.0, 2.0])
        else:
            torch.testing.assert_close(head.conv1.weight[:, :4], heads["tied"].conv1.weight[:, :4])
            torch.testing.assert_close(head.conv2.weight, heads["tied"].conv2.weight)
            with torch.no_grad():
                head.output.bias[:] = 2.0
        identical, _ = predict_full(head, a, a, rgb=rgb)
        np.testing.assert_array_equal(identical, a, err_msg=arm)
        score, _ = predict_full(head, a, b, rgb=rgb)
        assert np.isfinite(score).all() and score.min() >= 0 and score.max() <= 1

    fixed_cases = (
        ((80, 80), b + blur(a - b, FIXED_SIGMA)),
        ((-80, -80), a + blur(b - a, FIXED_SIGMA)),
        ((80, -80), a),
        ((-80, 80), b),
    )
    head = heads["band"]
    for biases, reference in fixed_cases:
        with torch.no_grad():
            head.output.bias[:] = torch.tensor(biases, dtype=torch.float32)
        score, _ = predict_full(head, a, b)
        np.testing.assert_allclose(score, np.clip(reference, 0, 1), atol=2e-7, rtol=0)

    with torch.no_grad():
        for arm in ("band", "tied"):
            heads[arm].output.bias[:] = torch.tensor([0.6, -0.6])
    band_score, _ = predict_full(heads["band"], a, b)
    tied_score, _ = predict_full(heads["tied"], a, b)
    np.testing.assert_allclose(band_score, tied_score, atol=2e-7, rtol=0)
