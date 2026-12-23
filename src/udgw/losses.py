"""Binary segmentation losses operating on logits."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import LossConfig


class DiceLoss(nn.Module):
    """Soft Dice loss averaged over the batch (computed per image)."""

    def __init__(self, eps: float = 1.0):
        super().__init__()
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        target = target.to(prob.dtype)
        dims = tuple(range(1, prob.dim()))
        inter = (prob * target).sum(dim=dims)
        denom = prob.sum(dim=dims) + target.sum(dim=dims)
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.dice_weight = float(dice_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, target) + self.dice_weight * self.dice(logits, target)


class HaarDetailLoss(nn.Module):
    """L1 distance between the level-1 Haar detail coefficients of prediction and target.

    The prediction is sigmoid(logits).  ``LH`` / ``HL`` / ``HH`` of the Haar
    transform are the fine-scale residual of a 2x2 cell; matching them forces
    the fine band of the output (thin vessels, edges) to agree with the ground
    truth instead of being left to the pixel-wise term.  Requires even H, W.
    """

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        tgt = target.to(prob.dtype)

        def detail(x: torch.Tensor):
            x00 = x[..., 0::2, 0::2]
            x01 = x[..., 0::2, 1::2]
            x10 = x[..., 1::2, 0::2]
            x11 = x[..., 1::2, 1::2]
            lh = (x00 + x01 - x10 - x11) * 0.5
            hl = (x00 - x01 + x10 - x11) * 0.5
            hh = (x00 - x01 - x10 + x11) * 0.5
            return lh, hl, hh

        return sum((a - b).abs().mean() for a, b in zip(detail(prob), detail(tgt))) / 3.0


class BCEDiceBandLoss(nn.Module):
    """BCE + Dice on the pixel grid plus a weighted fine-band (Haar detail) residual loss."""

    def __init__(self, dice_weight: float = 1.0, band_weight: float = 1.0):
        super().__init__()
        self.base = BCEDiceLoss(dice_weight)
        self.detail = HaarDetailLoss()
        self.band_weight = float(band_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.base(logits, target) + self.band_weight * self.detail(logits, target)


def build_criterion(cfg: LossConfig) -> nn.Module:
    if cfg.name == "bce":
        return nn.BCEWithLogitsLoss()
    if cfg.name == "dice":
        return DiceLoss()
    if cfg.name == "bce_dice":
        return BCEDiceLoss(cfg.dice_weight)
    if cfg.name == "bce_dice_band":
        return BCEDiceBandLoss(cfg.dice_weight, cfg.band_weight)
    raise ValueError(f"unknown loss {cfg.name!r}")


__all__ = ["DiceLoss", "BCEDiceLoss", "HaarDetailLoss", "BCEDiceBandLoss", "build_criterion"]
