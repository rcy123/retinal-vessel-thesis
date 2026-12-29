"""U-Net baseline (Ronneberger et al.) with explicit configuration knobs."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .registry import register


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, mid_ch: int | None = None,
                 norm: str = "bn", dropout: float = 0.0):
        super().__init__()
        mid = mid_ch or out_ch
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False),
            _norm_layer(norm, mid),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=False),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def _norm_layer(norm: str, channels: int) -> nn.Module:
    if norm == "bn":
        return nn.BatchNorm2d(channels)
    if norm == "gn":
        groups = 8
        while groups > 1 and channels % groups:
            groups //= 2
        return nn.GroupNorm(groups, channels)
    raise ValueError(f"unsupported norm {norm!r}")


class BlurPool2d(nn.Module):
    """Anti-aliased downsampling (Zhang, ICML 2019): binomial blur then subsample.

    Fixed, no learnable parameters — so it isolates anti-aliasing from capacity.
    """

    def __init__(self, channels: int):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        kernel = torch.outer(k, k) / 16.0
        self.register_buffer("kernel", kernel[None, None].repeat(channels, 1, 1, 1))
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.conv2d(x, self.kernel, padding=1, groups=self.channels)
        return x[:, :, ::2, ::2]


class HaarDWT2d(nn.Module):
    """Orthonormal Haar DWT, keeping all four sub-bands (lossless).

    Output has 4x the channels at half resolution.  Keeping only LL would be
    numerically average pooling and would attenuate thin vessels — measured in
    tools/downsample_diagnostic.py.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2 or x.shape[-2] % 2:
            x = F.pad(x, (0, x.shape[-1] % 2, 0, x.shape[-2] % 2), mode="reflect")
        a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        ll = (a + b + c + d) * 0.5
        lh = (a - b + c - d) * 0.5
        hl = (a + b - c - d) * 0.5
        hh = (a - b - c + d) * 0.5
        return torch.cat([ll, lh, hl, hh], dim=1)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, norm: str = "bn", dropout: float = 0.0,
                 down: str = "maxpool"):
        super().__init__()
        self.down = down
        self.proj: nn.Module | None = None
        if down == "maxpool":
            self.pool: nn.Module = nn.MaxPool2d(2)
        elif down == "blurpool":
            self.pool = BlurPool2d(in_ch)
        elif down == "dwt":
            self.pool = HaarDWT2d()
            self.proj = nn.Conv2d(4 * in_ch, in_ch, 1, bias=False)
        else:
            raise ValueError(f"unsupported down {down!r}")
        self.conv = DoubleConv(in_ch, out_ch, norm=norm, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        if self.proj is not None:
            x = self.proj(x)
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, *, bilinear: bool, norm: str = "bn", dropout: float = 0.0):
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2, norm=norm, dropout=dropout)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch, norm=norm, dropout=dropout)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        dy = x2.shape[2] - x1.shape[2]
        dx = x2.shape[3] - x1.shape[3]
        x1 = F.pad(x1, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class SpectralBandFilter(nn.Module):
    """Learnable global spectral filter applied at the bottleneck (FFT).

    The response is a sum of K Gaussian radial bands with per-channel complex
    gains: ``1 + sum_k g_{c,k} exp(-(r - mu_k)^2 / (2 sigma_k^2))`` where
    ``r`` is the radial frequency in units of Nyquist.  Centres/widths are
    shared across channels, gains are per channel, so the block adds only
    ``2*C*K + 2K`` parameters.  It starts as the identity (gains = 0) and is
    size-agnostic: the radial grid is rebuilt from the actual feature shape.
    Global multiplicative modulation in the Fourier domain is a circular
    convolution with a learned kernel, i.e. an explicitly global operator.
    """

    def __init__(self, channels: int, n_bands: int = 8):
        super().__init__()
        if channels < 1 or n_bands < 1:
            raise ValueError("channels and n_bands must be positive")
        self.channels = int(channels)
        self.n_bands = int(n_bands)
        init = torch.linspace(0.05, 0.95, self.n_bands).clamp(1e-4, 1 - 1e-4)
        self.center_logits = nn.Parameter(torch.logit(init))
        self.log_widths = nn.Parameter(torch.full((self.n_bands,), math.log(0.12)))
        self.gain_real = nn.Parameter(torch.zeros(self.channels, self.n_bands))
        self.gain_imag = nn.Parameter(torch.zeros(self.channels, self.n_bands))

    def response(self, h: int, w: int, device, dtype) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, dtype=dtype, device=device)[:, None]
        fx = torch.fft.rfftfreq(w, dtype=dtype, device=device)[None, :]
        r = torch.sqrt(fy ** 2 + fx ** 2) * 2.0  # Nyquist == 1
        centres = torch.sigmoid(self.center_logits)
        widths = torch.exp(self.log_widths).clamp_min(1e-3)
        basis = torch.exp(-0.5 * ((r[None] - centres[:, None, None]) / widths[:, None, None]) ** 2)
        gain = torch.complex(self.gain_real, self.gain_imag)
        return torch.einsum("ck,kij->cij", gain, basis.to(gain.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        spec = torch.fft.rfft2(x, norm="ortho")
        filt = self.response(h, w, x.device, x.dtype)
        return torch.fft.irfft2(spec * (1.0 + filt)[None], s=(h, w), norm="ortho")


class DirectionalBandFilter(nn.Module):
    """Learnable orientation x radial-frequency spectral filter (FFT, residual).

    Unlike :class:`SpectralBandFilter` (radial only, isotropic), the response
    here is a sum of ``n_bands`` radial Gaussian bands times ``n_orient``
    angular lobes ``((1 + cos(2(theta - theta_k))) / 2) ** angular_power``,
    with per-channel complex gains.  Tube-like (vessel) structures are
    anisotropic, so orientation-selective bands can weight them differently
    from isotropic background.  Starts as the identity (gains = 0) and is
    size-agnostic (the radial/angular grid follows the actual feature shape).
    """

    def __init__(self, channels: int, n_bands: int = 6, n_orient: int = 4,
                 angular_power: float = 2.0):
        super().__init__()
        if channels < 1 or n_bands < 1 or n_orient < 1:
            raise ValueError("channels, n_bands and n_orient must be positive")
        self.channels = int(channels)
        self.n_bands = int(n_bands)
        self.n_orient = int(n_orient)
        self.angular_power = float(angular_power)
        init = torch.linspace(0.05, 0.95, self.n_bands).clamp(1e-4, 1 - 1e-4)
        self.center_logits = nn.Parameter(torch.logit(init))
        self.log_widths = nn.Parameter(torch.full((self.n_bands,), math.log(0.12)))
        n_bases = self.n_bands * self.n_orient
        self.gain_real = nn.Parameter(torch.zeros(self.channels, n_bases))
        self.gain_imag = nn.Parameter(torch.zeros(self.channels, n_bases))

    def response(self, h: int, w: int, device, dtype) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, dtype=dtype, device=device)[:, None]
        fx = torch.fft.rfftfreq(w, dtype=dtype, device=device)[None, :]
        r = torch.sqrt(fy ** 2 + fx ** 2) * 2.0  # Nyquist == 1
        theta = torch.atan2(fy, fx)  # (H, W2)
        centres = torch.sigmoid(self.center_logits)
        widths = torch.exp(self.log_widths).clamp_min(1e-3)
        radial = torch.exp(-0.5 * ((r[None] - centres[:, None, None]) / widths[:, None, None]) ** 2)
        # undirected orientation: lobes repeat every pi; theta_k over [0, pi)
        theta_k = torch.arange(self.n_orient, dtype=dtype, device=device) * (math.pi / self.n_orient)
        ang = ((1.0 + torch.cos(2.0 * (theta[None] - theta_k[:, None, None]))) * 0.5) ** self.angular_power
        basis = (radial[:, None] * ang[None]).reshape(self.n_bands * self.n_orient, h, -1)
        gain = torch.complex(self.gain_real, self.gain_imag)
        return torch.einsum("ck,kij->cij", gain, basis.to(gain.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        spec = torch.fft.rfft2(x, norm="ortho")
        filt = self.response(h, w, x.device, x.dtype)
        return torch.fft.irfft2(spec * (1.0 + filt)[None], s=(h, w), norm="ortho")


class PhysicalBandScaleFilter(nn.Module):
    """Scale-conditioned spectral band filter defined in physical frequency coordinates.

    A physical filter band centred at angular frequency c (normalised by reference
    density rho_0) maps to normalised pixel radial frequency r via r = c / k, where
    k = ppd / rho_0 is the angular sampling density ratio (image magnification
    relative to the reference grid).  Hence basis responses are evaluated at k*r:

        H_k(c*r_grid, theta) = sum_{b,d} G_{c,(b,d)} * Psi_{b,d}(k * r, theta)

    Multiplication by k shifts a passband peak at r_c to pixel frequency r_c / k
    (Fourier scaling property).  Complex per-channel gains G start at 0 so the
    module is an exact identity mapping at initialisation, and parameters are
    independent of k (shared physical filter family for all cameras).
    """

    def __init__(self, channels: int, n_bands: int = 6, n_orient: int = 4,
                 angular_power: float = 2.0):
        super().__init__()
        if channels < 1 or n_bands < 1 or n_orient < 1:
            raise ValueError("channels, n_bands and n_orient must be positive")
        self.channels = int(channels)
        self.n_bands = int(n_bands)
        self.n_orient = int(n_orient)
        self.angular_power = float(angular_power)
        init = torch.linspace(0.05, 0.85, self.n_bands).clamp(1e-4, 1 - 1e-4)
        self.center_logits = nn.Parameter(torch.logit(init))
        self.log_widths = nn.Parameter(torch.full((self.n_bands,), math.log(0.12)))
        n_bases = self.n_bands * self.n_orient
        self.gain_real = nn.Parameter(torch.zeros(self.channels, n_bases))
        self.gain_imag = nn.Parameter(torch.zeros(self.channels, n_bases))

    def response(self, h: int, w: int, b: int, k: torch.Tensor, device, dtype) -> torch.Tensor:
        fy = torch.fft.fftfreq(h, device=device, dtype=dtype)[:, None]
        fx = torch.fft.rfftfreq(w, device=device, dtype=dtype)[None, :]
        r = torch.sqrt(fy ** 2 + fx ** 2) * 2.0  # Nyquist == 1, [H, W2]
        theta = torch.atan2(fy, fx)
        k_vec = k.reshape(b).to(device=device, dtype=dtype)
        kr = k_vec[:, None, None, None] * r[None, None, :, :]  # [B, 1, H, W2]
        centres = torch.sigmoid(self.center_logits).to(device=device, dtype=dtype)[None, :, None, None, None]
        widths = torch.exp(self.log_widths).clamp_min(1e-3).to(device=device, dtype=dtype)[None, :, None, None, None]
        radial = torch.exp(-0.5 * ((kr[:, :, None] - centres) / widths) ** 2)  # [B, n_bands, H, W2]
        theta_k = torch.arange(self.n_orient, device=device, dtype=dtype) * (math.pi / self.n_orient)
        ang = ((1.0 + torch.cos(2.0 * (theta[None] - theta_k[:, None, None]))) * 0.5) ** self.angular_power
        basis = (radial[:, :, None] * ang[None, None]).reshape(b, self.n_bands * self.n_orient, h, -1)
        return basis

    def forward(self, x: torch.Tensor, k: torch.Tensor | None = None) -> torch.Tensor:
        b, c, h, w = x.shape
        if k is None:
            k = torch.ones((b,), device=x.device, dtype=torch.float32)
        xf = x.float()
        spec = torch.fft.rfft2(xf, norm="ortho")
        basis = self.response(h, w, b, k, x.device, torch.float32)
        gain = torch.complex(self.gain_real.float(), self.gain_imag.float())  # [C, K]
        filt = torch.einsum("ck,bkhw->bchw", gain, basis.to(dtype=gain.dtype))  # complex [B, C, H, W2]
        out = torch.fft.irfft2(spec * (1.0 + filt), s=(h, w), norm="ortho")
        return out.to(x.dtype)


class UNet(nn.Module):
    """5-level U-Net; output is raw logits [N, out_channels, H, W]."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1, *, base_channels: int = 64,
                 dropout: float = 0.0, norm: str = "bn", up_mode: str = "deconv",
                 down: str = "maxpool", spectral_filter: str = "none", n_bands: int = 8,
                 directional_filter: str = "none", phys_band_filter: str = "none",
                 phys_n_bands: int = 6, phys_n_orient: int = 4):
        super().__init__()
        if up_mode not in ("deconv", "bilinear"):
            raise ValueError(f"unsupported up_mode {up_mode!r}")
        if down not in ("maxpool", "blurpool", "dwt"):
            raise ValueError(f"unsupported down {down!r}")
        if spectral_filter not in ("none", "band"):
            raise ValueError(f"unsupported spectral_filter {spectral_filter!r}")
        if directional_filter not in ("none", "x1", "x2"):
            raise ValueError(f"unsupported directional_filter {directional_filter!r}")
        if phys_band_filter not in ("none", "x1", "x12", "x123"):
            raise ValueError(f"unsupported phys_band_filter {phys_band_filter!r}")
        if base_channels < 1:
            raise ValueError("base_channels must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        c = int(base_channels)
        bilinear = up_mode == "bilinear"
        factor = 2 if bilinear else 1
        kw = {"norm": norm, "dropout": dropout}
        dkw = {**kw, "down": down}
        self.inc = DoubleConv(in_channels, c, **kw)
        self.down1 = Down(c, 2 * c, **dkw)
        self.down2 = Down(2 * c, 4 * c, **dkw)
        self.down3 = Down(4 * c, 8 * c, **dkw)
        self.down4 = Down(8 * c, 16 * c // factor, **dkw)
        self.sf = SpectralBandFilter(16 * c // factor, n_bands) if spectral_filter == "band" else None
        self.df_x1 = DirectionalBandFilter(c) if directional_filter == "x1" else None
        self.df_x2 = DirectionalBandFilter(2 * c) if directional_filter == "x2" else None
        # Attribute name `pbf` is kept for x1 so existing M1 checkpoints load strictly.
        self.pbf = PhysicalBandScaleFilter(c, phys_n_bands, phys_n_orient) if phys_band_filter in ("x1", "x12", "x123") else None
        self.pbf_x2 = PhysicalBandScaleFilter(2 * c, phys_n_bands, phys_n_orient) if phys_band_filter in ("x12", "x123") else None
        self.pbf_x3 = PhysicalBandScaleFilter(4 * c, phys_n_bands, phys_n_orient) if phys_band_filter == "x123" else None
        self.up1 = Up(16 * c, 8 * c // factor, bilinear=bilinear, **kw)
        self.up2 = Up(8 * c, 4 * c // factor, bilinear=bilinear, **kw)
        self.up3 = Up(4 * c, 2 * c // factor, bilinear=bilinear, **kw)
        self.up4 = Up(2 * c, c, bilinear=bilinear, **kw)
        self.outc = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, k: torch.Tensor | None = None) -> torch.Tensor:
        x1 = self.inc(x)
        if self.pbf is not None:
            x1 = self.pbf(x1, k=k)
        s1 = self.df_x1(x1) if self.df_x1 is not None else x1
        x2 = self.down1(x1)
        if self.pbf_x2 is not None:
            # stride s=2 feature grid: physical band shifts by k_eff = k / s
            x2 = self.pbf_x2(x2, k=(k / 2.0 if k is not None else None))
        s2 = self.df_x2(x2) if self.df_x2 is not None else x2
        x3 = self.down2(x2)
        if self.pbf_x3 is not None:
            # stride s=4 feature grid: k_eff = k / 4
            x3 = self.pbf_x3(x3, k=(k / 4.0 if k is not None else None))
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        if self.sf is not None:
            x5 = self.sf(x5)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)
        return self.outc(x)


_ALLOWED_KEYS = ("in_channels", "out_channels", "base_channels", "dropout", "norm", "up_mode", "down",
                 "spectral_filter", "n_bands", "directional_filter", "phys_band_filter",
                 "phys_n_bands", "phys_n_orient")


@register("unet")
def _build_unet(params: dict) -> nn.Module:
    unknown = sorted(set(params) - set(_ALLOWED_KEYS))
    if unknown:
        raise ValueError(f"unet: unknown params {unknown}; allowed {list(_ALLOWED_KEYS)}")
    return UNet(**params)
