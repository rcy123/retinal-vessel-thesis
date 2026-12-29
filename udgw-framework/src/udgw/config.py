"""Typed, strict experiment configuration.

One experiment is described by exactly one JSON file.  Unknown keys are
rejected instead of silently ignored, so an experiment's semantics can never
hide in an argparse default or in an unreviewed extra argument.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import typing
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    """Raised when a configuration is malformed or internally inconsistent."""


@dataclass
class SplitConfig:
    strategy: str = "subject"  # "image" | "subject"
    val_fraction: float = 0.2
    split_seed: int = 3407
    n_folds: int = 1  # >1 enables out-of-fold cross-validation; val_fraction unused
    fold: int = 0


@dataclass
class ModelConfig:
    name: str = "unet"
    params: dict = field(default_factory=dict)


@dataclass
class LossConfig:
    name: str = "bce"  # "bce" | "dice" | "bce_dice" | "bce_dice_band" | "bce_dice_spec"
    dice_weight: float = 1.0
    # weight of the level-1 Haar detail residual loss (only for bce_dice_band)
    band_weight: float = 0.0
    # weight of the band-normalized spectral magnitude loss (only for bce_dice_spec)
    spec_weight: float = 0.0


@dataclass
class OptimConfig:
    name: str = "adam"  # "adam" | "adamw" | "sgd"
    lr: float = 5e-4
    weight_decay: float = 1e-5
    grad_clip: float = 0.0


@dataclass
class ScheduleConfig:
    name: str = "cosine"  # "cosine" | "constant"
    unit: str = "update"  # "update" | "epoch"
    eta_min: float = 1e-6
    warmup_updates: int = 0


@dataclass
class TrainConfig:
    epochs: int = 40
    patches_per_epoch: int = 16000
    batch_size: int = 32
    grad_accum: int = 2
    amp: bool = False
    num_workers: int = 0
    early_stop_patience: int = 10  # 0 disables early stopping
    ema_decay: float = 0.0  # 0 disables EMA
    deterministic: bool = True
    save_every: int = 10
    init_from: str | None = None


@dataclass
class PatchConfig:
    size: int = 128
    foreground_fraction: float = 0.0
    augment: bool = True


@dataclass
class PreprocessConfig:
    """Hyperparameters of the FOV-only preprocessing fitted on the training split.

    The fitted statistics (mean / std / z-clip bounds) are data-derived and live
    in ``PreprocessState``, not here.
    """

    mode: str = "rgb"  # "rgb" | "green" | "gray"
    clahe_clip: float = 3.0
    clahe_tile: int = 16
    gamma: float = 1.5


@dataclass
class FreqAugConfig:
    """Frequency-domain augmentation applied to training patches.

    ``hf_boost``: with probability ``probability`` the patch is
    ``clip(x + alpha * (x - lowpass(x)), 0, 1)`` with alpha drawn uniformly in
    ``[0, alpha_max]``.  It emphasises the high-pass residual (fine vessels and
    edges) without touching the low-frequency background.  Input to this stage
    is the preprocessed image in [0, 1] (see ``apply_preprocessor``).
    """

    mode: str = "none"  # "none" | "hf_boost"
    probability: float = 0.5
    lp_sigma: float = 2.0
    alpha_max: float = 1.0


@dataclass
class ScaleAugConfig:
    """Random isotropic spatial-scale augmentation on training patches.

    ``uniform``: for each training patch independently draw an image scale factor
    ``s ~ Uniform(scale_min, scale_max)`` around the patch centre; an output patch
    of side ``P`` is sampled from a source window of side ``P/s`` of the full
    preprocessed training image (bilinear image interpolation, nearest-neighbour
    label interpolation).  ``s < 1`` zooms out (vessels become narrower in pixels,
    simulating a smaller px/deg), ``s > 1`` zooms in.
    """

    mode: str = "none"  # "none" | "uniform"
    scale_min: float = 0.3
    scale_max: float = 1.6


@dataclass
class CaliberConfig:
    """Definition of the vessel-caliber layers used by the stratified metrics.

    ``pixel_size_um`` is the acquisition spacing of the dataset, to be taken
    from its own documentation.  Leave it null to keep thresholds in pixels
    (comparable only within one dataset); set it to interpret ``thin_max`` /
    ``mid_max`` as micrometres, which is what makes layers comparable across
    datasets acquired at different resolutions.  No spacing is assumed.
    """

    pixel_size_um: float | None = None
    thin_max: float = 3.0
    mid_max: float = 6.0
    region_dilate: int = 2  # always pixels: a tolerance on the image grid

    def metric_kwargs(self) -> dict:
        return {"thin_max": self.thin_max, "mid_max": self.mid_max,
                "region_dilate": self.region_dilate, "pixel_size_um": self.pixel_size_um}

    def describe(self) -> dict:
        """Self-describing record of what the layer columns mean."""
        return {"unit": "um" if self.pixel_size_um is not None else "px",
                "pixel_size_um": self.pixel_size_um, "thin_max": self.thin_max,
                "mid_max": self.mid_max, "region_dilate_px": self.region_dilate}


@dataclass
class InferConfig:
    patch_size: int = 128
    stride: int = 64
    batch_size: int = 16
    amp: bool = False


@dataclass
class SelectConfig:
    metric: str = "macro_auc"  # "macro_auc" | "macro_f1" | "macro_cl_dice"
    threshold: float = 0.5


@dataclass
class RunConfig:
    name: str = "run"
    seed: int = 1
    dataset: str = "DRIVE"
    data_root: str | None = None  # defaults to $UDGW_DATA_ROOT
    output_dir: str = "runs"
    protocol_dir: str | None = None  # defaults to $UDGW_PROTOCOL_DIR or <output_dir>/protocol
    split: SplitConfig = field(default_factory=SplitConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    freq_aug: FreqAugConfig = field(default_factory=FreqAugConfig)
    scale_aug: ScaleAugConfig = field(default_factory=ScaleAugConfig)
    caliber: CaliberConfig = field(default_factory=CaliberConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    patch: PatchConfig = field(default_factory=PatchConfig)
    infer: InferConfig = field(default_factory=InferConfig)
    select: SelectConfig = field(default_factory=SelectConfig)

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_dict(cls, data: dict) -> "RunConfig":
        return _build(cls, data, "config")

    @classmethod
    def load(cls, path: str | os.PathLike) -> "RunConfig":
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"Config file not found: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Config file is not valid JSON ({path}): {exc}") from exc
        cfg = cls.from_dict(data)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        # Default-valued blocks are omitted so config hashes written before
        # cross-validation and configurable preprocessing existed stay valid
        # audit keys. Nothing is lost: the realised split and preprocessing are
        # always recorded in the checkpoint's split / preprocess_state.
        if out["split"]["n_folds"] == 1:
            del out["split"]["n_folds"], out["split"]["fold"]
        if out["preprocess"] == dataclasses.asdict(PreprocessConfig()):
            del out["preprocess"]
        if out["freq_aug"] == dataclasses.asdict(FreqAugConfig()):
            del out["freq_aug"]
        if out["scale_aug"] == dataclasses.asdict(ScaleAugConfig()):
            del out["scale_aug"]
        if out["loss"].get("band_weight") == 0.0:
            del out["loss"]["band_weight"]
        if out["loss"].get("spec_weight") == 0.0:
            del out["loss"]["spec_weight"]
        if out["caliber"] == dataclasses.asdict(CaliberConfig()):
            del out["caliber"]
        return out

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------- validation
    def validate(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("name must be a non-empty string")
        if self.seed < 0:
            raise ConfigError("seed must be non-negative")
        if self.dataset not in DATASETS:
            raise ConfigError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        s = self.split
        if s.strategy not in ("image", "subject"):
            raise ConfigError("split.strategy must be 'image' or 'subject'")
        if not 0.0 < s.val_fraction < 1.0:
            raise ConfigError("split.val_fraction must be in (0, 1)")
        if s.n_folds < 1:
            raise ConfigError("split.n_folds must be >= 1")
        if not 0 <= s.fold < s.n_folds:
            raise ConfigError(f"split.fold must be in [0, {s.n_folds}), got {s.fold}")
        p = self.preprocess
        if p.mode not in ("rgb", "green", "gray"):
            raise ConfigError("preprocess.mode must be rgb, green or gray")
        if p.clahe_clip <= 0:
            raise ConfigError("preprocess.clahe_clip must be positive")
        if p.clahe_tile < 1:
            raise ConfigError("preprocess.clahe_tile must be >= 1")
        if p.gamma <= 0:
            raise ConfigError("preprocess.gamma must be positive")
        fa = self.freq_aug
        if fa.mode not in ("none", "hf_boost"):
            raise ConfigError("freq_aug.mode must be none or hf_boost")
        if not 0.0 <= fa.probability <= 1.0:
            raise ConfigError("freq_aug.probability must be in [0, 1]")
        if fa.lp_sigma <= 0:
            raise ConfigError("freq_aug.lp_sigma must be positive")
        if fa.alpha_max < 0:
            raise ConfigError("freq_aug.alpha_max must be non-negative")
        sa = self.scale_aug
        if sa.mode not in ("none", "uniform"):
            raise ConfigError("scale_aug.mode must be none or uniform")
        if not 0.05 <= sa.scale_min <= sa.scale_max <= 20.0:
            raise ConfigError("scale_aug requires 0.05 <= scale_min <= scale_max <= 20")
        c = self.caliber
        if c.pixel_size_um is not None and c.pixel_size_um <= 0:
            raise ConfigError("caliber.pixel_size_um must be positive when set")
        if not 0 < c.thin_max < c.mid_max:
            raise ConfigError("caliber requires 0 < thin_max < mid_max")
        if c.region_dilate < 0:
            raise ConfigError("caliber.region_dilate must be >= 0")
        t = self.train
        if t.epochs < 1 or t.patches_per_epoch < 1 or t.batch_size < 1 or t.grad_accum < 1:
            raise ConfigError("train.epochs/patches_per_epoch/batch_size/grad_accum must be positive")
        if t.patches_per_epoch % (t.batch_size * t.grad_accum) != 0:
            raise ConfigError(
                "train.patches_per_epoch must be divisible by batch_size * grad_accum "
                f"({t.patches_per_epoch} % {t.batch_size * t.grad_accum} != 0)"
            )
        if t.amp and self.infer.amp is not None and not isinstance(t.amp, bool):
            raise ConfigError("train.amp must be a boolean")
        if not 0.0 <= t.ema_decay < 1.0:
            raise ConfigError("train.ema_decay must be in [0, 1)")
        if t.early_stop_patience < 0:
            raise ConfigError("train.early_stop_patience must be >= 0")
        if t.save_every < 1:
            raise ConfigError("train.save_every must be >= 1")
        if t.num_workers < 0:
            raise ConfigError("train.num_workers must be >= 0")
        if not 0.0 <= self.patch.foreground_fraction <= 1.0:
            raise ConfigError("patch.foreground_fraction must be in [0, 1]")
        if self.patch.size < 8:
            raise ConfigError("patch.size must be >= 8")
        inf = self.infer
        if inf.patch_size < 8 or inf.stride < 1 or inf.batch_size < 1:
            raise ConfigError("infer.patch_size/stride/batch_size must be positive")
        if self.loss.name not in ("bce", "dice", "bce_dice", "bce_dice_band", "bce_dice_spec"):
            raise ConfigError("loss.name must be one of bce, dice, bce_dice, bce_dice_band, bce_dice_spec")
        if self.loss.dice_weight <= 0:
            raise ConfigError("loss.dice_weight must be positive")
        if self.loss.band_weight < 0:
            raise ConfigError("loss.band_weight must be non-negative")
        if self.loss.name == "bce_dice_band" and self.loss.band_weight <= 0:
            raise ConfigError("loss.band_weight must be positive for bce_dice_band")
        if self.loss.spec_weight < 0:
            raise ConfigError("loss.spec_weight must be non-negative")
        if self.loss.name == "bce_dice_spec" and self.loss.spec_weight <= 0:
            raise ConfigError("loss.spec_weight must be positive for bce_dice_spec")
        if self.optim.name not in ("adam", "adamw", "sgd"):
            raise ConfigError("optim.name must be one of adam, adamw, sgd")
        if self.optim.lr <= 0 or self.optim.weight_decay < 0 or self.optim.grad_clip < 0:
            raise ConfigError("optim.lr must be positive; weight_decay and grad_clip non-negative")
        sc = self.schedule
        if sc.name not in ("cosine", "constant") or sc.unit not in ("update", "epoch"):
            raise ConfigError("schedule.name must be cosine|constant and unit update|epoch")
        if sc.eta_min < 0 or sc.warmup_updates < 0:
            raise ConfigError("schedule.eta_min and warmup_updates must be non-negative")
        if not 0.0 < self.select.threshold < 1.0:
            raise ConfigError("select.threshold must be in (0, 1)")
        if self.select.metric not in ("macro_auc", "macro_f1", "macro_cl_dice"):
            raise ConfigError("select.metric must be macro_auc, macro_f1 or macro_cl_dice")
        if not isinstance(self.model.params, dict):
            raise ConfigError("model.params must be an object")

    # ------------------------------------------------------------- resolved paths
    def resolve_data_root(self) -> Path:
        root = self.data_root or os.environ.get("UDGW_DATA_ROOT")
        if not root:
            raise ConfigError("data_root is unset: set it in the config or export UDGW_DATA_ROOT")
        return Path(root)

    def resolve_protocol_dir(self) -> Path:
        root = self.protocol_dir or os.environ.get("UDGW_PROTOCOL_DIR")
        if root:
            return Path(root)
        return Path(self.output_dir) / "protocol"

    def resolve_run_dir(self) -> Path:
        base = Path(self.output_dir) / self.name
        # Each fold is a distinct split, and a run directory refuses to mix splits.
        if self.split.n_folds > 1:
            return base / f"fold_{self.split.fold}"
        return base

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


DATASETS = ("DRIVE", "STARE", "CHASEDB1", "HRF")


def _build(cls, data, path: str):
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected an object, got {type(data).__name__}")
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{path}: unknown field(s) {unknown}")
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        t = hints.get(f.name)
        if dataclasses.is_dataclass(t):
            kwargs[f.name] = _build(t, value, f"{path}.{f.name}")
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def load_config(path: str | os.PathLike) -> RunConfig:
    return RunConfig.load(path)
