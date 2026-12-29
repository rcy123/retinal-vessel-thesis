"""Train all frozen F04 heads with the same DRIVE OOF patch schedule."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from fusion_model import (
    FIXED_SIGMA, SEED, TRAIN_ARMS, FeatureMaps, FusionHead, blur, make_features,
    prepare_green, validate_formulas,
)

HERE = Path(__file__).resolve().parent
DEVELOPMENT_IDS = tuple(str(i) for i in range(21, 41))
SIMULATED_KS = (1.44, 1.96, 2.56)
PATCH = 128
BATCH = 8
STEPS = 500
LEARNING_RATE = 0.003


@dataclass(frozen=True)
class SourcePair:
    image_id: str
    k: float
    maps: FeatureMaps
    low_k: np.ndarray
    high_k: np.ndarray
    gt: np.ndarray
    fov: np.ndarray
    positions: np.ndarray


@dataclass(frozen=True)
class Crop:
    pair_index: int
    y: int
    x: int
    flip_y: bool
    flip_x: bool


def sha256(path: Path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def eligible_positions(fov):
    """Select top-left corners of full-size patches with at least half FOV."""
    integral = cv2.integral(fov.astype(np.uint8), sdepth=cv2.CV_32S)
    inside = (
        integral[PATCH:, PATCH:] - integral[:-PATCH, PATCH:]
        - integral[PATCH:, :-PATCH] + integral[:-PATCH, :-PATCH]
    )
    positions = np.argwhere(inside >= PATCH * PATCH // 2)
    if not len(positions):
        raise ValueError("An input FOV has no eligible patches.")
    return positions


def load_source(source: Path):
    pairs = []
    fingerprints = {}
    for image_id in DEVELOPMENT_IDS:
        path = source / f"{image_id}.npz"
        fingerprints[path.name] = sha256(path)
        with np.load(path, allow_pickle=False) as data:
            a, b, rgb = data["a"], data["b"], data["rgb"]
            gt, fov, ks = data["gt"], data["fov"], data["ks"]
        if a.dtype != np.float16 or b.dtype != np.float16 or a.shape != b.shape:
            raise ValueError(f"Expected congruent FP16 probability maps in {path.name}.")
        if gt.dtype != bool or fov.dtype != bool or gt.ndim != 2 or gt.shape != fov.shape:
            raise ValueError(f"Expected congruent boolean GT and FOV in {path.name}.")
        if a.shape != (len(SIMULATED_KS), *gt.shape) or not np.allclose(ks, SIMULATED_KS, atol=1e-7, rtol=0):
            raise ValueError(f"Unexpected simulated scales or dimensions in {path.name}.")
        if not gt.any() or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Empty reference or non-finite probabilities in {path.name}.")
        if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
            raise ValueError(f"Probabilities outside [0, 1] in {path.name}.")
        positions = eligible_positions(fov)
        green = prepare_green(rgb)
        for ii, k in enumerate(SIMULATED_KS):
            maps = make_features(a[ii], b[ii], FIXED_SIGMA, green=green)
            low_k = blur(maps.delta, k)
            pairs.append(SourcePair(image_id, k, maps, low_k, maps.delta - low_k, gt, fov, positions))
    return pairs, fingerprints


def sample_schedule(pairs):
    rng = np.random.default_rng(SEED)
    schedule = []
    for _ in range(STEPS):
        batch = []
        for _ in range(BATCH):
            pair_index = int(rng.integers(len(pairs)))
            positions = pairs[pair_index].positions
            y, x = positions[rng.integers(len(positions))]
            flip_y, flip_x = rng.integers(2, size=2)
            batch.append(Crop(pair_index, int(y), int(x), bool(flip_y), bool(flip_x)))
        schedule.append(batch)
    return schedule


def save_schedule(path, schedule, pairs):
    with path.open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(("step", "slot", "image_id", "k", "top", "left", "flip_y", "flip_x"))
        for step, batch in enumerate(schedule, 1):
            for slot, crop in enumerate(batch, 1):
                pair = pairs[crop.pair_index]
                writer.writerow((step, slot, pair.image_id, pair.k, crop.y, crop.x, int(crop.flip_y), int(crop.flip_x)))
    return sha256(path)


def pack_batch(pairs, crops, head, buffer):
    channels = head.input_channels
    for slot, crop in enumerate(crops):
        pair = pairs[crop.pair_index]
        ys = slice(crop.y, crop.y + PATCH)
        xs = slice(crop.x, crop.x + PATCH)
        flips = (slice(None, None, -1 if crop.flip_y else 1), slice(None, None, -1 if crop.flip_x else 1))

        def patch(image):
            return image[..., ys, xs][(..., *flips)]

        current = buffer[slot]
        current[:channels] = patch(pair.maps.inputs[:channels])
        current[channels] = patch(pair.maps.delta)
        if head.uses_bands:
            low, high = (pair.low_k, pair.high_k) if head.arm == "physical" else (pair.maps.low, pair.maps.high)
            current[channels + 1] = patch(low)
            current[channels + 2] = patch(high)
        current[-2] = patch(pair.gt)
        current[-1] = patch(pair.fov)


def fusion_loss(raw, gt, fov):
    score = raw.clamp(1e-6, 1 - 1e-6)
    bce = (F.binary_cross_entropy(score, gt, reduction="none") * fov).sum() / fov.sum()
    pred_mass = (score * fov).sum()
    true = gt * fov
    soft_dice_loss = 1 - (2 * (score * true).sum() + 1) / (pred_mass + true.sum() + 1)
    return (bce + soft_dice_loss) * 0.5, bce, soft_dice_loss


def state_digest(head):
    digest = hashlib.sha256()
    for name, tensor in head.state_dict().items():
        digest.update(name.encode("utf8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_arm(arm, device, pairs, schedule, schedule_hash, output):
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    head = FusionHead(arm)
    initial = state_digest(head)
    head = head.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=LEARNING_RATE)
    channels = head.input_channels
    extra = 5 if head.uses_bands else 3
    buffer = np.empty((BATCH, channels + extra, PATCH, PATCH), dtype=np.float32)
    history = torch.empty((STEPS, 3), dtype=torch.float32, device=device)
    for i, crops in enumerate(schedule):
        pack_batch(pairs, crops, head, buffer)
        batch = torch.from_numpy(buffer).to(device)
        opt.zero_grad(set_to_none=True)
        low = batch[:, channels + 1:channels + 2] if head.uses_bands else None
        high = batch[:, channels + 2:channels + 3] if head.uses_bands else None
        raw, _, _ = head(batch[:, :channels], batch[:, 2:3], batch[:, channels:channels + 1], low, high)
        loss, bce, dice = fusion_loss(raw, batch[:, -2:-1], batch[:, -1:])
        loss.backward()
        opt.step()
        history[i] = torch.stack((loss.detach(), bce.detach(), dice.detach()))
    if gpu:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if gpu else None
    history = history.cpu().numpy()
    if not np.isfinite(history).all() or not all(torch.isfinite(p).all().item() for p in head.parameters()):
        raise ValueError(f"Non-finite loss or model parameters in {arm}.")
    params = sum(p.numel() for p in head.parameters())
    checkpoint = output / "checkpoints" / f"{arm}.pt"
    torch.save({
        "arm": arm, "seed": SEED, "step": STEPS, "batch_sequence_sha256": schedule_hash,
        "state_dict": head.cpu().state_dict(),
    }, checkpoint)
    result = {
        "arm": arm, "step": STEPS, "parameters": params, "seconds": elapsed,
        "peak_cuda_allocated_bytes": peak, "initial_state_sha256": initial,
        "checkpoint_sha256": sha256(checkpoint), "batch_sequence_sha256": schedule_hash,
        "first_loss": float(history[0, 0]), "last_loss": float(history[-1, 0]),
    }
    return result, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / ".cache" / "source")
    parser.add_argument("--output", type=Path, default=HERE / ".cache" / "training")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training was requested but CUDA is unavailable.")
    validate_formulas()
    print("F04 formula checks passed", flush=True)

    start = time.perf_counter()
    pairs, fingerprints = load_source(args.source)
    schedule = sample_schedule(pairs)
    prepare_s = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "checkpoints").mkdir()
    schedule_hash = save_schedule(args.output / "batches.csv", schedule, pairs)
    print(f"Prepared {len(pairs)} OOF pairs in {prepare_s:.2f}s (batch sequence {schedule_hash[:12]})", flush=True)

    results = []
    with (args.output / "losses.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(("arm", "step", "loss", "bce", "soft_dice_loss"))
        for arm in TRAIN_ARMS:
            summary, history = train_arm(arm, device, pairs, schedule, schedule_hash, args.output)
            writer.writerows((arm, i, *map(float, row)) for i, row in enumerate(history, 1))
            file.flush()
            results.append(summary)
            print(f"{arm}: {summary['first_loss']:.6f} to {summary['last_loss']:.6f}, {summary['seconds']:.2f}s", flush=True)

    audit = {
        "seed": SEED, "steps": STEPS, "batch_size": BATCH, "patch_size": PATCH,
        "min_fov_fraction": 0.5, "learning_rate": LEARNING_RATE, "optimizer": "Adam (default betas)",
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "numpy": np.__version__, "opencv": cv2.__version__,
        "fp32": True, "deterministic_algorithms": True, "simulated_k": SIMULATED_KS,
        "fixed_sigma": FIXED_SIGMA, "source_images": list(DEVELOPMENT_IDS), "source_pairs": len(pairs),
        "source_cache_sha256": fingerprints, "source_features_seconds": prepare_s,
        "batch_sequence_sha256": schedule_hash, "losses_sha256": sha256(args.output / "losses.csv"),
        "code_sha256": {name: sha256(HERE / name) for name in ("fusion_model.py", "train.py")},
        "arms": results,
    }
    (args.output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(f"Completed frozen training: {args.output}", flush=True)


if __name__ == "__main__":
    main()
