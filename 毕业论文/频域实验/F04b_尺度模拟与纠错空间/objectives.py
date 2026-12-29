"""Replay the F04 patch objective for three fixed predictors. No model training."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

F04 = Path(__file__).resolve().parent.parent / "F04_自适应频域融合"
sys.path.insert(0, str(F04))
from train import BATCH, DEVELOPMENT_IDS, PATCH, SIMULATED_KS, STEPS, fusion_loss, sha256

SIMULATIONS = ("down", "native", "up")
FIELDS = tuple(a + suffix for a in ("A", "B", "M") for suffix in ("", "_bce", "_dice_loss"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def schedule():
    path = F04 / "results/training_batches.csv"
    audit = json.loads((F04 / "results/training_audit.json").read_text(encoding="utf-8"))
    if sha256(path) != audit["batch_sequence_sha256"]:
        raise ValueError("Changed F04 crop schedule")
    rows = read_rows(path)
    if len(rows) != STEPS * BATCH:
        raise ValueError("Incomplete F04 crop schedule")
    crops = []
    for i, row in enumerate(rows):
        if (int(row["step"]), int(row["slot"])) != (i // BATCH + 1, i % BATCH + 1):
            raise ValueError("F04 crops are out of sequence")
        y, x = int(row["top"]), int(row["left"])
        box = (slice(y, y + PATCH), slice(x, x + PATCH))
        flips = tuple(slice(None, None, -1 if int(row[k]) else 1) for k in ("flip_y", "flip_x"))
        crops.append((row["image_id"], SIMULATED_KS.index(float(row["k"])), box, flips))
    return crops


def load_views(cache):
    views = {}
    for sid in DEVELOPMENT_IDS:
        with np.load(cache / f"{sid}.npz", allow_pickle=False) as source:
            a, b, gt, fov = (source[key] for key in ("a", "b", "gt", "fov"))
            if not np.allclose(source["ks"], SIMULATED_KS, rtol=0, atol=1e-7):
                raise ValueError(f"Unexpected scales for {sid}")
        expected = (len(SIMULATIONS), len(SIMULATED_KS), *gt.shape)
        if gt.ndim != 2 or gt.shape != fov.shape or gt.dtype != bool or fov.dtype != bool:
            raise ValueError(f"Invalid mask or FOV for {sid}")
        if any(view.shape != expected or view.dtype != np.float16 for view in (a, b)):
            raise ValueError(f"Invalid prediction cache for {sid}")
        views[sid] = (a, b, gt, fov)
    return views


@torch.inference_mode()
def replay(cache: Path) -> list[dict]:
    """Return 500 batch observations per simulation, checked against the F04 replay."""
    crops = schedule()
    baseline = read_rows(F04 / "posthoc/objective.csv")
    if [int(r["batch"]) for r in baseline] != list(range(1, STEPS + 1)):
        raise ValueError("Invalid F04 baseline order or count")
    reference = np.array([[float(row[key]) for key in FIELDS] for row in baseline])
    views = load_views(cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    buffer = np.empty((BATCH, 5, PATCH, PATCH), dtype=np.float32)
    losses = torch.empty((STEPS, len(FIELDS)), device=device, dtype=torch.float32)
    rows = []
    for index, name in enumerate(SIMULATIONS):
        for step in range(STEPS):
            for slot in range(BATCH):
                sid, k, box, flips = crops[step * BATCH + slot]
                a, b, gt, fov = views[sid]
                sample = buffer[slot]
                sample[0] = a[index, k][box][flips]
                sample[1] = b[index, k][box][flips]
                sample[2] = (sample[0] + sample[1]) * np.float32(0.5)
                sample[3] = gt[box][flips]
                sample[4] = fov[box][flips]
            batch = torch.from_numpy(buffer).to(device)
            losses[step] = torch.stack([
                term for j in range(3)
                for term in fusion_loss(batch[:, j:j+1], batch[:, 3:4], batch[:, 4:5])
            ])
        values = losses.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite loss in {name}")
        if name == "down":
            error = np.abs(values - reference).max()
            if not error < 1e-6:
                raise ValueError(f"F04 batch objective mismatch, max absolute error {error}")
        for i, entries in enumerate(values.tolist(), 1):
            rows.append(dict(simulation=name, batch=i, **dict(zip(FIELDS, entries))))
    return rows
