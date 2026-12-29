"""Post-hoc F04 check of the B-only solution on training batches and target masks."""

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from fusion_model import load_head, predict_full
from prepare import F02, TARGETS, load_target
from train import BATCH, PATCH, Crop, fusion_loss, load_source, pack_batch, sha256

sys.path.insert(0, str(F02))
from mechanism import matched  # noqa: E402


HERE = Path(__file__).resolve().parent


def training_objective(cache, head, audit):
    pairs, hashes = load_source(cache / "source")
    if hashes != audit["source_cache_sha256"]:
        raise ValueError("Source cache has changed")
    index = {(pair.image_id, pair.k): i for i, pair in enumerate(pairs)}
    batch_path = cache / "training" / "batches.csv"
    if sha256(batch_path) != audit["batch_sequence_sha256"]:
        raise ValueError("The archived patch sequence has changed")
    with batch_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != audit["steps"] * BATCH:
        raise ValueError("Incomplete patch sequence")
    buffer = np.empty((BATCH, head.input_channels + 5, PATCH, PATCH), dtype=np.float32)
    results = []
    for offset in range(0, len(rows), BATCH):
        crops = []
        for row in rows[offset:offset + BATCH]:
            crops.append(Crop(index[row["image_id"], float(row["k"])],
                              int(row["top"]), int(row["left"]),
                              bool(int(row["flip_y"])), bool(int(row["flip_x"]))))
        pack_batch(pairs, crops, head, buffer)
        batch = torch.from_numpy(buffer).cuda()
        a, b, mean = batch[:, :1], batch[:, 1:2], batch[:, 2:3]
        raw, _, _ = head(batch[:, :4], mean, batch[:, 4:5], batch[:, 5:6], batch[:, 6:7])
        record = {"batch": offset // BATCH + 1}
        for name, score in (("A", a), ("B", b), ("M", mean), ("band", raw)):
            loss, bce, dice_loss = fusion_loss(score, batch[:, -2:-1], batch[:, -1:])
            record[name] = loss.item()
            record[name + "_bce"] = bce.item()
            record[name + "_dice_loss"] = dice_loss.item()
        results.append(record)
    return results


def target_masks(head):
    rows = []
    for dataset in TARGETS:
        target = load_target(dataset, with_labels=False)
        for i, sid in enumerate(target["ids"]):
            a, b = (target[arm][i].astype(np.float32) for arm in ("a", "b"))
            fov = target["fov"][i]
            score, _ = predict_full(head, a, b, device="cuda")
            mask_b = (b >= 0.5) & fov
            mask_band = (score >= 0.5) & fov
            budget = int(mask_b.sum())
            equal_band, _ = matched(score, fov, budget)
            rows.append(dict(dataset=dataset, image_id=sid, subject=target["subs"][i],
                             fov_pixels=int(fov.sum()), b_positive=budget,
                             mean_abs_diff=float(np.abs(score[fov] - b[fov]).mean()),
                             added=int((mask_band & ~mask_b).sum()),
                             removed=int((mask_b & ~mask_band).sum()),
                             equal_area_different=int((equal_band ^ mask_b).sum())))
    return rows


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--output", type=Path, default=HERE / "posthoc")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    audit = json.loads((args.cache / "training/audit.json").read_text(encoding="utf-8"))
    checkpoint = args.cache / "training/checkpoints/band.pt"
    record = next(arm for arm in audit["arms"] if arm["arm"] == "band")
    if sha256(checkpoint) != record["checkpoint_sha256"]:
        raise ValueError("Unexpected band checkpoint")
    head = load_head(checkpoint, "cuda")
    batches = training_objective(args.cache, head, audit)
    masks = target_masks(head)
    args.output.mkdir(parents=True)
    for name, rows in (("objective", batches), ("mask_changes", masks)):
        with (args.output / f"{name}.csv").open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Mean training objective", {arm: np.mean([row[arm] for row in batches]).item()
                                      for arm in ("A", "B", "M", "band")})
    print("B loss < M loss", sum(row["B"] < row["M"] for row in batches), "/", len(batches))
    for dataset in TARGETS:
        records = [row for row in masks if row["dataset"] == dataset]
        print(dataset, {key: sum(row[key] for row in records)
                        for key in ("fov_pixels", "b_positive", "added", "removed", "equal_area_different")})


if __name__ == "__main__":
    main()
