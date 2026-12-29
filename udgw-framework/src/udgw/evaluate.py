"""Evaluate a checkpoint and write per-image metrics + audit-trail entries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from .config import RunConfig
from .data import PreprocessState, discover, load_eval_sample
from .infer import sliding_window_predict
from .metrics import METRIC_KEYS, evaluate_image, summarize
from .models import build_model
from .protocol import (
    BlindReuseError, EvaluationLedger, RoleRegistry, Split, sha256_file, validate_split,
)
from .train import load_checkpoint


class EvaluationError(RuntimeError):
    """Raised when an evaluation request is invalid."""


def _checkpoint_path(run_dir: Path, checkpoint: str) -> Path:
    if checkpoint.endswith(".pt"):
        path = Path(checkpoint)
        if path.is_absolute() or path.exists():
            return path
        return run_dir / path
    return run_dir / f"{checkpoint}.pt"


def evaluate_run(run_dir: str | Path, *, checkpoint: str = "best", split: str = "test",
                 role: str | None = None, device: str | None = None, out_dir: str | Path | None = None,
                 protocol_dir: str | Path | None = None, force_blind: bool = False,
                 target_dataset: str | None = None, save_probs: bool = False) -> dict:
    """Run sliding-window inference on the requested split and record the result.

    ``target_dataset`` evaluates the checkpoint on a *different* dataset's
    images (cross-domain generalisation).  Weights and preprocessing state stay
    as trained; the evaluation role and the blind-use guard are resolved
    against the dataset actually being evaluated, never the training one.
    """
    run_dir = Path(run_dir)
    ckpt_path = _checkpoint_path(run_dir, checkpoint)
    if not ckpt_path.exists():
        raise EvaluationError(f"checkpoint not found: {ckpt_path}")
    ck = load_checkpoint(ckpt_path)
    cfg = RunConfig.from_dict(ck["config"])
    cfg.validate()
    split_obj = Split.from_dict(ck["split"])

    if target_dataset == cfg.dataset:
        target_dataset = None
    cross = target_dataset is not None
    if split not in ("test", "val", "all"):
        raise EvaluationError(f"unknown split {split!r}")
    if split == "all" and not cross:
        raise EvaluationError("split='all' needs target_dataset; on the source it would include training images")
    if split == "val" and cross:
        raise EvaluationError("a cross-dataset evaluation has no source validation split; use 'test' or 'all'")

    if cross:
        index = discover(cfg.resolve_data_root(), target_dataset)
        ids = list(index.official_test_ids) if split == "test" else index.ids()
        eval_dataset = target_dataset
    else:
        index = discover(cfg.resolve_data_root(), cfg.dataset)
        validate_split(split_obj, list(index.samples))
        ids = list(split_obj.test_ids) if split == "test" else list(split_obj.val_ids)
        eval_dataset = cfg.dataset
    if not ids:
        raise EvaluationError(f"split {split!r} is empty for {eval_dataset}")

    proto_dir = Path(protocol_dir) if protocol_dir else cfg.resolve_protocol_dir()
    registry = RoleRegistry.load(proto_dir / "registry.json")
    if not (proto_dir / "registry.json").exists():
        proto_dir.mkdir(parents=True, exist_ok=True)
        registry.save(proto_dir / "registry.json")
    role_split = "test" if cross else split
    effective_role = registry.resolve_role(eval_dataset, role_split, role)
    ledger = EvaluationLedger(proto_dir / "evaluation_ledger.jsonl")
    if effective_role == "blind":
        if role_split != "test":
            raise EvaluationError("blind evaluation must use the official test split")
        if ledger.has_blind(eval_dataset) and not force_blind:
            raise BlindReuseError(
                f"{eval_dataset} has already been used as a blind test set; a second use is refused"
            )

    ckpt_sha = sha256_file(ckpt_path)
    state = PreprocessState.from_dict(ck["preprocess_state"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(cfg.model.name, cfg.model.params).to(dev)
    model.load_state_dict(ck["model_state"])
    model.eval()

    rows = []
    kept: dict[str, list] = {"probs": [], "masks": [], "fovs": [], "image_ids": []}
    for sid in ids:
        sample = index.get(sid)
        image, mask, fov = load_eval_sample(sample, state)
        prob = sliding_window_predict(
            model, image, patch_size=cfg.infer.patch_size, stride=cfg.infer.stride,
            device=dev, batch_size=cfg.infer.batch_size, amp=cfg.infer.amp,
        )
        row = {"image_id": sid, "role": effective_role}
        row.update(evaluate_image(prob, mask, fov, cfg.select.threshold, **cfg.caliber.metric_kwargs()))
        rows.append(row)
        if save_probs:
            kept["probs"].append(prob.astype(np.float16))
            kept["masks"].append(mask.astype(np.uint8))
            kept["fovs"].append(fov.astype(np.uint8))
            kept["image_ids"].append(sid)

    summary = summarize(rows)
    tag = f"{eval_dataset}_{split}" if cross else split
    out = Path(out_dir) if out_dir else run_dir / f"eval_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"per_image_{tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "role"] + METRIC_KEYS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    probs_path = None
    if save_probs:
        # Probability maps are kept so the working-point analysis (PROTOCOL.md §6)
        # can be redone at any threshold without re-running inference.
        probs_path = out / f"probs_{tag}.npz"
        np.savez_compressed(probs_path, probs=np.stack(kept["probs"]),
                            masks=np.stack(kept["masks"]), fovs=np.stack(kept["fovs"]),
                            image_ids=np.array(kept["image_ids"]))

    result = {
        "run": run_dir.name,
        "checkpoint": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "dataset": eval_dataset,
        "source_dataset": cfg.dataset,
        "target_dataset": target_dataset,
        "split": split,
        "role": effective_role,
        "n_images": len(ids),
        "threshold": cfg.select.threshold,
        "caliber": cfg.caliber.describe(),
        "config_hash": cfg.config_hash(),
        "split_hash": split_obj.hash(),
        "metrics": summary,
        "per_image_csv": str(csv_path),
        "probs_npz": str(probs_path) if probs_path else None,
    }
    summary_path = out / f"summary_{tag}.json"
    summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    entry = {
        "kind": "evaluation", "dataset": eval_dataset, "source_dataset": cfg.dataset,
        "target_dataset": target_dataset, "split": split, "role": effective_role,
        "run": run_dir.name, "checkpoint": ckpt_path.name, "checkpoint_sha256": ckpt_sha,
        "config_hash": cfg.config_hash(), "split_hash": split_obj.hash(), "n_images": len(ids),
        "caliber": cfg.caliber.describe(),
        "per_image_csv": str(csv_path), "summary_json": str(summary_path),
    }
    if effective_role == "blind" and force_blind and ledger.has_blind(eval_dataset):
        entry["overrode_blind_once"] = True
    ledger.append(entry)
    return result
