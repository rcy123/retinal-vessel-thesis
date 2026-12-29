"""Score F04 heads with the fixed F03 geometry and F02 equal-area ranking."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys
import time

import cv2
import numpy as np
import torch

from assessment_stats import DATASETS, gate, infer, macro_scores


HERE = Path(__file__).resolve().parent
F03 = HERE.parent / "F03_物理频率标定"
sys.path.insert(0, str(F03))
from design import fusion as fixed_split
from evaluate_f03 import MET, PARTS, decompose as partition_precision, geometry, measures, pred
from mechanism import distance, matched


BASELINES = {
    "A": ("views", "A"),
    "B": ("views", "B"),
    "M": ("bands", "angular"),
    "split": ("bands", "px2"),
    "cal": ("bands", "cal"),
}
HEADS = ("spatial", "tied", "band", "switch", "physical", "global", "tied_g", "band_g")
ARMS = (*BASELINES, *HEADS)
DIFFERENCES = (*MET, *PARTS)
FAMILIES = {
    "primary": (("band", "tied"), ("band", "M")),
    "context": (
        ("band", "A"), ("band", "B"), ("band", "spatial"), ("band", "split"),
        ("band", "global"), ("tied", "M"), ("spatial", "M"), ("global", "M"),
    ),
    "features": (("band_g", "tied_g"), ("band_g", "band"), ("tied_g", "tied")),
    "physical": (("switch", "band"), ("physical", "band"), ("physical", "switch"), ("cal", "split")),
    "diagnostic": (("band_projected", "band"), ("band_projected", "tied"), ("band_projected", "M")),
}


def read_baselines(dataset):
    rows = {}
    for kind in ("views", "bands"):
        names = {source: arm for arm, (group, source) in BASELINES.items() if group == kind}
        path = F03 / "results" / f"{dataset}_{kind}" / "scores.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["arm"] in names:
                    key = (row["image_id"], int(row["reader"]), names[row["arm"]])
                    if key in rows:
                        raise ValueError(f"Duplicate F03 reference row: {key}")
                    rows[key] = row
    return rows


def baseline_maps(a, b, k):
    return dict(A=a, B=b, M=(a+b)*0.5, split=fixed_split(a, b, 2), cal=fixed_split(a, b, k))


def score_image(dataset, target, index, maps, history):
    image_id, subject = str(target["ids"][index]), str(target["subs"][index])
    ids = dict(dataset=dataset, image_id=image_id, subject=subject)
    fov, k = target["fov"][index], target["k"]
    geoms = [geometry(gt[index], fov, k) for gt in target["gt"]]
    remote = distance(geoms[0][0] | geoms[1][0]) > 2*k
    fixed = {arm: pred((score >= 0.5) & fov, remote) for arm, score in maps.items()}
    observed = {}
    scores = []
    checked = 0
    max_error = 0.0
    for arm, obj in fixed.items():
        for reader, geom in enumerate(geoms, 1):
            obs = measures(obj, geom)
            observed[reader, arm] = obs
            scores.append(dict(**ids, reader=reader, arm=arm, **obs))
            if arm in BASELINES:
                old = history[image_id, reader, arm]
                if old["subject"] != subject:
                    raise ValueError(f"F03 subject mismatch for {dataset} {image_id}")
                max_error = max(max_error, *(abs(obs[m] - float(old[m])) for m in MET))
                checked += len(MET)
    if max_error >= 1e-10:
        raise ValueError(f"F03 score mismatch for {dataset} {image_id}: {max_error}")

    if "band" not in maps:
        return scores, [], [], checked, max_error, 0.0

    diffs, ties = [], []
    residual = 0.0
    for family, pairs in FAMILIES.items():
        for candidate, ref in pairs:
            tags = dict(**ids, family=family, candidate=candidate, ref=ref)
            old = fixed[ref]
            mask, (limit, tied, used) = matched(maps[candidate], fov, old.count)
            ties.append(dict(**tags, budget=old.count, limit=limit, ties=tied, used=used))
            for mode, new in (("fixed", fixed[candidate]), ("equal", pred(mask, remote))):
                for reader, geom in enumerate(geoms, 1):
                    before = observed[reader, ref]
                    after = observed[reader, candidate] if mode == "fixed" else measures(new, geom)
                    effect = {m: after[m] - before[m] for m in MET}
                    if mode == "equal" and effect["area"] != 0:
                        raise ValueError(f"Equal-area invariant failed: {tags}")
                    parts, error = partition_precision(old, new, geom[0], before["skel_precision"], after["skel_precision"])
                    residual = max(residual, error)
                    diffs.append(dict(**tags, reader=reader, mode=mode, **effect, **parts))
    return scores, diffs, ties, checked, max_error, residual


def head_call(arm, heads, a, b, k, rgb, fov, device, details):
    from fusion_model import predict_full

    return predict_full(
        heads["band" if arm == "switch" else arm], a, b,
        sigma=k if arm in ("switch", "physical") else 2,
        rgb=rgb if arm.endswith("_g") else None, fov=fov, device=device, details=details,
    )


def predict_image(dataset, target, i, heads, device):
    a, b = (target[key][i].astype(np.float32) for key in ("a", "b"))
    k, rgb, fov = target["k"], target["rgb"][i], target["fov"][i]
    maps = baseline_maps(a, b, k)
    diag = []
    if not heads:
        return maps, diag

    lower, upper = np.minimum(a, b), np.maximum(a, b)
    threshold_agree = (a >= 0.5) == (b >= 0.5)
    image_id = str(target["ids"][i])
    for arm in HEADS:
        score, details = head_call(arm, heads, a, b, k, rgb, fov, device, details=True)
        raw = details["raw"]
        if score.shape != a.shape or not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
            raise ValueError(f"Invalid score map: {dataset} {image_id} {arm}")
        maps[arm] = score
        flip = threshold_agree & ((score >= 0.5) != (a >= 0.5)) & fov
        record = dict(
            dataset=dataset, image_id=image_id, arm=arm, fov_pixels=int(fov.sum()),
            raw_outside_unit_fraction=float(np.mean(((raw < 0) | (raw > 1))[fov])),
            raw_outside_inputs_fraction=float(np.mean(((raw < lower - 1e-6) | (raw > upper + 1e-6))[fov])),
            same_side_flip_pixels=int(flip.sum()), same_side_flip_fraction=float(np.mean(flip[fov])),
        )
        for name in ("low_weight", "high_weight"):
            values = np.broadcast_to(details[name], a.shape)[fov]
            lo, mid, hi = np.quantile(values, [0.1, 0.5, 0.9])
            record.update({f"{name}_{stat}": float(value) for stat, value in (
                ("mean", values.mean()), ("sd", values.std()), ("q10", lo), ("median", mid), ("q90", hi),
                ("saturated_fraction", np.mean(np.abs(values) >= 0.95)),
            )})
        if arm in ("spatial", "tied", "tied_g") and (record["raw_outside_inputs_fraction"] or flip.any()):
            raise ValueError(f"Shared gate violated interpolation range: {dataset} {image_id} {arm}")
        diag.append(record)

    maps["band_projected"] = np.clip(maps["band"], lower, upper)
    return maps, diag


def time_heads(dataset, target, heads, device):
    if not heads:
        return []
    a, b = (target[key][0].astype(np.float32) for key in ("a", "b"))
    fov, rgb, k = target["fov"][0], target["rgb"][0], target["k"]
    is_cuda = device.type == "cuda"
    rows = []
    for arm in HEADS:
        for _ in range(3):
            head_call(arm, heads, a, b, k, rgb, fov, device, details=False)
        if is_cuda:
            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        samples = []
        for _ in range(5):
            start = time.perf_counter()
            head_call(arm, heads, a, b, k, rgb, fov, device, details=False)
            if is_cuda:
                torch.cuda.synchronize(device)
            samples.append(1000*(time.perf_counter()-start))
        peak = torch.cuda.max_memory_allocated(device) if is_cuda else 0
        rows.append(dict(
            dataset=dataset, image_id=str(target["ids"][0]), arm=arm, device=str(device),
            parameter_count=sum(p.numel() for p in heads["band" if arm == "switch" else arm].parameters()),
            repetitions=len(samples), median_ms=median(samples), min_ms=min(samples), max_ms=max(samples),
            peak_bytes=peak, extra_peak_bytes=peak-base if is_cuda else 0,
        ))
    return rows


def score_dataset(dataset, target, heads, device, workers):
    history = read_baselines(dataset)
    ids = target["ids"]
    n, eyes = DATASETS[dataset]
    if len(set(ids)) != len(ids) or len(ids) != n*eyes or len(history) != len(ids)*2*len(BASELINES):
        raise ValueError(f"Invalid target count or F03 reference coverage: {dataset}")

    diagnostics = []
    scores, diffs, ties = [], [], []
    checked = 0
    error = residual = 0.0
    pending = deque()
    timing = time_heads(dataset, target, heads, device)

    def collect(future):
        nonlocal checked, error, residual
        fixed, changes, matching, count, maximum, parts = future.result()
        scores.extend(fixed)
        diffs.extend(changes)
        ties.extend(matching)
        checked += count
        error = max(error, maximum)
        residual = max(residual, parts)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(len(ids)):
            maps, rows = predict_image(dataset, target, i, heads, device)
            diagnostics.extend(rows)
            pending.append(pool.submit(score_image, dataset, target, i, maps, history))
            if len(pending) >= workers:
                collect(pending.popleft())
            if (i+1) % 5 == 0 or i+1 == len(ids):
                print(f"{dataset} {i+1}/{len(ids)} images submitted", flush=True)
        for future in pending:
            collect(future)

    if checked != len(history)*len(MET):
        raise ValueError(f"F03 coverage not complete on {dataset}: {checked}")
    if heads:
        n_pairs = sum(map(len, FAMILIES.values()))
        expected = (len(ids)*2*(len(ARMS)+1), len(ids)*n_pairs*4, len(ids)*n_pairs, len(ids)*len(HEADS))
        actual = tuple(map(len, (scores, diffs, ties, diagnostics)))
        if expected != actual:
            raise ValueError(f"Incorrect F04 coverage on {dataset}: {actual} vs {expected}")

    audit = dict(images=len(ids), subjects=n, history_values=checked, max_history_error=float(error),
                 max_precision_residual=float(residual),
                 equal_area_tie_splits=sum(int(r["used"] < r["ties"]) for r in ties))
    print(dataset, "checked", checked, "baseline values, max error", error, flush=True)
    return (scores, diffs, ties, diagnostics, timing), audit


def save(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--baseline-only", action="store_true", help="Check F03 replay without loading heads or GPU")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.baseline_only and args.output.exists():
        raise FileExistsError(args.output)

    start = time.perf_counter()
    cv2.setNumThreads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    from prepare import load_target

    device = torch.device("cpu" if args.baseline_only else args.device)
    heads = {}
    if not args.baseline_only:
        from fusion_model import load_head

        for arm in HEADS:
            if arm != "switch":
                heads[arm] = load_head(args.cache / "training" / "checkpoints" / f"{arm}.pt", device=device)

    tables = ([], [], [], [], [])
    audit = {}
    for dataset in DATASETS:
        target = load_target(dataset)
        rows, audit[dataset] = score_dataset(dataset, target, heads, device, args.workers)
        for whole, part in zip(tables, rows):
            whole.extend(part)
    if args.baseline_only:
        return

    scores, diffs, ties, diagnostics, timing = tables
    subject, paired, primary = infer(diffs, DIFFERENCES)
    result = gate(primary)
    audit.update(elapsed_seconds=time.perf_counter()-start, device=str(device), tf32=False,
                 arms=list(ARMS), diagnostic_arms=["band_projected"], pairs=FAMILIES)
    manifests = {name: json.dumps(value, ensure_ascii=False, indent=2) + "\n"
                 for name, value in (("gate", result), ("audit", audit))}
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (
        ("scores", scores), ("differences", diffs), ("ties", ties), ("gate_diagnostics", diagnostics),
        ("head_timing", timing), ("subject", subject), ("macro", macro_scores(scores, MET)),
        ("paired", paired), ("primary", primary),
    ):
        save(args.output / f"{name}.csv", rows)
    for name, value in manifests.items():
        with (args.output / f"{name}.json").open("x", encoding="utf-8") as stream:
            stream.write(value)
    print(f"F04 directional screen passed: {result['passed']}", flush=True)


if __name__ == "__main__":
    main()
