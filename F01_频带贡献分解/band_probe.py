"""F01. Decompose a fixed two-scale rule using existing non-blind probability maps."""
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import cv2
import numpy as np
import skimage

HERE = Path(__file__).resolve().parent
OLD = Path(os.environ.get("F01_CACHE_ROOT", HERE.parents[1] / "路线复核_20261228")).resolve()
sys.path.insert(0, str(OLD))
from boundary import samples
from evaluate import DOMAINS, RUN, geom_batch, original, prob, score, grouped

K = {"CHASEDB1": 2.566899934707271, "STARE": 1.489963335621369}
METRICS = ("f1", "cl_dice", "thin_dice", "eq_dice", "skel_precision", "skel_recall",
           "thin_recall", "area_ratio", "se", "precision")
HISTORICAL = {"A": "P2full", "B": "P2midOnly", "mean": "P2mix", "split": "P2freq"}


def arms(a, b, k):
    def blur(x, sigma):
        return np.stack([cv2.GaussianBlur(im, (0, 0), sigma) for im in x])
    m = (a + b) * 0.5
    d = (a - b) * 0.5
    lo = blur(d, k)
    yield "A", a
    yield "B", b
    yield "mean", m
    yield "lowA", m + lo
    yield "highB", m - (d - lo)
    yield "split", b + blur(a - b, k)
    yield "reverse", a + blur(b - a, k)
    yield "pixel", b + blur(a - b, 1.0)


def reference():
    ref = {}
    for file, names in [("controls_image.csv", ("P2mix", "P2full", "P2freq")),
                        ("generic_image.csv", ("P2midOnly",))]:
        with (OLD / file).open(encoding="utf-8-sig", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["arm"] in names:
                    assert float(r["t"]) == 0.5
                    key = (r["dataset"], int(r["reader"]), r["arm"], r["image_id"])
                    assert key not in ref
                    ref[key] = r
    return ref


def write_csv(out, name, rows):
    with (out / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    dest = HERE / (sys.argv[1] if len(sys.argv) > 1 else "results")
    if dest.exists():
        raise FileExistsError("Use a new output directory. The reference run is preserved.")
    refs = reference()
    details, macros, pairs = [], [], []
    audit = dict(python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
                 skimage=skimage.__version__, k=K, threshold=0.5, bootstrap_seed=0, draws=5000,
                 cache_sha256={}, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    max_error, checked = 0., 0
    for ds, k in K.items():
        assert ds in ("CHASEDB1", "STARE")
        ids, subjects, mask, fov = original(ds)
        _, other = samples(ds, ids)
        a, b = prob(ds, "P2full"), prob(ds, "P2mid")
        assert a.shape == b.shape == mask.shape == other.shape == fov.shape
        assert min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) <= 1
        for f in (RUN / "p2_cross" / "P2" / ds / ("s_" + DOMAINS[ds][0]) / "probs_ens.npz",
                  OLD / "cache" / (ds + "_P2_mid.npy")):
            audit["cache_sha256"][ds + "/" + f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
        geoms = [geom_batch(m, fov, k) for m in (mask, other)]
        groups = {1: {}, 2: {}}
        for arm, raw in arms(a, b, k):
            p = np.clip(raw, 0, 1)
            for reader, gm in enumerate(geoms, 1):
                _, rows = score(ds, ids, subjects, gm, arm, p)
                if arm in HISTORICAL:
                    for r in rows:
                        old = refs.pop((ds, reader, HISTORICAL[arm], r["image_id"]))
                        assert old["subject"] == r["subject"]
                        for metric in METRICS:
                            max_error = max(max_error, abs(r[metric] - float(old[metric])))
                            checked += 1
                details.extend(dict(reader=reader, **r) for r in rows)
                block = {metric: grouped(rows, metric) for metric in METRICS}
                n = len(block["f1"])
                assert n == (14 if ds == "CHASEDB1" else 20)
                groups[reader][arm] = block
                macros.append(dict(dataset=ds, reader=reader, arm=arm, n=n,
                                   **{m: v.mean() for m, v in block.items()}))
        picks = np.random.default_rng(0).integers(0, n, size=(5000, n))
        for reader, table in groups.items():
            contrasts = [(a1, "mean") for a1 in table if a1 != "mean"]
            contrasts.extend(("split", b1) for b1 in ("lowA", "highB", "pixel", "reverse", "B"))
            for arm, base in contrasts:
                for m in METRICS:
                    diff = table[arm][m] - table[base][m]
                    low, high = np.quantile(diff[picks].mean(axis=1), (0.025, 0.975))
                    pairs.append(dict(dataset=ds, reader=reader, arm=arm, ref=base, metric=m, n=n,
                                      mean_diff=diff.mean(), lo=low, hi=high,
                                      positive=int((diff > 0).sum()), negative=int((diff < 0).sum()),
                                      tied=int((diff == 0).sum())))
        del geoms, gm, a, b, raw, p
    assert not refs and max_error < 1e-10 and checked == 48 * 2 * 4 * len(METRICS)
    assert len(details) == 48 * 2 * 8 and len(macros) == 32 and len(pairs) == 480
    audit.update(reference_values=checked, max_abs_error=max_error, image_rows=len(details),
                 macro_rows=len(macros), paired_rows=len(pairs))
    dest.mkdir(parents=True, exist_ok=False)
    write_csv(dest, "image.csv", details)
    write_csv(dest, "macro.csv", macros)
    write_csv(dest, "paired.csv", pairs)
    (dest / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Reference values matched:", checked, "max abs error", max_error)


if __name__ == "__main__":
    main()
