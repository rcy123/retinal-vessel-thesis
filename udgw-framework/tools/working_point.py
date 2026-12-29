"""Working-point analysis: the four reporting modes required by PROTOCOL.md §6.

The legacy DWT ablation raised clDice at t=0.5 while AUC_ROC and AUC_PR fell,
so a fixed-threshold topology gain may be an operating-point shift rather than
structure preservation.  Any topology comparison must therefore be reported at:

  1. fixed t=0.5 (comparable with the legacy numbers)
  2. MATCHED SPECIFICITY  <- the decisive mode; the headline conclusion uses it
  3. a threshold sweep (is the gain confined to one threshold?)
  4. threshold-free AUC_ROC / AUC_PR

Reads the probability maps written by `udgw eval --save-probs`, so inference is
never repeated.

Caveat: the matched-spec threshold is chosen on the same images it is reported
on, so the absolute numbers are mildly optimistic.  Every arm is treated
identically, so the bias largely cancels in a PAIRED comparison; it must not be
read as an unbiased absolute estimate.

Usage:
  python tools/working_point.py --npz l0=runs/.../probs_val.npz l2=... \
      --reference l0 --out wp.json --md wp.md [--sweep 21]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.metrics import auc_metrics, evaluate_image, summarize  # noqa: E402


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    return (z["probs"], z["masks"], z["fovs"], [str(s) for s in z["image_ids"]])


def _macro_spec(probs, masks, fovs, t: float) -> float:
    vals = []
    for p, m, f in zip(probs, masks, fovs):
        fv = f > 0
        gt = (m > 0) & fv
        pred = (p >= t) & fv
        tn = int(np.count_nonzero(~pred & ~gt & fv))
        fp = int(np.count_nonzero(pred & ~gt & fv))
        vals.append(tn / (tn + fp) if (tn + fp) else np.nan)
    return float(np.nanmean(vals))


def threshold_for_spec(probs, masks, fovs, target: float, iters: int = 40) -> float:
    """Specificity increases monotonically with the threshold, so bisect."""
    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if _macro_spec(probs, masks, fovs, mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def macro_at(probs, masks, fovs, t: float, caliber: dict) -> dict:
    rows = [evaluate_image(p.astype(np.float64), m, f, t, **caliber)
            for p, m, f in zip(probs, masks, fovs)]
    return summarize(rows)


def analyse(probs, masks, fovs, caliber: dict, target_spec: float | None,
            sweep: int) -> dict:
    free = summarize([auc_metrics(p.astype(np.float64), m, f)
                      for p, m, f in zip(probs, masks, fovs)])
    at05 = macro_at(probs, masks, fovs, 0.5, caliber)
    spec05 = at05["sp"]["mean"]
    target = target_spec if target_spec is not None else spec05
    t_match = threshold_for_spec(probs, masks, fovs, target)
    matched = macro_at(probs, masks, fovs, t_match, caliber)
    out = {
        "threshold_free": {k: free[k]["mean"] for k in ("auc_roc", "auc_pr")},
        "at_0.5": {"threshold": 0.5, "specificity": spec05,
                   **{k: at05[k]["mean"] for k in ("f1", "cl_dice", "thin_recall", "thick_recall", "se", "sp")}},
        "matched_spec": {"target_specificity": target, "threshold": t_match,
                         "achieved_specificity": matched["sp"]["mean"],
                         **{k: matched[k]["mean"] for k in ("f1", "cl_dice", "thin_recall", "thick_recall", "se")}},
    }
    if sweep > 1:
        grid = np.linspace(0.05, 0.95, sweep)
        out["sweep"] = [
            {"threshold": float(t),
             **{k: macro_at(probs, masks, fovs, float(t), caliber)[k]["mean"]
                for k in ("f1", "cl_dice", "thin_recall", "sp")}}
            for t in grid
        ]
    return out


def build_markdown(results: dict, reference: str | None) -> str:
    lines = ["# 工作点四口径分析（PROTOCOL.md §6）", "",
             "**主结论以匹配 specificity 口径为准**；t=0.5 仅用于与旧结果对照。", "",
             "| 臂 | AUC-ROC | AUC-PR | F1@0.5 | clDice@0.5 | thin@0.5 | sp@0.5 "
             "| 阈值(匹配) | F1匹配 | clDice匹配 | thin匹配 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    def f(v):
        return "n/a" if v is None or not np.isfinite(v) else f"{v:.4f}"

    for name, r in results.items():
        a, m = r["at_0.5"], r["matched_spec"]
        lines.append(
            f"| {name} | {f(r['threshold_free']['auc_roc'])} | {f(r['threshold_free']['auc_pr'])} "
            f"| {f(a['f1'])} | {f(a['cl_dice'])} | {f(a['thin_recall'])} | {f(a['sp'])} "
            f"| {m['threshold']:.4f} | {f(m['f1'])} | {f(m['cl_dice'])} | {f(m['thin_recall'])} |")
    if reference and reference in results:
        lines += ["", f"匹配目标 = 参考臂 `{reference}` 在 t=0.5 的 specificity "
                      f"= {results[reference]['at_0.5']['sp']:.4f}", "",
                  "## 相对参考臂的差值（匹配 specificity 口径）", "",
                  "| 臂 | ΔF1 | ΔclDice | Δthin_recall | ΔAUC-ROC |", "|---|---|---|---|---|"]
        ref = results[reference]
        for name, r in results.items():
            if name == reference:
                continue

            def d(k, r=r, ref=ref):
                return r["matched_spec"][k] - ref["matched_spec"][k]

            da = r["threshold_free"]["auc_roc"] - ref["threshold_free"]["auc_roc"]
            lines.append(f"| {name} | {d('f1'):+.4f} | {d('cl_dice'):+.4f} "
                         f"| {d('thin_recall'):+.4f} | {da:+.4f} |")
    lines += ["", "⚠️ 匹配阈值是在同一批图像上选的，绝对数值略偏乐观；各臂同等处理，"
                  "故偏差在**配对比较**中基本抵消，不得当作无偏绝对估计。"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    # Windows consoles default to GBK, which cannot encode the report's symbols
    # and mojibakes Chinese; force UTF-8 so the report is readable everywhere.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", nargs="+", required=True, help="label=path.npz")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--target-spec", type=float, default=None,
                    help="default: the reference arm's specificity at t=0.5")
    ap.add_argument("--sweep", type=int, default=0, help="number of sweep thresholds (0 = skip)")
    ap.add_argument("--thin-max", type=float, default=3.0)
    ap.add_argument("--mid-max", type=float, default=6.0)
    ap.add_argument("--pixel-size-um", type=float, default=None)
    ap.add_argument("--region-dilate", type=int, default=2)
    ap.add_argument("--out", default=None)
    ap.add_argument("--md", default=None)
    args = ap.parse_args(argv)

    caliber = {"thin_max": args.thin_max, "mid_max": args.mid_max,
               "region_dilate": args.region_dilate, "pixel_size_um": args.pixel_size_um}
    results = {}
    for spec in args.npz:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = Path(spec).stem, spec
        probs, masks, fovs, ids = load_npz(path)
        target = args.target_spec
        if target is None and args.reference and args.reference in results:
            target = results[args.reference]["at_0.5"]["sp"]
        results[label] = analyse(probs, masks, fovs, caliber, target, args.sweep)
        results[label]["n_images"] = len(ids)
        print(f"{label}: {len(ids)} images", file=sys.stderr)

    payload = {"caliber": caliber, "reference": args.reference, "arms": results}
    if args.out:
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = build_markdown(results, args.reference)
    print(md)
    if args.md:
        Path(args.md).write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
