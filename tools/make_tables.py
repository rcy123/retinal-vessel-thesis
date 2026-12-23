"""Generate paper tables from the per-image CSVs the framework already writes.

Single data source: every number in a table comes from a落盘 CSV, never from
transcription. See PROTOCOL.md §12.

Usage:
  python tools/make_tables.py summary --csv unet=runs/a/eval_test/per_image_test.csv \
      ours=runs/b/eval_test/per_image_test.csv --metrics f1,cl_dice,auc_roc --out tables/
  python tools/make_tables.py paired --csv new=... old=... --reference old \
      --metrics f1,cl_dice --out tables/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from udgw.metrics import summarize  # noqa: E402
from udgw.stats import compare_methods, read_per_image  # noqa: E402

DISPLAY = {
    "f1": "F1", "se": "Se", "sp": "Sp", "precision": "Precision", "acc": "Acc",
    "iou_vessel": "IoU", "miou": "mIoU", "auc_roc": "AUC-ROC", "auc_pr": "AUC-PR",
    "cl_dice": "clDice", "hd95": "HD95", "cc_error": "CCerr",
    "thin_recall": "Thin Recall", "thin_dice": "Thin Dice", "thin_n": "Thin $n$",
    "mid_recall": "Mid Recall", "mid_dice": "Mid Dice", "mid_n": "Mid $n$",
    "thick_recall": "Thick Recall", "thick_dice": "Thick Dice", "thick_n": "Thick $n$",
}
DEFAULT_METRICS = ["f1", "cl_dice", "auc_roc", "hd95", "thin_recall", "thick_recall"]


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "--"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "--"
    if f != f or f in (float("inf"), float("-inf")):
        return "--"
    return f"{f:.{digits}f}"


def _fmt_p(value) -> str:
    """p-values are never written as 0.000; report the bound instead."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return "--"
    if f != f:
        return "--"
    if f < 0.001:
        return "<0.001"
    return f"{f:.3f}"


def _load(specs: list[str]) -> tuple[dict, list[str]]:
    runs, notes = {}, []
    for spec in specs:
        label, sep, path = spec.partition("=")
        if not sep:
            label, path = Path(spec).stem, spec
        csv_path = Path(path)
        runs[label] = read_per_image(csv_path)
        notes.append(_note_for(csv_path))
    return runs, notes


def _note_for(csv_path: Path) -> dict | None:
    """Recover threshold / caliber definition from the sibling summary JSON."""
    for summary in sorted(csv_path.parent.glob("summary_*.json")):
        doc = json.loads(summary.read_text(encoding="utf-8"))
        if doc.get("per_image_csv") and Path(doc["per_image_csv"]).name == csv_path.name:
            return {"threshold": doc.get("threshold"), "caliber": doc.get("caliber"),
                    "dataset": doc.get("dataset"), "n_images": doc.get("n_images")}
    return None


def _caliber_warning(notes: list[dict | None]) -> str | None:
    seen = {json.dumps(n["caliber"], sort_keys=True) for n in notes if n and n.get("caliber")}
    if len(seen) > 1:
        return ("WARNING: the compared runs use DIFFERENT caliber definitions; "
                "their thin/mid/thick columns denote different vessel populations "
                "and must not be compared (PROTOCOL.md §7).")
    return None


def _note_text(notes: list[dict | None]) -> str:
    parts = []
    thresholds = {n["threshold"] for n in notes if n and n.get("threshold") is not None}
    if thresholds:
        parts.append("threshold " + "/".join(str(t) for t in sorted(thresholds)))
    calibers = [n["caliber"] for n in notes if n and n.get("caliber")]
    if calibers:
        c = calibers[0]
        unit = c.get("unit", "px")
        parts.append(f"caliber thin<={c.get('thin_max')}{unit}, mid<={c.get('mid_max')}{unit}")
        if c.get("pixel_size_um") is not None:
            parts.append(f"spacing {c['pixel_size_um']} um/px")
    datasets = {n["dataset"] for n in notes if n and n.get("dataset")}
    if datasets:
        parts.append("dataset " + "/".join(sorted(datasets)))
    return "; ".join(parts)


def summary_rows(runs: dict, metrics: list[str]) -> dict:
    return {label: summarize([dict(v) for v in table.values()], keys=metrics)
            for label, table in runs.items()}


def render_summary(runs: dict, metrics: list[str], note: str) -> tuple[str, str]:
    stats = summary_rows(runs, metrics)
    heads = [DISPLAY.get(m, m) for m in metrics]
    md = ["| Method | " + " | ".join(heads) + " |",
          "|" + "---|" * (len(metrics) + 1)]
    tex = ["\\begin{table}[htbp]", "  \\centering",
           "  \\caption{Macro per-image results (mean over images; single run, no seed repetition).}",
           "  \\label{tab:summary}",
           "  \\begin{tabular}{l" + "r" * len(metrics) + "}", "    \\toprule",
           "    Method & " + " & ".join(heads) + " \\\\", "    \\midrule"]
    for label, per_metric in stats.items():
        cells = [_fmt(per_metric[m]["mean"]) for m in metrics]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
        tex.append(f"    {label} & " + " & ".join(cells) + " \\\\")
    tex += ["    \\bottomrule", "  \\end{tabular}"]
    if note:
        tex.append(f"  \\par\\smallskip\\footnotesize {note}")
    tex.append("\\end{table}")
    if note:
        md += ["", f"_{note}_"]
    return "\n".join(tex) + "\n", "\n".join(md) + "\n"


def render_paired(runs: dict, metrics: list[str], reference: str, note: str,
                  n_boot: int, seed: int) -> tuple[str, str]:
    res = compare_methods(runs, reference=reference, metrics=metrics, n_boot=n_boot, seed=seed)
    heads = ["$\\Delta$ mean", "95\\% CI", "$p$", "$p_{\\mathrm{Holm}}$", "$r$"]
    md_heads = ["Delta mean", "95% CI", "p", "p_Holm", "r"]
    tex = ["\\begin{table}[htbp]", "  \\centering",
           f"  \\caption{{Paired per-image comparison against {reference} "
           "(Wilcoxon signed-rank, Holm across comparisons of one metric).}",
           "  \\label{tab:paired}",
           "  \\begin{tabular}{ll" + "r" * len(heads) + "}", "    \\toprule",
           "    Metric & Method & " + " & ".join(heads) + " \\\\", "    \\midrule"]
    md = ["| Metric | Method | " + " | ".join(md_heads) + " |",
          "|" + "---|" * (len(heads) + 2)]
    for metric in metrics:
        for label, c in res["metrics"][metric]["comparisons"].items():
            ci = f"[{_fmt(c['ci_low'])}, {_fmt(c['ci_high'])}]"
            cells = [_fmt(c["mean_diff"]), ci, _fmt_p(c["p_value"]),
                     _fmt_p(c["p_holm"]), _fmt(c["effect_size"], 2)]
            name = DISPLAY.get(metric, metric)
            md.append(f"| {name} | {label} | " + " | ".join(
                [cells[0], ci, cells[2], cells[3], cells[4]]) + " |")
            tex.append(f"    {name} & {label} & " + " & ".join(cells) + " \\\\")
    tex += ["    \\bottomrule", "  \\end{tabular}"]
    if note:
        tex.append(f"  \\par\\smallskip\\footnotesize {note}")
    tex.append("\\end{table}")
    if note:
        md += ["", f"_{note}_"]
    return "\n".join(tex) + "\n", "\n".join(md) + "\n"


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("summary", "paired"))
    ap.add_argument("--csv", nargs="+", required=True, help="label=path.csv or path.csv")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--reference", default=None)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output directory (writes .tex and .md)")
    ap.add_argument("--caption-note", default=None)
    args = ap.parse_args(argv)

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    runs, notes = _load(args.csv)
    warning = _caliber_warning(notes)
    if warning:
        print(warning, file=sys.stderr)
    note = args.caption_note or _note_text(notes)

    if args.mode == "summary":
        tex, md = render_summary(runs, metrics, note)
    else:
        if len(runs) < 2:
            print("error: paired mode needs at least two runs", file=sys.stderr)
            return 1
        tex, md = render_paired(runs, metrics, args.reference or list(runs)[0], note,
                                args.n_boot, args.seed)

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.mode}.tex").write_text(tex, encoding="utf-8")
        (out / f"{args.mode}.md").write_text(md, encoding="utf-8")
        print(f"wrote {out / (args.mode + '.tex')} and {out / (args.mode + '.md')}")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
