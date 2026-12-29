import importlib.util
import json
import sys
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "make_tables.py"
_spec = importlib.util.spec_from_file_location("make_tables", _TOOL)
mt = importlib.util.module_from_spec(_spec)
sys.modules["make_tables"] = mt
_spec.loader.exec_module(mt)


def _csv(path, rows, cols=("image_id", "role", "f1", "cl_dice")):
    import csv

    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cols))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_summary_numbers_match_the_framework_aggregation(tmp_path):
    a = tmp_path / "a.csv"
    _csv(a, [{"image_id": "i0", "role": "dev", "f1": 0.80, "cl_dice": 0.70},
             {"image_id": "i1", "role": "dev", "f1": 0.90, "cl_dice": 0.80}])
    runs, _ = mt._load([f"ours={a}"])
    stats = mt.summary_rows(runs, ["f1", "cl_dice"])
    assert stats["ours"]["f1"]["mean"] == pytest.approx(0.85)
    assert stats["ours"]["cl_dice"]["mean"] == pytest.approx(0.75)
    assert stats["ours"]["f1"]["n"] == 2

    tex, md = mt.render_summary(runs, ["f1", "cl_dice"], "")
    assert "0.8500" in tex and "0.7500" in tex
    assert "| ours | 0.8500 | 0.7500 |" in md
    assert "\\toprule" in tex and "\\bottomrule" in tex


def test_nan_and_missing_render_as_placeholder(tmp_path):
    a = tmp_path / "a.csv"
    _csv(a, [{"image_id": "i0", "role": "dev", "f1": 0.80, "cl_dice": ""},
             {"image_id": "i1", "role": "dev", "f1": 0.90, "cl_dice": ""}])
    runs, _ = mt._load([f"m={a}"])
    tex, md = mt.render_summary(runs, ["f1", "cl_dice"], "")
    assert "| m | 0.8500 | -- |" in md
    assert "nan" not in tex.lower()


def test_paired_table_matches_compare_methods(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(a, [{"image_id": f"i{k}", "role": "dev", "f1": 0.80 + 0.01 * k, "cl_dice": 0.7}
             for k in range(6)])
    _csv(b, [{"image_id": f"i{k}", "role": "dev", "f1": 0.79 + 0.01 * k, "cl_dice": 0.7}
             for k in range(6)])
    runs, _ = mt._load([f"new={a}", f"old={b}"])
    tex, md = mt.render_paired(runs, ["f1"], "old", "", n_boot=200, seed=0)
    assert "+0.0100" in md or "0.0100" in md
    assert "Holm" in tex
    # every comparison row carries a CI and both p-values
    row = [line for line in md.splitlines() if line.startswith("| F1 | new |")][0]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert len(cells) == 7 and cells[3].startswith("[") and cells[4] != "--"


def test_differing_caliber_definitions_are_flagged(tmp_path):
    paths = []
    for name, thin in (("a", 3.0), ("b", 6.0)):
        run = tmp_path / name
        run.mkdir()
        path = run / "per_image_test.csv"
        _csv(path, [{"image_id": "i0", "role": "dev", "f1": 0.8, "cl_dice": 0.7}])
        (run / "summary_test.json").write_text(json.dumps({
            "per_image_csv": str(path), "threshold": 0.5, "dataset": "DRIVE", "n_images": 1,
            "caliber": {"unit": "px", "pixel_size_um": None, "thin_max": thin,
                        "mid_max": 12.0, "region_dilate_px": 2},
        }), encoding="utf-8")
        paths.append(path)
    runs, notes = mt._load([f"a={paths[0]}", f"b={paths[1]}"])
    warning = mt._caliber_warning(notes)
    assert warning and "DIFFERENT caliber definitions" in warning
    assert len(runs) == 2


def test_note_recovers_threshold_and_caliber_from_summary(tmp_path):
    a = tmp_path / "a.csv"
    _csv(a, [{"image_id": "i0", "role": "dev", "f1": 0.8, "cl_dice": 0.7}])
    (tmp_path / "summary_test.json").write_text(json.dumps({
        "per_image_csv": str(a), "threshold": 0.5, "dataset": "DRIVE", "n_images": 1,
        "caliber": {"unit": "um", "pixel_size_um": 6.7, "thin_max": 20.0,
                    "mid_max": 40.0, "region_dilate_px": 2},
    }), encoding="utf-8")
    _, notes = mt._load([f"a={a}"])
    note = mt._note_text(notes)
    assert "threshold 0.5" in note and "caliber thin<=20.0um" in note
    assert "spacing 6.7 um/px" in note and "dataset DRIVE" in note
    assert mt._caliber_warning(notes) is None


def test_cli_writes_both_formats(tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(a, [{"image_id": "i0", "role": "dev", "f1": 0.8, "cl_dice": 0.7}])
    _csv(b, [{"image_id": "i0", "role": "dev", "f1": 0.7, "cl_dice": 0.6}])
    out = tmp_path / "tables"
    assert mt.main(["summary", "--csv", f"a={a}", f"b={b}", "--metrics", "f1,cl_dice",
                    "--out", str(out)]) == 0
    assert (out / "summary.tex").exists() and (out / "summary.md").exists()
    assert mt.main(["paired", "--csv", f"a={a}", f"b={b}", "--reference", "b",
                    "--metrics", "f1", "--n-boot", "100", "--out", str(out)]) == 0
    assert (out / "paired.tex").exists()
    # paired mode with a single run is refused
    assert mt.main(["paired", "--csv", f"a={a}", "--metrics", "f1"]) == 1


def test_small_p_values_are_reported_as_a_bound_not_zero():
    assert mt._fmt_p(0.0) == "<0.001"
    assert mt._fmt_p(1.9e-6) == "<0.001"
    assert mt._fmt_p(0.0009) == "<0.001"
    assert mt._fmt_p(0.001) == "0.001"
    assert mt._fmt_p(0.0432) == "0.043"
    assert mt._fmt_p(float("nan")) == "--"
    assert mt._fmt_p(None) == "--"


def test_paired_table_never_prints_p_as_zero(tmp_path):
    # n must be >= 11: the smallest attainable exact two-sided p is 2/2**n,
    # so n=8 floors at 0.0078 and could never render as <0.001 (PROTOCOL.md §4).
    n = 12
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    _csv(a, [{"image_id": f"i{k}", "role": "dev", "f1": 0.80 + 0.001 * k, "cl_dice": 0.7}
             for k in range(n)])
    _csv(b, [{"image_id": f"i{k}", "role": "dev", "f1": 0.70 + 0.001 * k, "cl_dice": 0.7}
             for k in range(n)])
    runs, _ = mt._load([f"new={a}", f"old={b}"])
    tex, md = mt.render_paired(runs, ["f1"], "old", "", n_boot=200, seed=0)
    assert "<0.001" in md and "<0.001" in tex
    assert "| 0.000 |" not in md
