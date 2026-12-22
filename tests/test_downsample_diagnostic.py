import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "downsample_diagnostic.py"
_spec = importlib.util.spec_from_file_location("downsample_diagnostic", _TOOL)
dd = importlib.util.module_from_spec(_spec)
sys.modules["downsample_diagnostic"] = dd
_spec.loader.exec_module(dd)


def test_haar_full_reconstruction_is_lossless():
    rng = np.random.default_rng(0)
    for shape in ((64, 64), (65, 63), (48, 96)):
        x = rng.random(shape)
        recon = dd.reconstruct(x, "haar_full")
        assert recon.shape == x.shape
        assert np.abs(recon - x).max() < 1e-12


def test_haar_ll_matches_average_pooling_interior():
    rng = np.random.default_rng(1)
    x = rng.random((64, 64))
    ll = dd.downsample(x, "haar_ll")
    avg = dd.downsample(x, "avgpool")
    assert ll.shape == avg.shape == (32, 32)
    assert np.allclose(ll, avg)


def test_blurpool_is_more_shift_stable_than_maxpool():
    rng = np.random.default_rng(2)
    x = rng.random((128, 128))
    err = {op: dd.shift_error(x, op) for op in ("maxpool", "avgpool", "blurpool", "haar_ll")}
    assert err["maxpool"] > err["avgpool"] > err["blurpool"]
    assert err["haar_ll"] == pytest.approx(err["avgpool"])


def test_maxpool_preserves_a_one_pixel_line_better_than_averaging():
    """Measured, and contrary to the usual narrative: max-picking keeps a 1-px
    line at full amplitude, while averaging halves it and blur attenuates it
    further.  Only keeping all four Haar sub-bands is lossless."""
    x = np.zeros((64, 64))
    x[30, 4:60] = 1.0
    line = np.zeros((64, 64), bool)
    line[30, 4:60] = True
    rmse = {}
    for op in dd.OPERATORS:
        recon = dd.reconstruct(x, op)
        rmse[op] = float(np.sqrt(np.mean((recon[line] - x[line]) ** 2)))
    assert rmse["maxpool"] == pytest.approx(0.0, abs=1e-12)
    assert rmse["haar_full"] == pytest.approx(0.0, abs=1e-12)
    assert rmse["avgpool"] == pytest.approx(0.5)
    assert rmse["haar_ll"] == pytest.approx(rmse["avgpool"])
    assert rmse["blurpool"] > rmse["avgpool"]
    # stability and thin-line amplitude trade off against each other
    assert dd.shift_error(x, "blurpool") < dd.shift_error(x, "maxpool")


def test_reconstruct_preserves_shape_for_odd_sides():
    """DRIVE is 584x565 and CHASEDB1 999x960: odd sides must not shrink the grid."""
    rng = np.random.default_rng(4)
    for shape in ((584, 565), (999, 960), (65, 63), (64, 64)):
        x = rng.random(shape)
        for op in dd.OPERATORS:
            assert dd.reconstruct(x, op).shape == shape, (shape, op)


def test_aggregate_and_markdown_shape():
    rng = np.random.default_rng(3)
    recs = []
    for i in range(3):
        x = rng.random((64, 64))
        rec = {"image_id": str(i), "n": {}}
        for op in dd.OPERATORS:
            recon = dd.reconstruct(x, op)
            rec[op] = {"rmse_all": float(np.sqrt(np.mean((recon - x) ** 2))),
                       "shift_error": dd.shift_error(x, op),
                       "rmse_thin": 0.1, "rmse_mid": 0.2, "rmse_thick": 0.3, "rmse_bg": 0.4}
        recs.append(rec)
    agg = dd.aggregate(recs)
    assert set(agg) == set(dd.OPERATORS)
    assert agg["maxpool"]["rmse_all"]["n"] == 3
    md = dd.build_markdown({"DRIVE": agg})
    assert "maxpool" in md and "haar_full" in md and "shift_error" in md
