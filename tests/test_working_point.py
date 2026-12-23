import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_TOOL = Path(__file__).resolve().parents[1] / "tools" / "working_point.py"
_spec = importlib.util.spec_from_file_location("working_point", _TOOL)
wp = importlib.util.module_from_spec(_spec)
sys.modules["working_point"] = wp
_spec.loader.exec_module(wp)

CAL = {"thin_max": 3.0, "mid_max": 6.0, "region_dilate": 2, "pixel_size_um": None}


def _case(offset=0.0, n=6, size=48, seed=0):
    """Overlapping score distributions, so specificity is NOT saturated at 1.0
    and matching it pins the threshold down uniquely.  Clipping is avoided so a
    pure offset stays an exact offset."""
    rng = np.random.default_rng(seed)
    probs, masks, fovs = [], [], []
    for _ in range(n):
        gt = np.zeros((size, size), np.uint8)
        gt[10:13, 4:44] = 1
        gt[30:39, 4:44] = 1
        fov = np.ones((size, size), np.uint8)
        base = np.where(gt > 0, 0.58, 0.42) + rng.normal(0, 0.08, (size, size))
        p = np.clip(base + offset, 0.01, 0.99).astype(np.float32)
        probs.append(p)
        masks.append(gt)
        fovs.append(fov)
    return np.stack(probs), np.stack(masks), np.stack(fovs)


def test_threshold_for_spec_hits_the_target():
    probs, masks, fovs = _case()
    target = 0.95
    t = wp.threshold_for_spec(probs, masks, fovs, target)
    assert wp._macro_spec(probs, masks, fovs, t) == pytest.approx(target, abs=2e-3)
    # specificity is monotone in the threshold
    assert wp._macro_spec(probs, masks, fovs, 0.2) < wp._macro_spec(probs, masks, fovs, 0.8)


def test_pure_operating_point_shift_vanishes_at_matched_specificity():
    """The whole reason this tool exists: a +0.10 offset changes every t=0.5
    metric but must be indistinguishable once specificity is matched."""
    base_p, masks, fovs = _case(offset=0.0)
    shift_p, _, _ = _case(offset=0.10)

    b05 = wp.macro_at(base_p, masks, fovs, 0.5, CAL)
    s05 = wp.macro_at(shift_p, masks, fovs, 0.5, CAL)
    # the shifted arm predicts more foreground: higher recall, lower specificity
    assert s05["se"]["mean"] > b05["se"]["mean"]
    assert s05["sp"]["mean"] < b05["sp"]["mean"]
    assert s05["cl_dice"]["mean"] != pytest.approx(b05["cl_dice"]["mean"])

    target = b05["sp"]["mean"]
    assert 0.5 < target < 0.95  # not saturated, so the threshold is identifiable
    t_shift = wp.threshold_for_spec(shift_p, masks, fovs, target)
    assert t_shift == pytest.approx(0.60, abs=0.01)
    sm = wp.macro_at(shift_p, masks, fovs, t_shift, CAL)
    for key in ("f1", "cl_dice", "thin_recall"):
        assert sm[key]["mean"] == pytest.approx(b05[key]["mean"], abs=1e-6), key


def test_analyse_reports_all_four_modes():
    probs, masks, fovs = _case()
    r = wp.analyse(probs, masks, fovs, CAL, target_spec=None, sweep=5)
    assert set(r) == {"threshold_free", "at_0.5", "matched_spec", "sweep"}
    assert 0.0 <= r["threshold_free"]["auc_roc"] <= 1.0
    assert r["at_0.5"]["threshold"] == 0.5
    assert r["matched_spec"]["achieved_specificity"] == pytest.approx(
        r["at_0.5"]["specificity"], abs=2e-3)
    assert len(r["sweep"]) == 5
    assert [s["threshold"] for s in r["sweep"]] == sorted(s["threshold"] for s in r["sweep"])


def test_markdown_contains_both_operating_points_and_delta():
    probs, masks, fovs = _case()
    arms = {"base": wp.analyse(probs, masks, fovs, CAL, None, 0)}
    shifted, _, _ = _case(offset=0.10)
    arms["shift"] = wp.analyse(shifted, masks, fovs, CAL, arms["base"]["at_0.5"]["sp"], 0)
    md = wp.build_markdown(arms, "base")
    assert "匹配 specificity" in md and "base" in md and "shift" in md
    assert "ΔclDice" in md
    # the matched-spec clDice delta must be ~0 for a pure offset
    row = [line for line in md.splitlines() if line.startswith("| shift |")][-1]
    delta = float(row.strip("|").split("|")[2].strip())
    assert abs(delta) < 1e-6


def test_evaluate_run_saves_probability_maps(tmp_path, config_factory):
    from udgw.config import RunConfig
    from udgw.evaluate import evaluate_run
    from udgw.train import fit

    cfg = RunConfig.from_dict(config_factory(name="probs_run"))
    cfg.validate()
    fit(cfg, device="cpu")
    res = evaluate_run(cfg.resolve_run_dir(), checkpoint="best", split="val",
                       device="cpu", protocol_dir=tmp_path / "protocol", save_probs=True)
    assert res["probs_npz"] is not None
    z = np.load(res["probs_npz"], allow_pickle=False)
    assert set(z) >= {"probs", "masks", "fovs", "image_ids"}
    assert z["probs"].shape[0] == res["n_images"] == 2
    assert z["probs"].dtype == np.float16
    assert [str(s) for s in z["image_ids"]] == [r for r in
                                               [line.split(",")[0] for line in
                                                Path(res["per_image_csv"]).read_text(
                                                    encoding="utf-8").splitlines()[1:]]]
    # without the flag nothing is written
    plain = evaluate_run(cfg.resolve_run_dir(), checkpoint="best", split="val",
                         device="cpu", protocol_dir=tmp_path / "protocol")
    assert plain["probs_npz"] is None
