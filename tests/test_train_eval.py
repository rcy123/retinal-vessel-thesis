import json
from pathlib import Path

import pytest

from udgw.config import ConfigError, RunConfig
from udgw.evaluate import EvaluationError, evaluate_run
from udgw.protocol import BlindReuseError, EvaluationLedger, ProtocolError
from udgw.train import fit

_VOLATILE = {"seconds"}


def _strip(records):
    return [{k: v for k, v in r.items() if k not in _VOLATILE} for r in records]


def test_fit_artifacts_and_reproducibility(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory())
    cfg.validate()
    run_a = tmp_path / "A"
    res_a = fit(cfg, run_dir=run_a, device="cpu")
    run_b = tmp_path / "B"
    res_b = fit(cfg, run_dir=run_b, device="cpu")

    for name in ("split.json", "preprocess.json", "history.jsonl", "latest.pt", "best.pt", "summary.json"):
        assert (run_a / name).exists(), name
    assert len(res_a["history"]) == 2
    assert _strip(res_a["history"]) == _strip(res_b["history"])
    assert res_a["best"] == res_b["best"]
    assert res_a["best"]["epoch"] in (1, 2)
    assert res_a["best"]["metric"] == "macro_auc"

    split_doc = json.loads((run_a / "split.json").read_text(encoding="utf-8"))
    assert split_doc["hash"]
    assert len(split_doc["train_ids"]) + len(split_doc["val_ids"]) + len(split_doc["test_ids"]) == 8

    import torch

    ck = torch.load(run_a / "best.pt", map_location="cpu", weights_only=False)
    assert ck["config_hash"] == cfg.config_hash()
    assert ck["split"]["hash"] == split_doc["hash"]
    assert set(ck["model_state"]) and ck["epoch"] in (1, 2)
    assert ck["selection"]["threshold"] == 0.5


def test_resume_is_bitwise_consistent(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory())
    full_dir = tmp_path / "full"
    full = fit(cfg, run_dir=full_dir, device="cpu")

    part_dir = tmp_path / "part"
    part1 = fit(cfg, run_dir=part_dir, device="cpu", max_epochs=1)
    assert len(part1["history"]) == 1
    part2 = fit(cfg, run_dir=part_dir, resume=True, device="cpu")
    assert len(part2["history"]) == 2
    assert _strip(part2["history"])[1] == _strip(full["history"])[1]

    # changing the config between runs must be refused on resume
    changed = RunConfig.from_dict(config_factory())
    changed.optim.lr = 5e-4
    with pytest.raises(ConfigError, match="resume config differs"):
        fit(changed, run_dir=part_dir, resume=True, device="cpu")
    with pytest.raises(ConfigError, match="does not exist"):
        fit(cfg, run_dir=tmp_path / "missing", resume=True, device="cpu")


def test_evaluate_writes_per_image_csv_and_ledger(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory())
    run_dir = tmp_path / "run"
    fit(cfg, run_dir=run_dir, device="cpu")
    proto = tmp_path / "protocol"
    out = tmp_path / "eval_out"

    res = evaluate_run(run_dir, checkpoint="best", split="test", device="cpu",
                       out_dir=out, protocol_dir=proto)
    assert res["role"] == "exploratory"
    assert res["n_images"] == 2
    assert (out / "per_image_test.csv").exists()
    rows = (out / "per_image_test.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 3
    assert "f1" in rows[0] and "cl_dice" in rows[0] and "hd95" in rows[0]
    assert "mean" in res["metrics"]["f1"]
    ledger = EvaluationLedger(proto / "evaluation_ledger.jsonl")
    records = ledger.records()
    assert len(records) == 1
    assert records[0]["role"] == "exploratory" and records[0]["dataset"] == "DRIVE"

    val_res = evaluate_run(run_dir, checkpoint="latest", split="val", device="cpu",
                           out_dir=out, protocol_dir=proto)
    assert val_res["role"] == "dev"
    assert len(EvaluationLedger(proto / "evaluation_ledger.jsonl").records()) == 2

    with pytest.raises(ProtocolError):
        evaluate_run(run_dir, checkpoint="best", split="test", role="blind", device="cpu",
                     out_dir=out, protocol_dir=proto)
    with pytest.raises(EvaluationError, match="checkpoint not found"):
        evaluate_run(run_dir, checkpoint="nope", split="test", device="cpu",
                     out_dir=out, protocol_dir=proto)


def test_ema_dice_loss_and_short_schedule(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory(
        loss={"name": "bce_dice", "dice_weight": 1.0},
        train={"epochs": 1, "patches_per_epoch": 4, "batch_size": 2, "grad_accum": 2, "ema_decay": 0.9},
        schedule={"name": "cosine", "unit": "epoch", "eta_min": 1e-5, "warmup_updates": 0},
        select={"metric": "macro_f1"},
    ))
    cfg.validate()
    run_dir = tmp_path / "ema_run"
    res = fit(cfg, run_dir=run_dir, device="cpu")
    assert len(res["history"]) == 1
    import torch

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ck["ema_state"] is not None
    assert ck["best"]["metric"] == "macro_f1"
    # weights used for evaluation are the EMA weights
    assert all(torch.equal(ck["model_state"][k], ck["ema_state"][k]) for k in ck["model_state"])


def test_three_fold_oof_sweep_covers_development_pool(tmp_path, config_factory):
    """Fit every fold, evaluate its held-out images, merge into one OOF table."""
    from udgw.cli import main
    from udgw.stats import read_per_image

    n_folds = 3
    run_dirs, held_out = [], []
    for k in range(n_folds):
        cfg = RunConfig.from_dict(config_factory(
            name="cv", split={"strategy": "image", "n_folds": n_folds, "fold": k},
        ))
        cfg.validate()
        run_dir = cfg.resolve_run_dir()
        assert run_dir == tmp_path / "runs" / "cv" / f"fold_{k}"
        fit(cfg, device="cpu")
        split_doc = json.loads((run_dir / "split.json").read_text(encoding="utf-8"))
        assert split_doc["n_folds"] == n_folds and split_doc["fold"] == k
        assert len(split_doc["val_ids"]) == 2 and len(split_doc["train_ids"]) == 4
        held_out.extend(split_doc["val_ids"])
        evaluate_run(run_dir, checkpoint="best", split="val", device="cpu",
                     protocol_dir=tmp_path / "protocol")
        run_dirs.append(run_dir)

    # the synthetic DRIVE development pool is 21..26; official test 01/02 stays untouched
    assert sorted(held_out) == [str(i) for i in range(21, 27)]

    out = tmp_path / "oof.csv"
    assert main(["oof", "--runs", *[str(r) for r in run_dirs], "--out", str(out)]) == 0
    merged = read_per_image(out)
    assert set(merged) == {str(i) for i in range(21, 27)}
    assert all("f1" in row and "cl_dice" in row for row in merged.values())

    # a duplicated fold and a plain holdout run must both be refused
    assert main(["oof", "--runs", str(run_dirs[0]), str(run_dirs[0]), "--out", str(out)]) == 1
    plain = RunConfig.from_dict(config_factory(name="plain"))
    fit(plain, device="cpu")
    assert main(["oof", "--runs", str(plain.resolve_run_dir()), "--out", str(out)]) == 1


def test_preprocessing_hyperparameters_reach_the_fitted_state(tmp_path, config_factory):
    """Green-channel training must be expressible in config, not by editing code."""
    import torch

    cfg = RunConfig.from_dict(config_factory(
        name="green",
        preprocess={"mode": "green", "clahe_clip": 2.0, "clahe_tile": 8, "gamma": 1.2},
        model={"name": "unet", "params": {"base_channels": 4, "in_channels": 1, "out_channels": 1}},
    ))
    cfg.validate()
    run_dir = cfg.resolve_run_dir()
    fit(cfg, device="cpu")

    state = json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))
    assert state["mode"] == "green"
    assert state["clahe_clip"] == 2.0 and state["clahe_tile"] == 8 and state["gamma"] == 1.2
    assert len(state["mean"]) == len(state["std"]) == 1  # one channel, not three

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    assert ck["preprocess_state"]["mode"] == "green"
    assert ck["config"]["preprocess"]["gamma"] == 1.2


def test_reusing_preprocess_state_with_other_settings_is_refused(tmp_path, config_factory):
    cfg = RunConfig.from_dict(config_factory(name="pp"))
    fit(cfg, device="cpu")
    changed = RunConfig.from_dict(config_factory(name="pp", preprocess={"gamma": 1.2}))
    with pytest.raises(ConfigError, match="different preprocessing settings"):
        fit(changed, device="cpu")


def test_evaluation_records_the_caliber_definition(tmp_path, config_factory):
    """The same column name means a different vessel population under other settings."""
    from udgw.protocol import EvaluationLedger

    cfg = RunConfig.from_dict(config_factory(
        name="cal", caliber={"pixel_size_um": 2.0, "thin_max": 6.0, "mid_max": 12.0},
    ))
    cfg.validate()
    run_dir = cfg.resolve_run_dir()
    fit(cfg, device="cpu")
    proto = tmp_path / "protocol"
    res = evaluate_run(run_dir, checkpoint="best", split="val", device="cpu", protocol_dir=proto)

    assert res["caliber"] == {"unit": "um", "pixel_size_um": 2.0, "thin_max": 6.0,
                              "mid_max": 12.0, "region_dilate_px": 2}
    summary = json.loads((run_dir / "eval_val" / "summary_val.json").read_text(encoding="utf-8"))
    assert summary["caliber"]["unit"] == "um"
    record = EvaluationLedger(proto / "evaluation_ledger.jsonl").records()[-1]
    assert record["caliber"]["pixel_size_um"] == 2.0

    # the default definition is reported as pixels, not silently assumed physical
    plain = RunConfig.from_dict(config_factory(name="cal_px"))
    fit(plain, device="cpu")
    res_px = evaluate_run(plain.resolve_run_dir(), checkpoint="best", split="val",
                          device="cpu", protocol_dir=proto)
    assert res_px["caliber"]["unit"] == "px" and res_px["caliber"]["pixel_size_um"] is None


def _trained_drive(tmp_path, config_factory, name="src"):
    cfg = RunConfig.from_dict(config_factory(name=name))
    cfg.validate()
    fit(cfg, device="cpu")
    return cfg.resolve_run_dir()


def test_cross_dataset_evaluation_uses_the_target_ids_and_role(tmp_path, config_factory, mini_drive):
    from conftest import make_synthetic_chasedb1
    from udgw.protocol import EvaluationLedger

    make_synthetic_chasedb1(mini_drive.parent)
    run_dir = _trained_drive(tmp_path, config_factory)
    proto = tmp_path / "protocol"

    res = evaluate_run(run_dir, checkpoint="best", split="test", device="cpu",
                       protocol_dir=proto, target_dataset="CHASEDB1")
    assert res["dataset"] == "CHASEDB1" and res["source_dataset"] == "DRIVE"
    assert res["target_dataset"] == "CHASEDB1"
    assert res["role"] == "exploratory"
    assert res["n_images"] == 4  # subjects 11/12, both eyes
    csv_path = Path(res["per_image_csv"])
    assert csv_path.name == "per_image_CHASEDB1_test.csv"
    assert csv_path.parent.name == "eval_CHASEDB1_test"
    ids = [line.split(",")[0] for line in csv_path.read_text(encoding="utf-8").splitlines()[1:]]
    assert sorted(ids) == ["Image_11L", "Image_11R", "Image_12L", "Image_12R"]

    record = EvaluationLedger(proto / "evaluation_ledger.jsonl").records()[-1]
    assert record["dataset"] == "CHASEDB1" and record["source_dataset"] == "DRIVE"

    # the source evaluation is untouched and still available
    src = evaluate_run(run_dir, checkpoint="best", split="test", device="cpu", protocol_dir=proto)
    assert src["dataset"] == "DRIVE" and src["n_images"] == 2
    assert Path(src["per_image_csv"]).name == "per_image_test.csv"

    # 'all' covers the target development images too
    every = evaluate_run(run_dir, checkpoint="best", split="all", device="cpu",
                         protocol_dir=proto, target_dataset="CHASEDB1")
    assert every["n_images"] == 8


def test_cross_dataset_blind_guard_follows_the_target_not_the_source(tmp_path, config_factory, mini_drive):
    from conftest import make_synthetic_hrf

    make_synthetic_hrf(mini_drive.parent, n=3)
    run_dir = _trained_drive(tmp_path, config_factory, name="src_blind")
    proto = tmp_path / "protocol"

    res = evaluate_run(run_dir, checkpoint="best", split="test", device="cpu",
                       protocol_dir=proto, target_dataset="HRF")
    assert res["role"] == "blind" and res["dataset"] == "HRF" and res["n_images"] == 3

    # HRF may be used once; a second cross-domain evaluation is refused
    with pytest.raises(BlindReuseError, match="HRF"):
        evaluate_run(run_dir, checkpoint="best", split="test", device="cpu",
                     protocol_dir=proto, target_dataset="HRF")
    # the source dataset is not blind, so its own evaluation is still allowed
    assert evaluate_run(run_dir, checkpoint="best", split="test", device="cpu",
                        protocol_dir=proto)["role"] == "exploratory"


def test_cross_dataset_invalid_combinations_are_refused(tmp_path, config_factory, mini_drive):
    from conftest import make_synthetic_chasedb1

    make_synthetic_chasedb1(mini_drive.parent)
    run_dir = _trained_drive(tmp_path, config_factory, name="src_bad")
    proto = tmp_path / "protocol"
    with pytest.raises(EvaluationError, match="no source validation split"):
        evaluate_run(run_dir, split="val", device="cpu", protocol_dir=proto, target_dataset="CHASEDB1")
    with pytest.raises(EvaluationError, match="needs target_dataset"):
        evaluate_run(run_dir, split="all", device="cpu", protocol_dir=proto)
    with pytest.raises(EvaluationError, match="unknown split"):
        evaluate_run(run_dir, split="bogus", device="cpu", protocol_dir=proto)
    # naming the source dataset is not a cross-domain evaluation
    same = evaluate_run(run_dir, split="test", device="cpu", protocol_dir=proto, target_dataset="DRIVE")
    assert same["target_dataset"] is None and same["dataset"] == "DRIVE"
