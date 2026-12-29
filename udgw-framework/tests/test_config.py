import json

import pytest

from udgw.config import ConfigError, RunConfig, load_config


def test_default_config_roundtrip_and_hash():
    cfg = RunConfig()
    cfg.validate()
    again = RunConfig.from_dict(cfg.to_dict())
    assert again.config_hash() == cfg.config_hash()
    changed = RunConfig.from_dict(cfg.to_dict())
    changed.seed += 1
    assert changed.config_hash() != cfg.config_hash()


def test_unknown_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        RunConfig.from_dict({"name": "x", "typo_field": 1})


def test_unknown_nested_field_is_rejected():
    with pytest.raises(ConfigError, match="unknown field"):
        RunConfig.from_dict({"train": {"epochs": 3, "batchsize": 8}})


def test_validation_rejects_bad_values():
    bad = RunConfig.from_dict({"train": {"patches_per_epoch": 10, "batch_size": 4, "grad_accum": 2}})
    with pytest.raises(ConfigError, match="divisible"):
        bad.validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"select": {"threshold": 1.5}}).validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"dataset": "LISA"}).validate()
    with pytest.raises(ConfigError):
        RunConfig.from_dict({"split": {"val_fraction": 0.0}}).validate()


def test_load_config_from_file(tmp_path):
    cfg = RunConfig(name="from_file")
    path = tmp_path / "cfg.json"
    cfg.save(path)
    loaded = load_config(path)
    assert loaded == cfg
    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigError, match="not found"):
        load_config(missing)


def test_load_config_bad_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        load_config(path)


def test_config_factory_is_valid(config_factory):
    cfg = RunConfig.from_dict(config_factory())
    cfg.validate()
    assert json.dumps(cfg.to_dict())[:1] == "{"


def test_fold_config_validation():
    RunConfig.from_dict({"split": {"n_folds": 5, "fold": 4}}).validate()
    with pytest.raises(ConfigError, match="n_folds must be >= 1"):
        RunConfig.from_dict({"split": {"n_folds": 0}}).validate()
    with pytest.raises(ConfigError, match="fold must be in"):
        RunConfig.from_dict({"split": {"n_folds": 5, "fold": 5}}).validate()
    with pytest.raises(ConfigError, match="fold must be in"):
        RunConfig.from_dict({"split": {"n_folds": 1, "fold": 1}}).validate()


def test_fold_runs_get_separate_directories():
    plain = RunConfig.from_dict({"name": "exp", "output_dir": "runs"})
    assert plain.resolve_run_dir().as_posix() == "runs/exp"
    for k in range(3):
        cfg = RunConfig.from_dict({"name": "exp", "output_dir": "runs",
                                   "split": {"n_folds": 3, "fold": k}})
        assert cfg.resolve_run_dir().as_posix() == f"runs/exp/fold_{k}"
    # a fold change is a semantic change and must alter the config hash
    a = RunConfig.from_dict({"split": {"n_folds": 3, "fold": 0}})
    b = RunConfig.from_dict({"split": {"n_folds": 3, "fold": 1}})
    assert a.config_hash() != b.config_hash()


def test_preprocess_validation():
    RunConfig.from_dict({"preprocess": {"mode": "green", "clahe_clip": 2.0,
                                        "clahe_tile": 8, "gamma": 1.2}}).validate()
    for bad in ({"mode": "cmyk"}, {"clahe_clip": 0.0}, {"clahe_tile": 0}, {"gamma": 0.0}):
        with pytest.raises(ConfigError, match="preprocess"):
            RunConfig.from_dict({"preprocess": bad}).validate()


def test_preprocess_defaults_do_not_change_config_hash():
    cfg = RunConfig()
    assert "preprocess" not in cfg.to_dict()
    changed = RunConfig.from_dict({"preprocess": {"mode": "green"}})
    assert changed.to_dict()["preprocess"]["mode"] == "green"
    assert changed.config_hash() != cfg.config_hash()
    assert RunConfig.from_dict(changed.to_dict()).config_hash() == changed.config_hash()


def test_legacy_config_without_fold_or_preprocess_blocks_keeps_its_hash():
    """Checkpoints written before these fields existed must still resume/audit."""
    legacy = {
        "name": "legacy", "seed": 1, "dataset": "DRIVE", "data_root": None,
        "output_dir": "runs", "protocol_dir": None,
        "split": {"strategy": "image", "val_fraction": 0.2, "split_seed": 3407},
        "model": {"name": "unet", "params": {"in_channels": 3, "out_channels": 1, "base_channels": 64}},
        "loss": {"name": "bce", "dice_weight": 1.0},
        "optim": {"name": "adam", "lr": 5e-4, "weight_decay": 1e-5, "grad_clip": 0.0},
        "schedule": {"name": "cosine", "unit": "update", "eta_min": 1e-6, "warmup_updates": 0},
        "train": {"epochs": 40, "patches_per_epoch": 16000, "batch_size": 32, "grad_accum": 2,
                  "amp": False, "num_workers": 0, "early_stop_patience": 10, "ema_decay": 0.0,
                  "deterministic": True, "save_every": 10, "init_from": None},
        "patch": {"size": 128, "foreground_fraction": 0.0, "augment": True},
        "infer": {"patch_size": 128, "stride": 64, "batch_size": 16, "amp": False},
        "select": {"metric": "macro_auc", "threshold": 0.5},
    }
    cfg = RunConfig.from_dict(legacy)
    cfg.validate()
    assert cfg.to_dict() == legacy
    assert cfg.preprocess.mode == "rgb" and cfg.split.n_folds == 1

    # adding either block explicitly at its default must not change the hash
    with_defaults = json.loads(json.dumps(legacy))
    with_defaults["split"].update({"n_folds": 1, "fold": 0})
    with_defaults["preprocess"] = {"mode": "rgb", "clahe_clip": 3.0, "clahe_tile": 16, "gamma": 1.5}
    assert RunConfig.from_dict(with_defaults).config_hash() == cfg.config_hash()

    # a real change to either must change it
    for override in ({"split": {"n_folds": 5, "fold": 0}}, {"preprocess": {"mode": "green"}}):
        assert RunConfig.from_dict({**legacy, **override}).config_hash() != cfg.config_hash()


def test_caliber_validation_and_description():
    RunConfig.from_dict({"caliber": {"pixel_size_um": 6.7, "thin_max": 20.0,
                                     "mid_max": 40.0, "region_dilate": 2}}).validate()
    for bad in ({"pixel_size_um": 0.0}, {"pixel_size_um": -1.0}, {"thin_max": 0.0},
                {"thin_max": 6.0, "mid_max": 3.0}, {"region_dilate": -1}):
        with pytest.raises(ConfigError, match="caliber"):
            RunConfig.from_dict({"caliber": bad}).validate()

    default = RunConfig().caliber
    assert default.describe() == {"unit": "px", "pixel_size_um": None, "thin_max": 3.0,
                                  "mid_max": 6.0, "region_dilate_px": 2}
    physical = RunConfig.from_dict({"caliber": {"pixel_size_um": 6.7, "thin_max": 20.0,
                                                "mid_max": 40.0}}).caliber
    assert physical.describe()["unit"] == "um"
    assert physical.metric_kwargs()["pixel_size_um"] == 6.7


def test_caliber_defaults_do_not_change_config_hash():
    cfg = RunConfig()
    assert "caliber" not in cfg.to_dict()
    changed = RunConfig.from_dict({"caliber": {"pixel_size_um": 6.7}})
    assert changed.to_dict()["caliber"]["pixel_size_um"] == 6.7
    assert changed.config_hash() != cfg.config_hash()
    assert RunConfig.from_dict(changed.to_dict()).config_hash() == changed.config_hash()


def test_freq_aug_and_band_loss_validation():
    RunConfig.from_dict({"freq_aug": {"mode": "hf_boost", "probability": 0.5,
                                      "lp_sigma": 2.0, "alpha_max": 1.0}}).validate()
    for bad in ({"mode": "dwt"}, {"probability": 1.5}, {"lp_sigma": 0.0}, {"alpha_max": -1.0}):
        with pytest.raises(ConfigError, match="freq_aug"):
            RunConfig.from_dict({"freq_aug": bad}).validate()
    RunConfig.from_dict({"loss": {"name": "bce_dice_band", "dice_weight": 1.0,
                                  "band_weight": 3.0}}).validate()
    with pytest.raises(ConfigError, match="band_weight"):
        RunConfig.from_dict({"loss": {"name": "bce_dice_band"}}).validate()
    with pytest.raises(ConfigError, match="band_weight"):
        RunConfig.from_dict({"loss": {"name": "bce", "band_weight": -1.0}}).validate()


def test_freq_aug_defaults_do_not_change_config_hash():
    cfg = RunConfig()
    assert "freq_aug" not in cfg.to_dict()
    assert "band_weight" not in cfg.to_dict()["loss"]
    changed = RunConfig.from_dict({"freq_aug": {"mode": "hf_boost"}})
    assert changed.config_hash() != cfg.config_hash()
    assert RunConfig.from_dict(changed.to_dict()).config_hash() == changed.config_hash()
    band = RunConfig.from_dict({"loss": {"name": "bce_dice_band", "band_weight": 3.0}})
    assert band.to_dict()["loss"]["band_weight"] == 3.0
    assert RunConfig.from_dict(band.to_dict()).config_hash() == band.config_hash()

