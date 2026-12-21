import json
import sys
from dataclasses import replace

import pandas as pd
import pytest
import torch
from autouq.calibrators import EMOS, AxisRole
from autouq.calibrators.mathutils import gaussian_crps

from autocast.scripts.conformal import calibrate, writers
from autocast.scripts.conformal.data import CalibrationSource, TestSource
from autocast.scripts.conformal.settings import ScoringSettings

from .conftest import (
    PAPER_SETTINGS,
    make_grouped_dump,
    make_synthetic_dump,
    save_dump,
    save_settings,
)


def test_calibrate_writes_full_layout_for_all_four_combinations(tmp_path):
    """End-to-end: all four `calib-X__test-Y/` subtrees, every fixed file."""
    new_path = tmp_path / "new.pt"
    paper_valid_path = tmp_path / "paper_valid.pt"
    paper_test_path = tmp_path / "paper_test.pt"

    # b_total=90 so the default 50-trajectory test split still leaves a
    # 40-trajectory calibration pool -- comfortably above the conformal
    # per-alpha floor for every level down to 0.05 (needs >= 19).
    save_dump(make_synthetic_dump(b_total=90, n_frames=8, seed=20), new_path)
    save_dump(make_synthetic_dump(b_total=20, n_frames=8, seed=21), paper_valid_path)
    save_dump(make_synthetic_dump(b_total=20, n_frames=8, seed=22), paper_test_path)

    out_dir = tmp_path / "eval_conformal"
    calibrate.calibrate(
        new_path=new_path,
        paper_valid_path=paper_valid_path,
        paper_test_path=paper_test_path,
        out_dir=out_dir,
        settings=PAPER_SETTINGS,
        device="cpu",  # tiny synthetic data -- GPU launch overhead dominates
    )

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["split"]["balanced_by_scalars"] is False
    assert len(manifest["split"]["new_calibration_idx"]) == 40
    assert len(manifest["split"]["new_test_idx"]) == 50
    # paths relative to the output folder, so it can move between machines
    assert manifest["inputs"]["new"]["path"] == "../new.pt"
    assert manifest["inputs"]["paper_test"]["n_trajectories"] == 20

    readme = (out_dir / "README.md").read_text()
    assert "split once (at random, seed 20260709) into 40 for calibration" in readme
    for calibration_source in CalibrationSource:
        for test_source in TestSource:
            name = f"calib-{calibration_source.value}__test-{test_source.value}"
            assert f"- `{name}/`: calibrated on" in readme
    assert "Amended on" not in readme
    manifest["amendments"] = [
        {"date": "2026-09-22", "git_commit": "abc1234", "change": "Added rows."}
    ]
    writers.write_readme(out_dir, manifest)
    assert (
        "every split.\n\nAmended on 2026-09-22 at commit `abc1234`: Added rows."
        "\n\n## Forecasts"
    ) in (out_dir / "README.md").read_text()

    for calibration_source in CalibrationSource:
        for test_source in TestSource:
            combo_dir = (
                out_dir / f"calib-{calibration_source.value}__test-{test_source.value}"
            )
            assert combo_dir.is_dir()
            for method_name in ("raw", "EMOS", "conformal"):
                method_dir = combo_dir / method_name
                assert (method_dir / "rollout_metrics.csv").exists()
                assert (
                    method_dir / "rollout_metrics_per_timestep_channel_all.csv"
                ).exists()
                assert (method_dir / "per_frame_ingredients.csv").exists()
            assert (combo_dir / "coverage_map.pt").exists()
            assert (combo_dir / "coverage_map_windows.pt").exists()
            assert (combo_dir / "bands.pt").exists()
            assert (combo_dir / "calibrator.pt").exists()
            assert (combo_dir / "sample_fields.pt").exists()
            assert (combo_dir / "dependence.csv").exists()
            assert (combo_dir / "summary.csv").exists()

    calibrator = torch.load(
        out_dir / "calib-new__test-new" / "calibrator.pt", weights_only=False
    )
    assert calibrator["conformal_multiplier"].shape == (8, 4, 4, 2)
    assert calibrator["emos"]["per"] == ("time",)


def test_calibrate_follows_non_default_settings(tmp_path, monkeypatch):
    """Every output follows the settings: nothing is left fixed at the paper's.

    Run through the command line, so that ``--settings`` and ``--split-seed``
    are covered too.
    """
    argv = ["calibrate", "--device", "cpu"]
    for seed, name in enumerate(("new", "paper-valid", "paper-test")):
        path = tmp_path / f"{name}.pt"
        save_dump(make_synthetic_dump(b_total=20, n_frames=4, seed=seed), path)
        argv += [f"--{name}", str(path)]
    scoring = ScoringSettings(
        alpha=0.2,
        levels=(0.5, 0.8),
        windows=((0, 2), (2, 4)),
        n_bootstrap=1,
        n_sample_field_trajectories=2,
    )
    settings = replace(
        PAPER_SETTINGS,
        scoring=scoring,
        split=replace(PAPER_SETTINGS.split, seed=6, test_size=6),
    )
    out_dir = tmp_path / "eval_conformal"
    save_settings(settings, tmp_path / "settings.yaml")
    argv += ["--settings", str(tmp_path / "settings.yaml"), "--split-seed", "7"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out_dir)])
    sample_seeds = []
    run_combination = calibrate.run_combination

    def spy(*args, **kwargs):
        sample_seeds.append(kwargs["sample_seed"])
        run_combination(*args, **kwargs)

    monkeypatch.setattr(calibrate, "run_combination", spy)
    calibrate.main()

    assert sample_seeds == [7] * 4
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["settings"]["scoring"]["n_bootstrap"] == 1
    assert manifest["split"]["seed"] == manifest["settings"]["split"]["seed"] == 7
    assert manifest["windows"] == [[0, 2], [2, 4]]
    assert len(manifest["split"]["new_test_idx"]) == 6
    readme = " ".join((out_dir / "README.md").read_text().split())
    assert "nominal level from 50% to 80%" in readme
    assert "the 2 levels and the channels. The 80% coverage" in readme

    combo_dir = out_dir / "calib-new__test-paper"
    windows = {p.stem for p in (combo_dir / "raw").glob("rollout_coverage_window_*")}
    assert windows == {f"rollout_coverage_window_{w}" for w in ("0-2", "2-4")}
    table = pd.read_csv(combo_dir / "raw" / "rollout_coverage_window_0-2.csv")
    assert list(table["coverage_level"]) == [0.5, 0.8]
    maps = torch.load(combo_dir / "coverage_map_windows.pt")
    assert list(maps["conformal"]) == ["0-2", "2-4"]
    assert torch.load(combo_dir / "bands.pt")["alpha"] == 0.2
    assert torch.load(combo_dir / "sample_fields.pt")["truth"].shape[0] == 2

    summary = pd.read_csv(combo_dir / "summary.csv", index_col="method")
    # one resample has no spread
    assert summary["winkler_80_boot_std"].tolist() == [0, 0, 0]
    # exchangeable data: a band made for another level would sit elsewhere
    assert abs(summary.loc["conformal", "coverage_80"] - 0.8) < 0.05


def test_calibrate_keeps_enough_trajectories_for_the_highest_level(tmp_path):
    """The 95% level needs 19 calibration trajectories, more than alpha=0.1's 9."""
    paths = {}
    for name, b_total in (("new", 40), ("paper_valid", 20), ("paper_test", 5)):
        paths[f"{name}_path"] = tmp_path / f"{name}.pt"
        dump = make_synthetic_dump(b_total=b_total, n_frames=2)
        save_dump(dump, paths[f"{name}_path"])
    out_dir = tmp_path / "out"
    calibrate.calibrate(**paths, out_dir=out_dir, settings=PAPER_SETTINGS, device="cpu")
    split = json.loads((out_dir / "manifest.json").read_text())["split"]
    assert len(split["new_calibration_idx"]) == 19


def test_calibrate_with_balanced_split(tmp_path):
    new_path = tmp_path / "new.pt"
    paper_valid_path = tmp_path / "paper_valid.pt"
    paper_test_path = tmp_path / "paper_test.pt"

    # Paper valid/test sets are 20 (24 for Gray-Scott) trajectories in
    # production -- comfortably above the conformal per-alpha floor for
    # every level down to 0.05 (needs >= 19); mirror that here.
    save_dump(make_grouped_dump(seed=30), new_path)
    save_dump(
        make_synthetic_dump(b_total=24, n_frames=4, height=3, width=3, n_channels=1),
        paper_valid_path,
    )
    save_dump(
        make_synthetic_dump(b_total=24, n_frames=4, height=3, width=3, n_channels=1),
        paper_test_path,
    )

    out_dir = tmp_path / "eval_conformal"
    calibrate.calibrate(
        new_path=new_path,
        paper_valid_path=paper_valid_path,
        paper_test_path=paper_test_path,
        out_dir=out_dir,
        settings=PAPER_SETTINGS,
        balance_by_scalars=True,
        device="cpu",  # tiny synthetic data -- GPU launch overhead dominates
    )

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["split"]["balanced_by_scalars"] is True
    assert len(manifest["split"]["new_calibration_idx"]) == 6 * 17
    assert len(manifest["split"]["new_test_idx"]) == 6 * 8
    assert (out_dir / "calib-new__test-new" / "raw" / "rollout_metrics.csv").exists()


def test_run_combination_is_reproducible_across_runs(tmp_path):
    """Same seed, same inputs -> identical EMOS-sampled diagnostics.

    `.sample()` (EMOS's own and the EMOS+ECC composition's) draws from an
    unseeded generator by default; `run_combination`'s `sample_seed` fixes
    this. Covers `rollout_metrics.csv` (EMOS's crps/ssr, which read
    `.sample()`), `rank_histogram.csv`, and `dependence.csv` (indep/ecc SSR).
    """
    calibration = make_synthetic_dump(b_total=30, n_frames=6, seed=50)
    test = make_synthetic_dump(b_total=20, n_frames=6, seed=51)

    def run_once(out_dir):
        calibrate.run_combination(
            out_dir,
            true_cal=calibration["trues"],
            pred_cal=calibration["preds"],
            true_test=test["trues"],
            pred_test=test["preds"],
            settings=PAPER_SETTINGS.scoring,
            sample_seed=123,
        )

    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    run_once(first_dir)
    run_once(second_dir)

    for relative_path in (
        "EMOS/rollout_metrics.csv",
        "EMOS/rank_histogram.csv",
        "dependence.csv",
    ):
        first = pd.read_csv(first_dir / relative_path)
        second = pd.read_csv(second_dir / relative_path)
        pd.testing.assert_frame_equal(first, second)


def _heterogeneous_frames(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames running from badly under- to badly over-dispersed, with drifting bias."""
    generator = torch.Generator().manual_seed(seed)
    b, t, h, w, c, m = 40, 30, 6, 6, 2, 8
    trues = torch.randn(b, t, h, w, c, generator=generator)
    spread = torch.logspace(-1.5, 1.2, t).view(1, t, 1, 1, 1, 1)
    bias = torch.linspace(-1.0, 1.0, t).view(1, t, 1, 1, 1)
    noise = torch.randn(b, t, h, w, c, m, generator=generator)
    return trues, (trues + bias).unsqueeze(-1) + spread * noise


def _calibration_crps_per_frame(emos, trues, preds):
    mu, sigma = emos._calibrated_mean_std(preds.double())
    return gaussian_crps(mu, sigma, trues.double()).mean(dim=(0, 2, 3, 4))


def test_fit_emos_per_frame_reaches_each_frames_optimum():
    """The joint `EMOS.calibrate` stops early on heterogeneous frames; this does not."""
    trues, preds = _heterogeneous_frames()
    joint = EMOS(per=(AxisRole.TIME,))
    joint.calibrate(trues, preds)
    per_frame = calibrate.fit_emos_per_frame(trues, preds)

    crps_joint = _calibration_crps_per_frame(joint, trues, preds)
    crps_frame = _calibration_crps_per_frame(per_frame, trues, preds)
    assert (crps_frame <= crps_joint + 1e-6).all()
    # the joint fit is measurably short of the optimum on some frame (27-30% here)
    assert ((crps_joint - crps_frame) / crps_frame).max() > 0.1


def test_fit_emos_per_frame_combines_the_single_frame_fits():
    trues, preds = _heterogeneous_frames(seed=1)
    combined = calibrate.fit_emos_per_frame(trues, preds)
    state = calibrate.emos_state_dict(combined)
    beta0 = state["beta0"]
    assert isinstance(beta0, torch.Tensor)
    assert beta0.shape == (trues.shape[1],)

    frame = 7  # the reference is fit the way the function fits: in float64
    single = EMOS(per=(AxisRole.TIME,))
    single.calibrate(
        trues[:, frame : frame + 1].double(), preds[:, frame : frame + 1].double()
    )
    for key, value in calibrate.emos_state_dict(single).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(state[key][frame : frame + 1], value.float())
    torch.testing.assert_close(
        combined.predict(preds, alphas=0.1)[:, frame : frame + 1],
        single.predict(preds[:, frame : frame + 1], alphas=0.1).float(),
    )


def test_fit_emos_per_frame_does_not_stall_in_float32():
    """Float32 inputs reach the same per-frame optimum as float64 inputs.

    Fitting these frames in float32 left 2 of 8 frames' ``gamma0`` at its
    initial value (calibration CRPS 0.2192 vs 0.2141 at frame 1).
    """
    data = make_synthetic_dump(
        b_total=25, n_frames=8, height=16, width=16, n_channels=2, n_members=6, seed=60
    )
    trues, preds = data["trues"], data["preds"]
    from_f32 = calibrate.fit_emos_per_frame(trues, preds)
    from_f64 = calibrate.fit_emos_per_frame(trues.double(), preds.double())
    beta0 = calibrate.emos_state_dict(from_f32)["beta0"]
    assert isinstance(beta0, torch.Tensor)
    assert beta0.dtype == torch.float32
    torch.testing.assert_close(
        _calibration_crps_per_frame(from_f32, trues, preds),
        _calibration_crps_per_frame(from_f64, trues, preds),
        rtol=1e-5,
        atol=0.0,
    )


def test_emos_state_dict_refuses_an_unfitted_emos():
    with pytest.raises(RuntimeError, match="calibrate must be called"):
        calibrate.emos_state_dict(EMOS(per=(AxisRole.TIME,)))


def test_calibrate_balanced_split_needs_constant_scalars(tmp_path):
    for name in ("new", "paper_valid", "paper_test"):
        save_dump(make_synthetic_dump(b_total=30, n_frames=2), tmp_path / f"{name}.pt")
    with pytest.raises(ValueError, match="requires constant_scalars"):
        calibrate.calibrate(
            new_path=tmp_path / "new.pt",
            paper_valid_path=tmp_path / "paper_valid.pt",
            paper_test_path=tmp_path / "paper_test.pt",
            out_dir=tmp_path / "out",
            settings=PAPER_SETTINGS,
            balance_by_scalars=True,
            device="cpu",
        )
