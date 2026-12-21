import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from autouq.calibrators.conformal import Ensemble

from autocast.scripts.conformal import data, scoring, sufficiency
from autocast.scripts.conformal.calibrate import fit_emos_per_frame
from autocast.scripts.conformal.data import load_prediction_dump
from autocast.scripts.conformal.settings import ScoringSettings

from .conftest import (
    PAPER_SETTINGS,
    make_synthetic_dump,
    save_dump,
    save_settings,
)


def _settings(k_grid, n_draws):
    sweep = replace(PAPER_SETTINGS.sufficiency, k_grid=k_grid, n_draws=n_draws)
    return replace(PAPER_SETTINGS, sufficiency=sweep)


def test_sufficiency_writes_expected_files(tmp_path):
    new_path = tmp_path / "new.pt"
    save_dump(make_synthetic_dump(b_total=90, n_frames=6, seed=40), new_path)

    out_dir = tmp_path / "eval_conformal"
    sufficiency.sufficiency(
        new_path=new_path,
        out_dir=out_dir,
        settings=_settings(k_grid=(9, 15, 30), n_draws=3),
        device="cpu",  # tiny synthetic data -- GPU launch overhead dominates
    )

    sufficiency_dir = out_dir / "data_sufficiency"
    result = json.loads((sufficiency_dir / "sufficiency.json").read_text())
    assert result["k_grid"] == [9, 15, 30]
    assert set(result["by_K"]["9"]) == {"raw", "EMOS", "conformal"}
    assert result["by_K"]["30"]["conformal"]["cov"]["n_draws_used"] == 3

    summary = pd.read_csv(sufficiency_dir / "sufficiency.csv")
    assert len(summary) == len({9, 15, 30}) * 3  # 3 methods per K
    per_frame = pd.read_csv(sufficiency_dir / "sufficiency_per_frame.csv")
    assert set(per_frame["frame"]) == set(range(6))


def test_sufficiency_follows_non_default_settings(tmp_path, monkeypatch):
    """The sweep's scores equal ones rebuilt by hand at the chosen settings.

    Run through the command line, so that ``--settings`` and the three
    overrides are covered too.
    """
    alpha, seed, k, n_draws = 0.2, 7, 5, 3
    dump = make_synthetic_dump(b_total=20, n_frames=4)
    save_dump(dump, tmp_path / "new.pt")
    settings = replace(
        PAPER_SETTINGS,
        scoring=ScoringSettings(alpha, (0.5, 0.8), ((0, 4),), 1, 1),
        split=replace(PAPER_SETTINGS.split, test_size=6),
    )
    save_settings(settings, tmp_path / "settings.yaml")
    argv = ["sufficiency", "--device", "cpu", "--new", str(tmp_path / "new.pt")]
    argv += ["--out", str(tmp_path), "--settings", str(tmp_path / "settings.yaml")]
    argv += ["--split-seed", str(seed), "--k-grid", str(k), "--n-draws", str(n_draws)]
    monkeypatch.setattr(sys, "argv", argv)
    sufficiency.main()

    result_path = tmp_path / "data_sufficiency" / "sufficiency.json"
    result = json.loads(result_path.read_text())
    assert result["alpha"] == alpha

    trues, preds = dump["trues"], dump["preds"]
    split = data.fixed_split(20, test_size=6, seed=seed, min_calibration=4)
    true_test, pred_test = trues[split.test], preds[split.test]

    def scores(lower, upper):
        coverage = scoring.band_coverage(true_test, lower, upper).mean()
        winkler = scoring.band_winkler(true_test, lower, upper, alpha).mean()
        return [float(coverage), float(winkler)]

    def predicted(calibrator):
        bands = calibrator.predict(pred_test, alphas=alpha)
        return scores(bands[..., 0, 0], bands[..., 1, 0])

    raw_lower, raw_upper = scoring.raw_interval_multi(pred_test, [1 - alpha])
    expected = {"raw": [scores(raw_lower[..., 0], raw_upper[..., 0])]}
    expected["conformal"] = []
    for draw in range(n_draws):
        subset = data.draw_calibration_subset(split.calibration, k, draw, seed0=seed)
        conformal = Ensemble(mode="std")
        conformal.calibrate(trues[subset], preds[subset])
        expected["conformal"].append(predicted(conformal))
        if draw == 0:
            emos = fit_emos_per_frame(trues[subset], preds[subset])
            expected["EMOS"] = [predicted(emos)]

    assert set(result["by_K"]) == {str(k)}
    for method, draws in expected.items():
        entry = result["by_K"][str(k)][method]
        observed = [entry[score]["lead_avg_mean"] for score in ("cov", "wink")]
        assert entry["cov"]["n_draws_used"] == len(draws)
        assert observed == pytest.approx(np.mean(draws, axis=0), rel=1e-5), method


def test_sufficiency_filters_k_grid_to_pool_size(tmp_path):
    # The paper's test_size=50, at least 9 for calibration -> pool = max(b_total-50, 9);
    # b_total=65 gives a pool of exactly 15, so k_grid (9, 15, 100) filters
    # down to [9, 15].
    new_path = tmp_path / "new.pt"
    save_dump(make_synthetic_dump(b_total=65, n_frames=4, seed=41), new_path)
    dump = load_prediction_dump(new_path)

    result = sufficiency.run_sufficiency(
        dump, settings=_settings(k_grid=(9, 15, 100), n_draws=2)
    )

    assert result["k_grid"] == [9, 15]
    assert result["k_grid_requested"] == [9, 15, 100]


def test_sufficiency_usage_errors(tmp_path):
    save_dump(make_synthetic_dump(b_total=30, n_frames=2), tmp_path / "new.pt")
    new_dump = load_prediction_dump(tmp_path / "new.pt")
    with pytest.raises(ValueError, match="requires constant_scalars"):
        sufficiency.run_sufficiency(
            new_dump, settings=PAPER_SETTINGS, balance_by_scalars=True
        )
    with pytest.raises(ValueError, match="no K in grid"):
        sufficiency.run_sufficiency(
            new_dump, settings=_settings(k_grid=(500,), n_draws=1)
        )
    with pytest.raises(ValueError, match="n_draws must be"):
        _settings(k_grid=(9,), n_draws=0)
