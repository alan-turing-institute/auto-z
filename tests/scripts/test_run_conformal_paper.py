"""Tests for the conformal-paper prediction driver's compose-only check.

``scripts/run_conformal_paper.py`` is not part of the ``autocast`` package, so it is
loaded from its file path rather than imported by module name (same pattern as
``tests/scripts/test_diffusion_extension_launcher.py``).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml
from omegaconf import DictConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module() -> ModuleType:
    path = REPO_ROOT / "scripts" / "run_conformal_paper.py"
    spec = importlib.util.spec_from_file_location("run_conformal_paper", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # dataclasses.dataclass() looks the defining module up in sys.modules while
    # the class body executes, so the module must be registered before running it.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


r = _load_module()


def _write_yaml(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content))


@pytest.fixture
def fm_layout(tmp_path):
    """A minimal FM model + system in ``study.yaml``, with every file on disk.

    Mirrors the real layout ``preflight_predict`` walks: a processor run with a
    resolved eval config, a companion autoencoder run, and paper/new dataset
    directories each with three splits plus stats.
    """
    root = tmp_path
    run = "2000-01-01/fm_test_run"
    ae_run = "2000-01-01/ae_test_run"
    paper_dataset = "paper_system_abc"
    new_dataset = "fresh_oos/test_sys"

    _write_yaml(
        root / "outputs" / run / "eval" / "resolved_eval_config.yaml",
        {
            "eval": {
                "benchmark": {"enabled": True},
                "benchmark_rollout": {"enabled": True},
            },
            "logging": {"wandb": {"enabled": True}},
            "trainer": {"devices": 4},
        },
    )
    (root / "outputs" / run / "processor.ckpt").parent.mkdir(
        parents=True, exist_ok=True
    )
    (root / "outputs" / run / "processor.ckpt").write_bytes(b"fake-ckpt")

    _write_yaml(
        root / "outputs" / ae_run / "resolved_autoencoder_config.yaml",
        {
            "datamodule": {
                "_target_": "autocast.data.datamodule.SpatioTemporalDataModule",
                "batch_size": 16,
            }
        },
    )
    (root / "outputs" / ae_run / "autoencoder.ckpt").write_bytes(b"fake-ae-ckpt")

    for dataset in (paper_dataset, new_dataset):
        for split in ("train", "valid", "test"):
            (root / "datasets" / dataset / split / "data.pt").parent.mkdir(
                parents=True, exist_ok=True
            )
            (root / "datasets" / dataset / split / "data.pt").write_bytes(b"data")
        (root / "datasets" / dataset / "stats.yml").write_text("mean: 0\nstd: 1\n")

    _write_yaml(
        root / "study.yaml",
        {
            "n_members": 6,
            "saved_config_prefixes": ["/projects/paper"],
            "systems": {
                "test_sys": {"paper_dataset": paper_dataset, "new_dataset": new_dataset}
            },
            "models": {
                "fm_test": {
                    "system": "test_sys",
                    "run": run,
                    "checkpoint": "processor.ckpt",
                    "paper_eval_dir": "eval",
                    "autoencoder_run": ae_run,
                }
            },
        },
    )
    return root


@pytest.fixture
def study(fm_layout):
    return r.load_study(fm_layout / "study.yaml")


def _argv(root: Path, stage: str, *options: str) -> list[str]:
    study_path = str(root / "study.yaml")
    base = ["run_conformal_paper.py", "--root", str(root), "--study", study_path]
    return [*base, stage, "--model", "fm_test", *options]


def test_paper_study_file_loads_the_eight_models():
    paper = r.load_study(r.DEFAULT_STUDY_PATH)
    assert len(paper.models) == 8
    assert [k for k, v in paper.systems.items() if v.balance_by_scalars] == ["gs64"]


@pytest.mark.parametrize(
    ("change", "message"),
    [({"system": "nope"}, "undefined system: nope"), ({"runs": "x"}, "runs")],
)
def test_load_study_rejects_bad_models(fm_layout, change, message):
    path = fm_layout / "study.yaml"
    content = yaml.safe_load(path.read_text())
    content["models"]["fm_test"].update(change)
    _write_yaml(path, content)
    with pytest.raises(ValueError, match=message):
        r.load_study(path)


def test_unknown_model_is_refused_with_the_available_names(
    fm_layout, monkeypatch, capsys
):
    monkeypatch.setattr(sys, "argv", [*_argv(fm_layout, "predict"), "--model", "typo"])
    with pytest.raises(SystemExit):
        r.main()
    assert "must be one of: fm_test" in capsys.readouterr().err


def test_conformal_stages_get_the_predictions_and_the_chosen_settings(
    fm_layout, monkeypatch
):
    commands = []
    monkeypatch.setattr(r.subprocess, "run", lambda cmd, **_: commands.append(cmd))
    options = ("--threads", "3", "--device", "cpu", "--conformal-settings", "own.yaml")
    for stage in ("calibrate", "sufficiency"):
        monkeypatch.setattr(sys, "argv", _argv(fm_layout, stage, *options))
        r.main()

    out = fm_layout / "outputs" / "2000-01-01/fm_test_run" / "eval_conformal"
    dumps = {
        flag: str(out / "predictions" / name / "rollout_tensors.pt")
        for flag, name in (
            ("--new", "new"),
            ("--paper-valid", "paper_valid"),
            ("--paper-test", "paper_test"),
        )
    }
    shared = ["--out", str(out), "--threads", "3", "--device", "cpu"]
    shared += ["--settings", "own.yaml"]
    module = "autocast.scripts.conformal"
    all_dumps = [part for item in dumps.items() for part in item]
    assert [cmd[1:] for cmd in commands] == [
        ["-m", f"{module}.calibrate", *all_dumps, *shared],
        ["-m", f"{module}.sufficiency", "--new", dumps["--new"], *shared],
    ]


def test_preflight_predict_composes_and_reports_no_missing_files(fm_layout, study):
    cfg = r.preflight_predict(study, fm_layout, "fm_test", [r.PredictionSet.PAPER_TEST])

    assert isinstance(cfg, DictConfig)
    run = study.models["fm_test"].run
    assert cfg.eval.checkpoint == str(fm_layout / "outputs" / run / "processor.ckpt")
    assert cfg.eval.dump_split == "test"
    assert cfg.eval.devices == 1
    assert cfg.eval.n_members == 6
    # eval.checkpoint composing does not launch anything: no subprocess module used.
    assert cfg.logging.wandb.enabled is False


def test_preflight_predict_covers_every_requested_set(fm_layout, study):
    # Should not raise for any of the three sets, individually or together.
    cfg = r.preflight_predict(
        study,
        fm_layout,
        "fm_test",
        [r.PredictionSet.NEW, r.PredictionSet.PAPER_VALID, r.PredictionSet.PAPER_TEST],
    )
    # The last set processed (paper_test) is what's returned.
    assert cfg.eval.dump_split == "test"


def test_preflight_predict_missing_checkpoint_raises_with_path(fm_layout, study):
    run = study.models["fm_test"].run
    ckpt = fm_layout / "outputs" / run / "processor.ckpt"
    ckpt.unlink()

    with pytest.raises(FileNotFoundError, match=re.escape(str(ckpt))):
        r.preflight_predict(study, fm_layout, "fm_test", [r.PredictionSet.PAPER_TEST])


def test_preflight_predict_missing_dataset_split_raises_with_path(fm_layout, study):
    paper_dataset = study.systems["test_sys"].paper_dataset
    missing = fm_layout / "datasets" / paper_dataset / "test" / "data.pt"
    missing.unlink()

    with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
        r.preflight_predict(study, fm_layout, "fm_test", [r.PredictionSet.PAPER_TEST])


def test_preflight_predict_missing_autoencoder_checkpoint_raises(fm_layout, study):
    ae_run = study.models["fm_test"].autoencoder_run
    ae_ckpt = fm_layout / "outputs" / ae_run / "autoencoder.ckpt"
    ae_ckpt.unlink()

    with pytest.raises(FileNotFoundError, match=re.escape(str(ae_ckpt))):
        r.preflight_predict(study, fm_layout, "fm_test", [r.PredictionSet.PAPER_TEST])


def test_cfg_job_prints_composed_config_without_running_predict(
    fm_layout, monkeypatch, capsys
):
    """``--cfg job`` must not call ``predict``, which launches the real subprocess."""

    def _forbidden(*args, **kwargs):
        msg = "predict() must not run under --cfg job"
        raise AssertionError(msg)

    monkeypatch.setattr(r, "predict", _forbidden)
    monkeypatch.setattr(
        sys,
        "argv",
        _argv(fm_layout, "predict", "--set", "paper_test", "--cfg", "job"),
    )

    r.main()

    out = capsys.readouterr().out
    assert "checkpoint:" in out
    assert "dump_split: test" in out


def test_cfg_job_writes_to_preflight_cfg_out_env_var(fm_layout, monkeypatch, tmp_path):
    cfg_out = tmp_path / "composed.yaml"
    monkeypatch.setenv("AUTOCAST_PREFLIGHT_CFG_OUT", str(cfg_out))
    monkeypatch.setattr(
        sys,
        "argv",
        _argv(fm_layout, "predict", "--set", "paper_test", "--cfg", "job"),
    )

    r.main()

    assert cfg_out.is_file()
    assert "dump_split: test" in cfg_out.read_text()


def test_cfg_job_refuses_non_predict_stage(fm_layout, monkeypatch):
    monkeypatch.setattr(sys, "argv", _argv(fm_layout, "calibrate", "--cfg", "job"))

    with pytest.raises(ValueError, match="predict stage"):
        r.main()


def test_max_traj_refuses_calibration_stages(fm_layout, monkeypatch):
    for stage in ("calibrate", "sufficiency"):
        monkeypatch.setattr(sys, "argv", _argv(fm_layout, stage, "--max-traj", "2"))
        with pytest.raises(ValueError, match="smoke-test predictions"):
            r.main()
