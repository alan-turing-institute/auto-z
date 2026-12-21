import pytest
from omegaconf import OmegaConf

from autocast.scripts.conformal.settings import DEFAULT_SETTINGS_PATH, load_settings


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"scoring": {"n_boot": 5}}, "n_boot"),
        ({"plots": {}}, "plots"),
        ({"scoring": {"alpha": 0.12}}, "must contain 1 - alpha"),
        ({"scoring": {"levels": [0.9, 0.5]}}, "increase strictly"),
        ({"scoring": {"levels": [0.9, 0.975]}}, "at most 2 decimals"),
        ({"scoring": {"windows": [[0, 4], [4, 4]]}}, "start < end"),
        ({"scoring": {"n_bootstrap": 0}}, "must be >= 1"),
        ({"scoring": {"alpha": 0.1004}}, "alpha needs at most 2 decimals"),
        ({"scoring": {"n_bootstrap": 2.5}}, "n_bootstrap must be"),
        ({"scoring": {"windows": [[0, 1, 2]]}}, "windows must be"),
        ({"split": {"test_size": 0}}, "split sizes must be >= 1"),
        ({"split": None}, "SplitSettings"),
        ({"sufficiency": {"k_grid": []}}, "at least one"),
        # the paper's sweep starts at 9, but alpha=0.05 needs 19
        ({"scoring": {"alpha": 0.05}}, "k_grid starts below 19"),
    ],
)
def test_load_settings_rejects_bad_values_and_unknown_keys(tmp_path, override, message):
    path = tmp_path / "settings.yaml"
    OmegaConf.save(
        OmegaConf.merge(OmegaConf.load(DEFAULT_SETTINGS_PATH), override), path
    )
    with pytest.raises(ValueError, match=message) as error:
        load_settings(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("missing", ["split", "split.seed"])
def test_load_settings_requires_every_key(tmp_path, missing):
    settings = OmegaConf.to_container(OmegaConf.load(DEFAULT_SETTINGS_PATH))
    assert isinstance(settings, dict)
    section, _, key = missing.partition(".")
    del (settings[section] if key else settings)[key or section]
    path = tmp_path / "settings.yaml"
    OmegaConf.save(OmegaConf.create(settings), path)
    with pytest.raises(ValueError, match=key or section):
        load_settings(path)
