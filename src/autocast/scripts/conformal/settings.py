"""Settings of a conformal-calibration run, read from a tracked YAML file.

The paper's values are in ``autocast/configs/conformal/paper.yaml``, the default
of both command lines (``--settings``).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_type_hints

from beartype.door import is_bearable
from omegaconf import OmegaConf

DEFAULT_SETTINGS_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "conformal" / "paper.yaml"
)

#: Output columns name a coverage level with two decimals (``covered_0.05``).
_LEVEL_DECIMALS = 2


def conformal_min_calibration(alpha: float) -> int:
    """Smallest calibration-set size conformal prediction allows at ``alpha``.

    The condition is the one `autouq.calibrators.conformal.conformal
    .ConformalCalibrator.score_quantile` enforces: the order statistic
    ``ceil((n + 1) * (1 - alpha))`` must not exceed ``n`` (9 at alpha=0.1).
    """
    return next(n for n in itertools.count(1) if math.ceil((n + 1) * (1 - alpha)) <= n)


@dataclass(frozen=True)
class ScoringSettings:
    """What the calibrated forecasts are scored on.

    Attributes:
    ----------
    alpha
        Headline miscoverage level (0.1 for 90% central intervals).
    levels
        Increasing grid of coverage levels, containing ``1 - alpha``.
    windows
        Rollout windows, sliced ``[start, end)``.
    n_bootstrap
        Bootstrap resamples behind ``summary.csv``'s error bars.
    n_sample_field_trajectories
        Test trajectories kept in ``sample_fields.pt``.
    """

    alpha: float
    levels: tuple[float, ...]
    windows: tuple[tuple[int, int], ...]
    n_bootstrap: int
    n_sample_field_trajectories: int

    def __post_init__(self) -> None:
        """Reject settings the output files could not represent."""
        in_range = all(0 < level < 1 for level in self.levels)
        if not in_range or list(self.levels) != sorted(set(self.levels)):
            msg = f"levels must increase strictly inside (0, 1), got {self.levels}."
            raise ValueError(msg)
        if any(round(level, _LEVEL_DECIMALS) != level for level in self.levels):
            msg = f"levels need at most {_LEVEL_DECIMALS} decimals, got {self.levels}."
            raise ValueError(msg)
        if round(self.alpha, _LEVEL_DECIMALS) != self.alpha:
            msg = f"alpha needs at most {_LEVEL_DECIMALS} decimals, got {self.alpha}."
            raise ValueError(msg)
        if self.nominal_level not in self.levels:
            msg = f"levels must contain 1 - alpha = {self.nominal_level}."
            raise ValueError(msg)
        if not self.windows or any(not 0 <= a < b for a, b in self.windows):
            msg = f"windows must be [start, end) with start < end, got {self.windows}."
            raise ValueError(msg)
        if self.n_bootstrap < 1 or self.n_sample_field_trajectories < 1:
            msg = "n_bootstrap and n_sample_field_trajectories must be >= 1."
            raise ValueError(msg)

    @property
    def nominal_level(self) -> float:
        """Headline coverage level, ``1 - alpha``."""
        return round(1.0 - self.alpha, _LEVEL_DECIMALS)

    @property
    def nominal_index(self) -> int:
        """Position of the headline level in ``levels``."""
        return self.levels.index(self.nominal_level)

    @property
    def level_alphas(self) -> list[float]:
        """Miscoverage of every level, as the calibrators' ``predict`` takes it."""
        return [round(1.0 - level, _LEVEL_DECIMALS) for level in self.levels]

    def windows_within(self, n_frames: int) -> list[tuple[int, int]]:
        """``windows`` clipped to ``[0, n_frames)``, dropping any that become empty.

        Production dumps always have T=100 frames, so every configured window
        fits. Test dumps are often shorter; mirrors
        ``autocast.metrics.trajectory.TrajectoryMetricAccumulator.update``'s own
        windowing convention (clip ``end``, skip when ``start >= end``) rather
        than silently scoring an empty slice.
        """
        clipped = ((start, min(end, n_frames)) for start, end in self.windows)
        return [(start, end) for start, end in clipped if start < end]


@dataclass(frozen=True)
class SplitSettings:
    """How the new set is split into calibration and test trajectories.

    ``test_size`` applies to the plain split, the two ``balanced_*`` counts to
    the split that is balanced over distinct ``constant_scalars`` rows.
    """

    seed: int
    test_size: int
    balanced_calibration_per_group: int
    balanced_test_per_group: int

    def __post_init__(self) -> None:
        """Every part of a split needs at least one trajectory."""
        counts = (
            self.test_size,
            self.balanced_calibration_per_group,
            self.balanced_test_per_group,
        )
        if min(counts) < 1:
            msg = f"split sizes must be >= 1, got {counts}."
            raise ValueError(msg)


@dataclass(frozen=True)
class SufficiencySettings:
    """The sweep over calibration-set sizes: sizes, and random draws at each."""

    k_grid: tuple[int, ...]
    n_draws: int

    def __post_init__(self) -> None:
        """Require a size, and a draw: the reference EMOS fit runs on the first."""
        if not self.k_grid:
            msg = "k_grid must name at least one calibration-set size."
            raise ValueError(msg)
        if self.n_draws < 1:
            msg = f"n_draws must be >= 1, got {self.n_draws}."
            raise ValueError(msg)


@dataclass(frozen=True)
class ConformalSettings:
    """Every setting of a calibration run and its data-sufficiency sweep."""

    scoring: ScoringSettings
    split: SplitSettings
    sufficiency: SufficiencySettings

    def __post_init__(self) -> None:
        """Reject a sweep that would stop at its first conformal fit."""
        smallest = conformal_min_calibration(self.scoring.alpha)
        if min(self.sufficiency.k_grid) < smallest:
            msg = (
                f"k_grid starts below {smallest}, the fewest calibration trajectories "
                f"that alpha={self.scoring.alpha} allows: {self.sufficiency.k_grid}."
            )
            raise ValueError(msg)


def _as_tuples(value: Any) -> Any:
    """Turn YAML lists into tuples, at any depth."""
    if isinstance(value, list):
        return tuple(_as_tuples(item) for item in value)
    return value


def _section(cls: type, body: Any) -> Any:
    """Build one settings section, checking each value against its field's type."""
    if not isinstance(body, dict):
        msg = f"expected a mapping of {cls.__name__} values, got {body!r}"
        raise TypeError(msg)
    values = {name: _as_tuples(value) for name, value in body.items()}
    hints = get_type_hints(cls)
    for name, value in values.items():
        if name in hints and not is_bearable(value, hints[name]):
            msg = f"{name} must be {hints[name]}, got {body[name]!r}"
            raise TypeError(msg)
    return cls(**values)


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> ConformalSettings:
    """Read a settings file; every key is required and no other is accepted."""
    sections = {
        "scoring": ScoringSettings,
        "split": SplitSettings,
        "sufficiency": SufficiencySettings,
    }
    raw: Any = OmegaConf.to_container(OmegaConf.load(path))
    try:
        return ConformalSettings(
            **{name: _section(sections[name], body) for name, body in raw.items()}
        )
    except (KeyError, TypeError, ValueError) as error:
        msg = f"Invalid conformal settings in {path}: {error}"
        raise ValueError(msg) from error
