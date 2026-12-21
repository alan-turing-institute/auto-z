"""Shared synthetic-tensor fixtures for the conformal-package tests."""

from __future__ import annotations

from dataclasses import asdict

import torch
from omegaconf import OmegaConf

from autocast.scripts.conformal.settings import ConformalSettings, load_settings

PAPER_SETTINGS = load_settings()


def make_synthetic_dump(
    *,
    b_total: int = 30,
    n_frames: int = 8,
    height: int = 4,
    width: int = 4,
    n_channels: int = 2,
    n_members: int = 5,
    seed: int = 0,
) -> dict:
    """Fabricate an eval-dump-shaped ``{preds, trues, constant_scalars, meta}`` dict.

    Truth is Gaussian noise; the ensemble is truth plus independent per-member
    Gaussian noise, so the data is exchangeable and well-calibrated by
    construction -- useful for coverage-near-nominal tests.
    """
    generator = torch.Generator().manual_seed(seed)
    trues = torch.randn(
        b_total, n_frames, height, width, n_channels, generator=generator
    )
    noise = torch.randn(
        b_total, n_frames, height, width, n_channels, n_members, generator=generator
    )
    preds = trues.unsqueeze(-1) + noise
    return {
        "preds": preds.float(),
        "trues": trues.float(),
        "constant_scalars": None,
        "meta": {"n_members": n_members},
    }


def make_grouped_dump(
    *,
    n_groups: int = 6,
    n_per_group: int = 25,
    n_frames: int = 4,
    height: int = 3,
    width: int = 3,
    n_channels: int = 1,
    n_members: int = 4,
    seed: int = 0,
) -> dict:
    """Fabricate a Gray-Scott-shaped dump: ``n_groups`` distinct scalar rows."""
    dump = make_synthetic_dump(
        b_total=n_groups * n_per_group,
        n_frames=n_frames,
        height=height,
        width=width,
        n_channels=n_channels,
        n_members=n_members,
        seed=seed,
    )
    group_ids = torch.arange(n_groups).repeat_interleave(n_per_group)
    dump["constant_scalars"] = group_ids.float().unsqueeze(-1)
    return dump


def save_settings(settings: ConformalSettings, path) -> None:
    """Write ``settings`` as a file ``--settings`` accepts."""
    OmegaConf.save(OmegaConf.create(asdict(settings)), path)


def save_dump(dump: dict, path) -> None:
    """Save a synthetic dump dict to ``path`` with ``torch.save``."""
    torch.save(dump, path)
