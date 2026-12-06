from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from src.model.arbor import compute_patch_starts


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "show_entropy_threshold_stats.py"
    spec = importlib.util.spec_from_file_location("show_entropy_threshold_stats", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stats_counts_patch_lengths_caps_and_row_bytes():
    module = _module()
    starts = torch.zeros(2, 16, dtype=torch.bool)
    starts[0, [0, 4, 8]] = True          # 3 patch / 12 byte (系列 byte の対象)
    starts[1, [0, 2, 3, 4, 5, 6]] = True  # 6 patch / 12 byte (seq_patches 未満なので系列 byte に入れない)
    batch = {"input_ids": torch.zeros(2, 16), "patch_starts": starts,
             "n_bytes": torch.tensor([12, 12]), "n_patches": torch.tensor([3, 6])}
    st = module.stats([batch], seq_patches=3, soft_len=6, frame=10)
    assert abs(st["bytes_per_patch"] - 24 / 9) < 1e-6
    assert abs(st["capped_patches"] - 1 / 9) < 1e-6      # 長さ 6 の 1 patch
    assert abs(st["capped_bytes"] - 6 / 24) < 1e-6
    assert st["rows"] == 1 and st["row_max"] == 12
    assert st["over_frame"] == 1.0 and st["frame_pad"] == 0.0
    assert st["len_max"] == 6
    uncapped = module.stats([batch], seq_patches=3, soft_len=None, frame=10)
    assert uncapped["capped_patches"] == 0.0 and uncapped["capped_bytes"] == 0.0
    assert "bucket_pad" in uncapped and "patch_over_frame" in uncapped


def test_abstraction_stats_separates_boundary_and_inside_entropy_by_source():
    module = _module()
    # Lane 0 (predictable / low entropy): single high-entropy spike at p=5 (ent[4]=3.0)
    ids0 = torch.full((10,), 65, dtype=torch.long)
    ent0 = torch.full((10,), 0.5, dtype=torch.float32)
    ent0[4] = 3.0  # triggers boundary at p=5
    # Lane 1 (dense / high entropy): triggers at p=2, 4, 6, 8
    ids1 = torch.full((10,), 66, dtype=torch.long)
    ent1 = torch.tensor([0.4, 3.2, 0.4, 3.2, 0.4, 3.2, 0.4, 3.2, 0.4, 0.4], dtype=torch.float32)

    st = module.abstraction_stats(
        {0: (ids0, ent0, None), 1: (ids1, ent1, None)},
        mode="entropy",
        threshold=2.0,
        min_len=1,
        max_len=None,
        eos_token_id=2,
        frame=16,
        source_names={0: "easy", 1: "hard"},
    )
    # Boundary entropy must exceed interior entropy (abstraction contrast > 0)
    assert st["h_boundary_nats"] > st["h_inside_nats"]
    assert st["h_contrast_nats"] > 2.0
    assert st["patch_over_frame"] == 0.0
    # Dynamic compute allocation: harder domain gets shorter patches (more patches/KB)
    assert st["by_source"]["easy"]["bytes_per_patch"] == pytest.approx(5.0)
    assert st["by_source"]["hard"]["bytes_per_patch"] == pytest.approx(2.0)
    assert st["by_source"]["hard"]["patches_per_kb"] > st["by_source"]["easy"]["patches_per_kb"]


def test_bucket_pad_uses_smallest_fitting_bucket():
    module = _module()
    starts = torch.zeros(1, 16, dtype=torch.bool)
    starts[0, [0, 3]] = True  # 2 patches, 6 bytes total
    batch = {
        "input_ids": torch.zeros(1, 16),
        "patch_starts": starts,
        "n_bytes": torch.tensor([6]),
        "n_patches": torch.tensor([2]),
    }
    st = module.stats([batch], seq_patches=2, soft_len=None, frame=16, byte_buckets=[8, 12, 16])
    # Flat frame=16 -> pad = 1 - 6/16 = 0.625; bucket=8 -> pad = 1 - 6/8 = 0.25
    assert st["frame_pad"] == pytest.approx(10 / 16)
    assert st["bucket_pad"] == pytest.approx(2 / 8)


def test_patch_starts_begin_at_position_zero():
    g = torch.Generator().manual_seed(0)
    ent = torch.rand(4, 128, generator=g) * 5.0
    ids = torch.randint(4, 260, (4, 128), generator=g)
    starts = compute_patch_starts(ids, "entropy_char", 1, 32, entropy_values=ent, threshold=0.0)
    assert bool(starts[:, 0].all())
