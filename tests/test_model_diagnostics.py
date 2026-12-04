import torch

from scripts.diagnose_global_contribution import unpacked_forward
from src.model.arbor import ArborConfig, ArborModel
from test_review_regressions import tiny


def test_global_diagnostic_reuses_boundaries_beyond_training_patch_capacity():
    cfg = dict(tiny("static"), seq_patches=2, patch_size=2)
    model = ArborModel(ArborConfig.from_dict(cfg)).eval()
    ids = torch.arange(80, 100)[None]
    starts = model.compute_patch_starts(ids)
    assert starts.sum() > cfg["seq_patches"]
    with torch.no_grad():
        actual = unpacked_forward(model, ids, starts).logits
        expected = model(ids).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert model.cfg.seq_patches == cfg["seq_patches"]
