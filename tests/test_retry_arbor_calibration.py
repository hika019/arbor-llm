import pytest
import torch

from scripts.retry_arbor_calibration import THRESHOLDS, boundaries, prepare_batches, render_example
from src.model.arbor import patch_candidates


def test_calibration_ids_cross_chunk_without_shifting_eos_or_pad():
    text = "Aéあ😀𠮷"
    batches, ids = prepare_batches([text, "¿"], index=5, chunk_len=8, eos=2, pad=3)
    expected = [b + 4 for b in text.encode()] + [2, 0xC2 + 4, 0xBF + 4, 2]
    assert ids.tolist() == expected
    assert torch.cat([b["input_ids"][0] for b in batches]).tolist() == expected + [3] * 6
    assert all(b["source_id"].item() == 5 for b in batches)
    char_start = patch_candidates(ids[None, :14], "utf8")[2]
    assert char_start[0].nonzero().flatten().tolist() == [0, 1, 3, 6, 10]


def test_continuation_check_uses_raw_byte_range():
    # A continuation byte BF becomes ID C3. Force this invalid start via a synthetic EOS.
    ids = torch.tensor([2, 0xBF + 4])
    with pytest.raises(ValueError, match="inside a UTF-8"):
        boundaries(ids, torch.zeros(2), 0.0, 2)


def test_examples_use_offset_and_round_trip_at_every_threshold():
    text = "日本語😀two"

    def stream(ids, lengths, states):
        assert ids[0].tolist() == [b + 4 for b in text.encode()]
        assert lengths == [len(text.encode())] and states == [None]
        return torch.arange(ids.numel()).float()[None], None, [None]

    examples = list(render_example(text, stream, torch.device("cpu"), 2))
    assert len(examples) == len(THRESHOLDS)
    assert all(line.split(" ", 1)[1].replace("|", "") == text for line in examples)
