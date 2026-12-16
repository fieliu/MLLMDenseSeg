from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("pycocotools")

from tools.diagnostics.benchmark import original_mask, predict, summarize


def test_unpad_and_resize_landscape_and_portrait():
    grid = np.array([[2, 2, 2, 2], [1, 1, 0, 0], [1, 1, 0, 0], [2, 2, 2, 2]])
    target = np.array([[1] * 6 + [0] * 6] * 6)
    np.testing.assert_array_equal(original_mask(grid, 64, 12, 6), target)
    np.testing.assert_array_equal(original_mask(grid.T, 64, 6, 12), target.T)


def test_metrics_use_expression_and_pixel_weights():
    a = dict(image="a", inter=3, union=3, pixels=10, invalid=0, trigger=True, exact=True)
    b = dict(image="a", inter=0, union=9, pixels=10, invalid=10, trigger=False, exact=False)
    result = summarize({"a": a, "b": b})
    assert result["images"] == 1 and result["n"] == 2
    assert result["ciou"] == 25 and result["giou"] == 50
    assert result["trigger"] == result["exact"] == 1


def test_failed_draft_is_never_used(tmp_path):
    path = tmp_path / "img.png"
    Image.new("RGB", (16, 16)).save(path)
    rows = [(i, str(path), None, str(i)) for i in range(3)]
    table = torch.eye(256)

    def encode(prompt, symbols):
        i = int(prompt[0])
        return torch.tensor([[1] * (2+i)]), torch.tensor([[5, 6]])

    towers = SimpleNamespace(device="cpu", grid_size=1, tokenizer=None, encode=encode,
                             qwen=SimpleNamespace(lm_head=SimpleNamespace(weight=table)))

    def extract(rgb):
        assert len(rgb) == 1
        return (rgb, None, None)

    towers.extract = extract

    class Model:
        def align(self, towers, visual):
            return torch.ones(1, 1, 256), torch.ones(1, 1, 256), {}

        def _language(self, towers, tokens, merged, residuals, mask):
            # Only the first draft is accepted. One wrong token causes a full retry.
            logits = table[tokens.roll(-1, dims=1)]
            logits[1:, 5] = table[0]
            return logits, (), None

        def readout(self, fine, states, mask):
            return table[6].expand(3, 1, 256)

        def generate(self, towers, visual, prefix, max_tokens, chunk):
            assert prefix.size(1) in (3, 4)
            return [], torch.tensor([[5]]) if prefix.size(1) == 3 else None

    grids, triggered, exact = predict(rows, Model(), towers, SimpleNamespace(size=64, max_seq_len=256), 2)
    assert triggered == [True, True, False] and exact == [True, False, False]
    assert grids.flatten().tolist() == [1, 0, 2]
