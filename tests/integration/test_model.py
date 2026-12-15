from types import SimpleNamespace

import pytest
import torch

from densesegmllm.models.backbones.qwen import FrozenTowers
from densesegmllm.models.heads.vocabulary import dense_loss
from densesegmllm.models.segmenter import Segmenter
from densesegmllm.data.segmentation import SegmentationData


@pytest.mark.parametrize("variant", ["B0", "B1", "B2", "B4"])
def test_trainable_path(variant):
    torch.manual_seed(5)
    args = SimpleNamespace(variant=variant, size=64, smoke=True, smoke_vocab=256,
                           attention="sdpa", gradient_checkpointing=variant == "B4")
    towers = FrozenTowers(args, "cpu", torch.float32)
    model = Segmenter(towers, variant, 32)
    rgb, y, prompt, symbols = SegmentationData(None, 64, "random", 4)[0]
    ids, codes = towers.encode(prompt, symbols)
    visual = towers.extract(rgb)
    features = model(towers, visual, ids)
    loss, pred = dense_loss(features, towers.qwen.lm_head.weight, codes, y[None], 7)
    loss.backward()
    assert pred.shape == (1, 16)
    assert all(p.grad is None for p in towers.qwen.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.inject.weight.grad.norm() > 0
    if variant == "B4":
        assert model.spatial.gate.weight.grad.norm() > 0
