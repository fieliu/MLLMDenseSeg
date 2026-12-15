import json

import torch
from PIL import Image

from densesegmllm.data.segmentation import SegmentationData
from densesegmllm.models.geometry.spatial import point_stats


def test_mask_padding_ignore_and_mapping(tmp_path):
    Image.new("RGB", (64, 32)).save(tmp_path / "x.png")
    mask = Image.new("L", (64, 32), 1)
    mask.paste(255, (0, 0, 16, 16))
    mask.save(tmp_path / "y.png")
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(dict(image="x.png", mask="y.png", query="Segment.",
                                    classes=["other", "car"])), encoding="utf-8")
    dataset = SegmentationData(path, 64, "random", 17)
    _, y, prompt, symbols = dataset[0]
    assert y.sum() == y[:, 1].sum() == 7
    assert f"car = {symbols[1]}" in prompt
    assert dataset[0][3] == symbols
    assert len({tuple(dataset[i][3]) for i in range(8)}) > 1


def test_invalid_geometry():
    points = torch.full((1, 64, 64, 3), float("nan"))
    valid = torch.ones(1, 64, 64, dtype=torch.bool)
    stats = point_stats(points, valid, 4)
    assert torch.isfinite(stats).all() and stats.count_nonzero() == 0
