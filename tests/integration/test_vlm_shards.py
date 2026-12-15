import io
import json
import zipfile
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from densesegmllm.data.shards import ShardedRows
from densesegmllm.training.dino import Mixture, supervised_step


def test_indexed_rules_read_zipped_images_and_rle(tmp_path):
    pytest.importorskip("pycocotools")
    from tools.data.prepare_vlm import Shards, rle
    image = io.BytesIO()
    Image.new("RGB", (64, 64)).save(image, format="JPEG")
    with zipfile.ZipFile(tmp_path / "photos.zip", "w") as photos:
        photos.writestr("cat.jpg", image.getvalue())
    folder = tmp_path / "coco"
    size = {"width": 64, "height": 64}
    mask = rle([[[16, 16, 48, 16, 48, 48, 16, 48]]], size)
    ignore = rle([[[0, 0, 16, 0, 16, 16, 0, 16]]], size)
    writer = Shards(folder, 2, [8, 3])
    for i in range(2):
        writer.write("../photos.zip::cat.jpg", mask, f"Find cat {i}.", "cat", ignore)
    writer.finish()
    source = dict(task="seg", count=1, mapping="rules", manifest=folder / "index.json")
    mix = Mixture([source], 64, 42)
    data = mix.sources[0][1]
    assert len(data) == 4 and not data.rows.offsets
    assert "cat 1" in data.rows[2]["prompt"] and "cat 0" in data.rows[0]["prompt"]
    a, b = mix[0], mix[1]
    assert torch.equal(a[0], b[0]) and a[3] == b[3][::-1]
    assert a[1][:, 1].sum() == 4 and a[1].sum() == 15
    assert a[4] == "" and "<SEG>" in a[2]
    mixed = Mixture([dict(source, count=4), dict(source, count=6)], 64, 42)
    order = mixed.order(-1, 0)
    assert sorted(order) == list(range(10))
    for i in range(0, 10, 2):
        assert order[i] % 2 == 0 and order[i + 1] == order[i] + 1
    with pytest.raises(ValueError, match="mapping rules"):
        Mixture([dict(source, mapping="fixed")], 64, 42)
    with (folder / "part-00001.jsonl").open("a") as out:
        out.write(json.dumps({}) + "\n")
    with pytest.raises(ValueError, match="Row count"):
        ShardedRows(source["manifest"])[2]


def test_length_guard_precedes_image_and_language_forward():
    towers = SimpleNamespace(tokenizer=None, encode=lambda *_: (torch.ones(1, 10, dtype=torch.long), None))
    with pytest.raises(ValueError, match="Sequence length 15 exceeds"):
        supervised_step(None, towers, (None, True, "Find", [0, 1], ""), 64, 1, max_seq_len=14)


def test_reason_mask_ignore_and_flag():
    pytest.importorskip("cv2")
    pytest.importorskip("pycocotools")
    from tools.data.prepare_vlm import reason_mask
    def polygon(label, a, b):
        return dict(label=label, points=[[a, a], [a, b], [b, b], [b, a]])
    mask = reason_mask([polygon("ignore", 2, 3), polygon("target", 1, 5),
                        polygon("flag", 6, 7)], 8, 8)
    assert (mask[2, 2], mask[1, 1], mask[6, 6]) == (255, 1, 0)
