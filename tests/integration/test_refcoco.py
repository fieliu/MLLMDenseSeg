import io
import json
import pickle
import zipfile

from PIL import Image
import pytest

from densesegmllm.data.segmentation import SegmentationData


def test_export_uses_train_only(tmp_path):
    pytest.importorskip("pycocotools")
    from tools.data.prepare_refcoco import export

    refs = [dict(split="train", sentences=[{"sent": "red rectangle"}], image_id=1, ann_id=2),
            dict(split="val", sentences=[{"sent": "hidden"}], image_id=3, ann_id=4)]
    anns = [dict(image_id=1, id=2, segmentation=[[16, 16, 16, 48, 48, 48, 48, 16]])]
    with zipfile.ZipFile(tmp_path / "refcoco_annotations.zip", "w") as z:
        z.writestr("data/refcoco/refs(unc).p", pickle.dumps(refs))
        z.writestr("data/refcoco/instances.json", json.dumps({"annotations": anns}))
    jpg = io.BytesIO()
    Image.new("RGB", (64, 64)).save(jpg, format="JPEG")
    with zipfile.ZipFile(tmp_path / "train2014.zip", "w") as z:
        z.writestr("train2014/COCO_train2014_000000000001.jpg", jpg.getvalue())
    output = tmp_path / "pilot"
    export(tmp_path, output, 1, 17)
    data = SegmentationData(output / "train.jsonl", 64, "fixed", 17)
    assert len(data) == 1
    _, y, prompt, _ = data[0]
    assert "red rectangle" in prompt
    assert y[:, 1].sum() == 4
