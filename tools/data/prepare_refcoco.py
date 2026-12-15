"""Export a RefCOCO train-only pilot from the official annotations and COCO archives."""
import argparse
import io
import json
from pathlib import Path
import pickle
import random
import zipfile

from PIL import Image
from pycocotools import mask as coco_mask


class PlainRecords(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Only plain RefCOCO records are supported")


def decode(annotation, height, width):
    rle = annotation["segmentation"]
    if isinstance(rle, list):
        rle = coco_mask.merge(coco_mask.frPyObjects(rle, height, width))
    elif isinstance(rle["counts"], list):
        rle = coco_mask.frPyObjects(rle, height, width)
    return Image.fromarray(coco_mask.decode(rle))


def export(archives, output, limit, seed):
    with zipfile.ZipFile(archives / "refcoco_annotations.zip") as z:
        refs = PlainRecords(io.BytesIO(z.read("data/refcoco/refs(unc).p")), encoding="latin1").load()
        data = json.loads(z.read("data/refcoco/instances.json"))
    anns = {a["id"]: a for a in data["annotations"]}
    by_image = {}
    for ref in refs:
        if ref["split"] == "train" and ref["sentences"]:
            by_image.setdefault(ref["image_id"], []).append(ref)
    keys = sorted(by_image)
    rng = random.Random(seed)
    rng.shuffle(keys)
    if not 0 < limit <= len(keys):
        raise ValueError(f"Choose 1 to {len(keys)} training images")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with zipfile.ZipFile(archives / "train2014.zip") as photos:
        for key in keys[:limit]:
            filename = f"COCO_train2014_{key:012d}.jpg"
            path = output / filename
            path.write_bytes(photos.read("train2014/" + filename))
            with Image.open(path) as photo:
                width, height = photo.size
            for ref in by_image[key]:
                ann = anns[ref["ann_id"]]
                if ann["image_id"] != key:
                    raise ValueError("Mismatched annotation")
                mask = f"{key}_{ann['id']}.png"
                decode(ann, height, width).save(output / mask)
                sent = ref["sentences"][0]["sent"]
                rows.append(dict(image=filename, mask=mask, classes=["outside", "target"],
                                 query="Segment this referent: " + sent, image_id=key,
                                 annotation_id=ann["id"]))
    with (output / "train.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} expressions from {limit} training images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--images", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    export(args.archives, args.output, args.images, args.seed)
