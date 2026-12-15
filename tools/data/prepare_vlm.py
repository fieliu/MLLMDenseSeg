"""Build paired, shard-indexed VLM conversations and spatial targets from unpacked labels."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from pycocotools import mask as coco

from densesegmllm.data.rules import instruction
from tools.data.prepare_refcoco import PlainRecords

REFER = {"refcoco": ("data/refcoco", "unc"), "refcoco+": ("data/refcoco+", "unc"),
         "refcocog": ("data/refcocog", "umd"), "refclef": ("refclef", "unc")}


def references(base, name):
    folder, split = REFER[name]
    with (base / folder / f"refs({split}).p").open("rb") as file:
        return PlainRecords(file, encoding="latin1").load()


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def rle(segments, image):
    parts = []
    h, w = image["height"], image["width"]
    for s in segments:
        if isinstance(s, list) and s and isinstance(s[0], list):
            parts.extend(coco.frPyObjects(s, h, w))
        else:
            for item in s if isinstance(s, list) else [s]:
                if item["size"] != [h, w]:
                    raise ValueError("Mask/image size mismatch")
                parts.append(coco.frPyObjects(item, h, w) if isinstance(item["counts"], list) else item)
    if not parts:
        return None
    mask = coco.merge(parts)
    if not coco.area(mask):
        return None
    return dict(size=[h, w], counts=mask["counts"].decode("ascii"))


class Shards:
    def __init__(self, folder, limit, mapping):
        self.folder, self.limit, self.mapping = folder, limit, mapping
        folder.mkdir(parents=True, exist_ok=False)
        self.shards, self.images = [], set()
        self.file = None
        self.skipped = self.count = 0

    def write(self, image, mask, text, name="target", ignore=None):
        text = " ".join(text.split())
        if not mask or not text:
            self.skipped += 1
            return
        if self.count % self.limit == 0:
            if self.file:
                self.file.close()
            filename = f"part-{len(self.shards):05d}.jsonl"
            self.file = (self.folder / filename).open("x", encoding="utf-8", newline="\n")
            self.shards.append(dict(file=filename, count=0))
        classes = ["background", name]
        for codes in (self.mapping, self.mapping[::-1]):
            prompt, answer = instruction(text, classes, codes, "given")
            record = dict(messages=[dict(role="user", content="<image>" + prompt),
                                    dict(role="assistant", content=answer)],
                          images=[image], mask=mask, classes=classes, query=text,
                          symbols=codes, mode="given", reverse=False)
            if ignore:
                record["ignore"] = ignore
            self.file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            self.shards[-1]["count"] += 1
            self.count += 1
        self.images.add(image)

    def finish(self):
        if not self.file:
            raise ValueError(f"Empty source: {self.folder}")
        self.file.close()
        meta = dict(format="dense-vlm-1", paired=True, rows=self.count, images=len(self.images),
                    skipped=self.skipped, shards=self.shards)
        (self.folder / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(self.folder, self.count, "rows,", len(self.images), "images,", self.skipped, "skipped",
              flush=True)


def prepare_refer(base, name, blocked, photos, writer):
    data = json.loads((base / REFER[name][0] / "instances.json").read_bytes())
    images = {im["id"]: im for im in data["images"]}
    anns = {a["id"]: a for a in data["annotations"]}
    clef = name == "refclef"
    seen = set()
    for ref in references(base, name):
        key = ref["image_id"]
        if ref["split"] != "train" or key in blocked:
            continue
        ann = anns[ref["ann_id"]]
        im = images[key]
        if ann["image_id"] != key:
            raise ValueError("Wrong reference")
        if clef:
            path = base / "saiapr_tc-12" / im["file_name"]
            if not path.is_file():
                raise FileNotFoundError(path)
            photo = relative(path, writer.folder)
        else:
            photo = photos[im["file_name"]]
        mask = rle([ann["segmentation"]], im)
        for sentence in ref["sentences"]:
            text = " ".join(sentence["sent"].split())
            pair = (ref["ann_id"], text)
            if not text or pair in seen:
                continue
            seen.add(pair)
            writer.write(photo, mask, "Segment this referent: " + text)
    writer.finish()


def prepare_coco(base, blocked, photos, writer):
    # A class may cover multiple objects. Do not label another cat as background.
    data = json.loads((base / "annotations/instances_train2014.json").read_bytes())
    names = {cat["id"]: cat["name"] for cat in data["categories"]}
    images = {im["id"]: im for im in data["images"]}
    groups, crowds = defaultdict(list), defaultdict(list)
    for ann in data["annotations"]:
        key = ann["image_id"]
        if key in blocked:
            continue
        group = (key, ann["category_id"])
        (crowds if ann["iscrowd"] else groups)[group].append(ann["segmentation"])
    for (key, cat), parts in groups.items():
        im, name = images[key], names[cat]
        ignore = rle(crowds.get((key, cat), []), im)
        writer.write(photos[im["file_name"]], rle(parts, im),
                     f"Segment all instances of the class '{name}'.", name, ignore)
    writer.finish()


def reason_mask(shapes, height, width):
    import cv2
    polygons = []
    for item in shapes:
        label = item["label"].lower()
        if label == "flag":
            continue
        points = np.asarray([item["points"]], dtype=np.int32)
        region = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(region, points, 1)
        polygons.append((int(region.sum()), points, 255 if "ignore" in label else 1))
    result = np.zeros((height, width), dtype=np.uint8)
    for i in np.argsort([p[0] for p in polygons])[::-1]:
        _, points, value = polygons[i]
        cv2.fillPoly(result, points, value)
    return result


def prepare_reason(base, writer):
    folder = writer.folder / "masks"
    folder.mkdir()
    for path in sorted((base / "ReasonSeg/train").glob("*.json")):
        photo = path.with_suffix(".jpg")
        with Image.open(photo) as im:
            w, h = im.size
        row = json.loads(path.read_bytes())
        pixels = reason_mask(row["shapes"], h, w)
        if not (pixels == 1).any():
            writer.skipped += len(row["text"])
            continue
        mask = folder / (path.stem + ".png")
        Image.fromarray(pixels).save(mask, compress_level=1)
        for text in dict.fromkeys(row["text"]):
            writer.write(relative(photo, writer.folder), relative(mask, writer.folder),
                         "Segment the answer to this request: " + text)
    writer.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("photos", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exclude", type=Path, help="Additional COCO image IDs from a dev JSONL")
    parser.add_argument("--shard-rows", type=int, default=2048)
    parser.add_argument("--sources", nargs="+", choices=[*REFER, "coco", "reasonseg"],
                        default=[*REFER, "coco", "reasonseg"])
    args = parser.parse_args()
    if args.shard_rows <= 0 or args.shard_rows % 2:
        parser.error("Use a positive even shard size")
    base = args.base
    blocked = {r["image_id"] for name in REFER if name != "refclef"
               for r in references(base, name) if r["split"] != "train"}
    if args.exclude:
        blocked.update(json.loads(line)["image_id"] for line in
                       args.exclude.read_text(encoding="utf-8").splitlines() if line.strip())
    print("COCO images excluded", len(blocked), flush=True)
    with zipfile.ZipFile(args.photos) as z:
        files = [m for m in z.namelist() if m.endswith(".jpg")]
    for name in args.sources:
        writer = Shards(args.output / name, args.shard_rows, [8, 3] if name == "coco" else [0, 1])
        archive = relative(args.photos, writer.folder)
        photos = {Path(m).name: archive + "::" + m for m in files}
        if name == "reasonseg":
            prepare_reason(base, writer)
        elif name == "coco":
            prepare_coco(base, blocked, photos, writer)
        elif name == "refclef":
            held = {r["image_id"] for r in references(base, name) if r["split"] != "train"}
            prepare_refer(base, name, held, photos, writer)
        else:
            prepare_refer(base, name, blocked, photos, writer)


if __name__ == "__main__":
    main()
