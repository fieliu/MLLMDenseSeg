"""Build small deterministic paired diagnostics from the official validation splits."""
import argparse
import json
from pathlib import Path
import random
import zipfile

from PIL import Image

from densesegmllm.data.rules import instruction
from tools.data.prepare_vlm import REFER, references, relative, rle, reason_mask


def refcoco(data, folder, rng):
    base = data / "unpacked"
    meta = json.loads((base / REFER["refcoco"][0] / "instances.json").read_bytes())
    images = {r["id"]: r for r in meta["images"]}
    anns = {r["id"]: r for r in meta["annotations"]}
    rows = [r for r in references(base, "refcoco") if r["split"] == "val"]
    rng.shuffle(rows)
    archive = data / "raw/train2014.zip"
    with zipfile.ZipFile(archive) as z:
        seen = set()
        for r in rows:
            key = r["image_id"]
            if key in seen:
                continue
            im, ann = images[key], anns[r["ann_id"]]
            member = "train2014/" + im["file_name"]
            if ann["image_id"] != key or member not in z.NameToInfo:
                raise ValueError(f"Bad val reference {key}")
            mask = rle([ann["segmentation"]], im)
            if mask:
                seen.add(key)
                yield (relative(archive, folder) + "::" + member, mask,
                       "Segment this referent: " + r["sentences"][0]["sent"])


def reasonseg(data, folder, rng):
    paths = sorted((data / "unpacked/ReasonSeg/val").glob("*.json"))
    rng.shuffle(paths)
    for path in paths:
        row = json.loads(path.read_bytes())
        photo = path.with_suffix(".jpg")
        with Image.open(photo) as image:
            w, h = image.size
        pixels = reason_mask(row["shapes"], h, w)
        if not (pixels == 1).any():
            continue
        mask = folder / (path.stem + ".png")
        Image.fromarray(pixels).save(mask)
        yield (relative(photo, folder), mask.name,
               "Segment the answer to this request: " + row["text"][0])


def build(data, folder, count, seed):
    folder.mkdir(parents=True, exist_ok=False)
    for source in (refcoco, reasonseg):
        examples = source(data, folder, random.Random(seed))
        with (folder / f"{source.__name__}.jsonl").open("x", encoding="utf-8") as out:
            for _ in range(count):
                image, mask, query = next(examples)
                for symbols in ([0, 1], [1, 0]):
                    row = dict(query=" ".join(query.split()), classes=["background", "target"],
                               symbols=symbols, mode="echo", reverse=False)
                    prompt, answer = instruction(**row)
                    out.write(json.dumps(dict(row, image=image, mask=mask,
                                              prompt=prompt, answer=answer)) + "\n")
        print(source.__name__, count, "val images,", count * 2, "prompts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/val_swap"))
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    build(args.data, args.output, args.count, args.seed)
