"""Build partial, negative and empty open-vocabulary tasks from COCO-Stuff echoes.

The original ``prepare_sft.stuff`` generator only sampled the top present
classes, so every prompt listed classes that were actually visible.  This
script keeps those masks and adds four tasks with the same images:

* partial: prompt a subset of the present classes; the rest becomes ``other``
* negative: add absent classes to the mapping table; absent classes have no pixels
* hard_negative: absent classes are chosen from confusable names when possible
* empty: every prompt class is absent; the whole valid mask is ``other``

The prompts stay in the existing echo format, so no model or evaluator change is
needed for this stage.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image

from tools.data.prepare_sft import Writer

QUERY = "Segment the listed classes and mark the rest as other."

HARD_GROUPS = {
    "bicycle": ("motorcycle",),
    "motorcycle": ("bicycle", "car"),
    "car": ("bus", "truck", "train"),
    "bus": ("car", "truck", "train"),
    "train": ("bus", "car", "truck"),
    "truck": ("car", "bus", "train"),
    "boat": ("airplane",),
    "airplane": ("boat",),
    "cat": ("dog",),
    "dog": ("cat",),
    "horse": ("cow", "sheep"),
    "cow": ("horse", "sheep"),
    "sheep": ("horse", "cow"),
    "chair": ("couch", "bench"),
    "couch": ("chair", "bench"),
    "bench": ("chair", "couch"),
    "cup": ("bowl", "bottle", "wine glass"),
    "bowl": ("cup", "bottle"),
    "bottle": ("cup", "bowl", "wine glass"),
    "wine glass": ("cup", "bottle"),
    "traffic light": ("street sign", "stop sign"),
    "street sign": ("traffic light", "stop sign"),
    "stop sign": ("street sign", "traffic light"),
    "potted plant": ("plant-other",),
    "dining table": ("table-other",),
    "tv": ("computer monitor", "laptop"),
    "computer monitor": ("tv", "laptop"),
    "laptop": ("computer monitor", "tv"),
    "keyboard": ("mouse",),
    "mouse": ("keyboard",),
    "bread": ("sandwich", "cake", "donut"),
    "sandwich": ("bread", "pizza", "cake"),
    "pizza": ("sandwich", "cake"),
    "cake": ("bread", "donut", "pizza"),
    "apple": ("orange", "banana"),
    "orange": ("apple", "banana"),
    "banana": ("apple", "orange"),
    "carrot": ("broccoli",),
    "broccoli": ("carrot",),
    "skis": ("snowboard",),
    "snowboard": ("skis",),
    "tennis racket": ("baseball bat", "baseball glove"),
    "baseball bat": ("tennis racket", "baseball glove"),
    "baseball glove": ("baseball bat", "tennis racket"),
    "surfboard": ("skateboard",),
    "skateboard": ("surfboard",),
}


def labels(root):
    names = {}
    for line in (root / "labels.txt").read_text(encoding="utf-8").splitlines():
        key, name = line.split(": ", 1)
        if int(key):
            names[int(key) - 1] = name.strip()
    if len(names) != 182:
        raise ValueError("Expected the original COCO-Stuff labels.txt")
    return names


def echo_rows(echo_dir, limit):
    index = json.loads((echo_dir / "index.json").read_text(encoding="utf-8"))
    seen, rows = set(), []
    for shard in index["shards"]:
        with (echo_dir / shard["file"]).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key = Path(row["mask"]).stem
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
                if len(rows) >= limit:
                    return rows
    return rows


def select_absent(present, absent, count, rng, hard):
    """Pick ``count`` absent names; for hard negatives prefer confusable names."""
    pool = list(absent)
    selected = []
    if hard:
        preferred = [name for p in present for name in HARD_GROUPS.get(p, ())
                     if name in absent]
        rng.shuffle(preferred)
        for name in preferred:
            if name not in selected:
                selected.append(name)
            if len(selected) == count:
                return selected
        pool = [name for name in pool if name not in selected]
    rng.shuffle(pool)
    return selected + pool[:count - len(selected)]


def build(mask, present, classes, selected, absent, rng, task, mask_dir):
    """Return (new_classes, new_mask) for one task instance."""
    new_classes = ["other"] + selected + absent
    if task == "empty":
        empty = np.zeros_like(mask, dtype=np.uint8)
        empty[mask == 255] = 255
        return new_classes, empty
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[255] = 255
    for new, name in enumerate(selected, 1):
        lookup[present.index(name) + 1] = new
    return new_classes, lookup[mask]


def run(data, root, limit, workers=1):
    import os
    del workers
    echo_dir = root / "echo"
    mask_dir = root / "ov_masks"
    mask_dir.mkdir(exist_ok=False)
    names = labels(root)
    all_names = set(names.values()) - {"other"}
    rows = echo_rows(echo_dir, limit)
    if not rows:
        raise ValueError("No echo rows")
    rng = random.Random(0)
    stats = Counter()
    other_mass = {key: [] for key in ("partial", "negative", "hard_negative", "empty")}
    absent_count = {key: [] for key in other_mass}
    writers = {key: Writer(root / key) for key in other_mass}
    try:
        for i, row in enumerate(rows):
            present = list(row["classes"][1:])
            if not present or len(present) > 9:
                raise ValueError(f"Unexpected echo classes: {row['classes']}")
            old = np.array(Image.open(echo_dir / row["mask"]).convert("L"))
            if old.max() > len(present) or old.max() == 255:
                # 255 is the ignore label; keep it and check real labels.
                real = old[old != 255]
                if real.size and real.max() > len(present):
                    raise ValueError(f"Echo mask labels do not match {present}")
            absent = sorted(all_names - set(present))
            key = Path(row["mask"]).stem
            image = row["images"][0]
            seen = set()
            for task in ("partial", "negative", "hard_negative", "empty"):
                r = random.Random(f"{key}/{task}")
                if task == "partial":
                    selected = r.sample(present, r.randint(1, min(4, len(present))))
                    absent_sel = []
                elif task == "negative":
                    selected = r.sample(present, r.randint(1, min(3, len(present))))
                    absent_sel = select_absent(selected, absent, r.randint(2, 4), r, hard=False)
                elif task == "hard_negative":
                    selected = r.sample(present, r.randint(1, min(3, len(present))))
                    absent_sel = select_absent(selected, absent, r.randint(1, 3), r, hard=True)
                else:
                    selected = []
                    absent_sel = select_absent([], absent, r.randint(3, 5), r, hard=False)
                classes, new_mask = build(old, present, row["classes"], selected,
                                          absent_sel, r, task, mask_dir)
                name = f"{key}_{task}.png"
                Image.fromarray(new_mask).save(mask_dir / name, compress_level=1)
                codes = r.sample(range(10), len(classes))
                writers[task].pair(image, f"../ov_masks/{name}", QUERY, classes, codes, "echo")
                other_mass[task].append(float((new_mask[old != 255] == 0).mean()))
                absent_count[task].append(len(absent_sel))
                stats[task] += 1
            if (i + 1) % 2000 == 0:
                print("processed", i + 1, flush=True)
    finally:
        for writer in writers.values():
            writer.__exit__(None, None, None)
    summary = {}
    for task in other_mass:
        values = np.array(other_mass[task])
        summary[task] = dict(
            images=stats[task],
            rows=int(stats[task] * 2),
            other_mean=float(values.mean()),
            other_median=float(np.median(values)),
            other_under_5pct=float((values < 0.05).mean()),
            absent_mean=float(np.mean(absent_count[task])),
        )
    summary["full_echo_rows"] = len(rows) * 2
    summary["labels"] = len(all_names)
    (root / "ov_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--root", type=Path, default=Path("data/sft"))
    parser.add_argument("--limit", type=int, default=32000)
    parser.add_argument("--workers", type=int, default=1)
    opt = parser.parse_args()
    run(opt.data, opt.root, opt.limit, opt.workers)
