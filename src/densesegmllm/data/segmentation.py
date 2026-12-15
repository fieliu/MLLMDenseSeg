"""Single-image segmentation manifests and a deterministic offline smoke fixture."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .shards import ShardedRows, open_example


def prepare_image(image, mask, size, n_classes):
    if mask is not None and (image.size != mask.size or mask.mode not in ("P", "L", "I", "I;16")):
        raise ValueError("Expected same-sized image and single-channel class-index mask")
    w, h = image.size
    scale = size / max(w, h)
    shape = (max(1, round(w * scale)), max(1, round(h * scale)))
    left, top = (size - shape[0]) // 2, (size - shape[1]) // 2
    rgb = Image.new("RGB", (size, size), (128, 128, 128))
    rgb.paste(image.convert("RGB").resize(shape, Image.Resampling.BICUBIC), (left, top))
    pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
    if mask is None:
        return pixels, None
    y = torch.full((size, size), 255, dtype=torch.long)
    values = np.array(mask.resize(shape, Image.Resampling.NEAREST), dtype=np.int64)
    y[top:top + shape[1], left:left + shape[0]] = torch.from_numpy(values)
    if ((y != 255) & ((y < 0) | (y >= n_classes))).any() or (y == 255).all():
        raise ValueError("Mask labels must be class indices or 255 (ignore), with some valid pixels")
    target = (y[..., None] == torch.arange(n_classes)).float()
    target = F.avg_pool2d(target.permute(2, 0, 1), 16, 16).flatten(1).T
    return pixels, target


class SegmentationData(torch.utils.data.Dataset):
    def __init__(self, manifest, size, mapping, seed):
        self.size, self.mapping, self.seed = size, mapping, seed
        if manifest is None:
            self.rows = None
            return
        self.root = Path(manifest).parent
        if Path(manifest).name == "index.json":
            self.rows = ShardedRows(manifest)
            return
        with open(manifest, encoding="utf-8-sig") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if not self.rows:
            raise ValueError("Empty manifest")

    def __len__(self):
        return len(self.rows) if self.rows is not None else 16

    def example(self, i):
        if self.rows is None:
            mask = np.zeros((64, 64), np.uint8)
            start = 8 + i % 4 * 8
            mask[16:48, start:start + 24] = 1
            image = np.zeros((64, 64, 3), np.uint8)
            image[..., 0] = mask * 255
            x, y = prepare_image(Image.fromarray(image), Image.fromarray(mask), self.size, 2)
            classes, query = ["background", "target"], "Segment the red rectangle."
        else:
            row = self.rows[i]
            classes, query = row["classes"], row["query"]
            with open_example(self.root, row) as (image, mask):
                x, y = prepare_image(image, mask, self.size, len(classes))
        if not 2 <= len(classes) <= 10 or len(set(classes)) != len(classes):
            raise ValueError("Expected 2 to 10 distinct class names, background first")
        return x, y, query, classes

    def __getitem__(self, key):
        epoch, i = divmod(key, len(self))
        x, y, query, classes = self.example(i)
        rng = random.Random(f"{self.seed}/{epoch}/{i}")
        symbols = list(range(len(classes)))
        order = list(symbols)
        if self.mapping == "swap":
            rng.shuffle(symbols)
            rng.shuffle(order)
        elif self.mapping == "random":
            symbols = rng.sample(range(10), len(classes))
            rng.shuffle(order)
        prompt = format_prompt(query, classes, symbols, order)
        return x, y, prompt, symbols


def format_prompt(query, classes, symbols, order):
    return query + "\n" + "\n".join(f"{classes[j]} = {symbols[j]}" for j in order)
