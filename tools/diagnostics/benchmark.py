"""Full image-resolution binary segmentation evaluation, one prediction per expression."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from pycocotools import mask as coco
from safetensors.torch import load_model
import torch
import torch.nn.functional as F

from densesegmllm.data.rules import MARKER, instruction
from densesegmllm.data.segmentation import prepare_image
from densesegmllm.data.shards import open_photo
from densesegmllm.models.backbones.qwen import FrozenTowers
from densesegmllm.models.dino import response_ids
from densesegmllm.training.dino import build_model
from tools.data.prepare_vlm import REFER, references, rle, reason_mask

SPLITS = {"reasonseg": ("val", "test"), "refcoco": ("val", "testA", "testB"),
          "refcoco+": ("val", "testA", "testB"), "refcocog": ("val", "test")}
COUNTS = {"reasonseg": (200, 779), "refcoco": (10834, 5657, 5095),
          "refcoco+": (10758, 5726, 4889), "refcocog": (4896, 9602)}


def examples(root, name):
    """ReasonSeg follows LISA's first question. REFER uses every sentence."""
    base = root / "unpacked"
    out = defaultdict(list)
    if name == "reasonseg":
        for split in SPLITS[name]:
            for path in sorted((base / "ReasonSeg" / split).glob("*.json")):
                query = json.loads(path.read_bytes())["text"][0]
                out[split].append((path.stem, str(path.with_suffix(".jpg")), path,
                                   "Segment the answer to this request: " + query.strip()))
    else:
        meta = json.loads((base / REFER[name][0] / "instances.json").read_bytes())
        ims = {im["id"]: im for im in meta["images"]}
        anns = {ann["id"]: ann for ann in meta["annotations"]}
        for ref in references(base, name):
            split = ref["split"]
            if split == "train":
                continue
            im, ann = ims[ref["image_id"]], anns[ref["ann_id"]]
            if im["id"] != ann["image_id"] or split not in SPLITS[name]:
                raise ValueError("Inconsistent REFER record")
            mask = rle([ann["segmentation"]], im)
            if not mask:
                raise ValueError(f"Missing mask {ann['id']}")
            photo = str(root / "raw/train2014.zip") + "::train2014/" + im["file_name"]
            for sentence in ref["sentences"]:
                key = f"{ref['ref_id']}/{sentence['sent_id']}"
                out[split].append((key, photo, mask, "Segment this referent: " + sentence["sent"].strip()))
    for split, n in zip(SPLITS[name], COUNTS[name]):
        rows = out[split]
        rows.sort(key=lambda row: (row[1], row[0]))
        if len(rows) != n or len({row[0] for row in rows}) != n:
            raise ValueError(f"Check coverage of {name} {split}: {len(rows)} vs {n}")
    return out


@lru_cache(maxsize=24)
def image_tensor(path, size):
    with open_photo(Path("."), path) as image:
        return prepare_image(image, None, size, 0)[0], image.size


def original_mask(grid, size, width, height):
    scale = size / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (size - w) // 2, (size - h) // 2
    nearest = Image.Resampling.NEAREST
    mask = Image.fromarray(grid.astype(np.uint8)).resize((size, size), nearest)
    return np.asarray(mask.crop((left, top, left+w, top+h)).resize((width, height), nearest))


def score(row, codes, triggered, exact, size):
    key, photo, mask, _ = row
    _, (w, h) = image_tensor(photo, size)
    if isinstance(mask, Path):
        gt = reason_mask(json.loads(mask.read_bytes())["shapes"], h, w)
    else:
        gt = coco.decode(mask)
    if gt.shape != (h, w):
        raise ValueError(f"Image/mask mismatch on {key}")
    pred = original_mask(codes, size, w, h)
    valid = gt != 255
    fg = (pred == 1) & valid
    inter = int(np.count_nonzero(fg & (gt == 1)))
    union = int(np.count_nonzero(fg | (gt == 1)))
    return dict(id=key, image=Path(photo).name, inter=inter, union=union,
                exact=exact, trigger=triggered, invalid=int(np.count_nonzero((pred == 2) & valid)),
                pixels=int(valid.sum()))


def summarize(records):
    rows = list(records.values())
    n = len(rows)
    return dict(n=n, images=len({r["image"] for r in rows}),
                ciou=100 * sum(r["inter"] for r in rows) / max(1, sum(r["union"] for r in rows)),
                giou=100 * sum((r["inter"]/r["union"] if r["union"] else 1.) if r["trigger"]
                                else 0. for r in rows) / n,
                trigger=sum(r["trigger"] for r in rows), exact=sum(r["exact"] for r in rows),
                invalid_fraction=sum(r["invalid"] for r in rows)/sum(r["pixels"] for r in rows))


@torch.no_grad()
def predict(rows, model, towers, args, chunk):
    # The draft is fixed by the user instruction, independent of all masks.
    # Accept it only if EVERY causal next-token argmax agrees, otherwise decode normally.
    photos = list(dict.fromkeys(r[1] for r in rows))
    rgb = torch.stack([image_tensor(path, args.size)[0] for path in photos])
    visual = towers.extract(rgb)
    idx = torch.tensor([photos.index(r[1]) for r in rows], device=towers.device)
    fine, merged, residuals = model.align(towers, visual)
    if residuals:
        raise ValueError("Requires premerge injection")
    fine = fine.index_select(0, idx)
    merged = merged.view(len(photos), -1, merged.size(-1)).index_select(0, idx).flatten(0, 1)
    prefixes = []
    for row in rows:
        prompt, answer = instruction(row[3], ["background", "target"], [0, 1], "echo")
        ids, codes = towers.encode(prompt, [0, 1])
        prefixes.append(ids[0])
    draft = response_ids(towers, answer.removesuffix(MARKER)) + response_ids(towers, MARKER)
    suffix = ids.new_tensor(draft)
    tokens = torch.nn.utils.rnn.pad_sequence([torch.cat((p, suffix)) for p in prefixes], batch_first=True)
    if tokens.size(1) > args.max_seq_len:
        raise ValueError("Input exceeds configured maximum")
    lengths = ids.new_tensor([len(p) for p in prefixes])
    mask = (torch.arange(tokens.size(1), device=ids.device) < lengths[:, None] + len(draft)).long()
    hidden, states, _ = model._language(towers, tokens, merged, {}, mask=mask)
    table = towers.qwen.lm_head.weight
    index = lengths[:, None] - 1 + torch.arange(len(draft), device=ids.device)
    h = hidden[torch.arange(len(rows), device=ids.device)[:, None], index]
    verified = (F.linear(h.to(table.dtype), table).argmax(-1) == suffix).all(-1)
    features = model.readout(fine, states, mask)
    raw = torch.cat([F.linear(x.to(table.dtype), table).max(-1).indices
                     for x in features.flatten(0, 1).split(chunk)]).view(len(rows), -1)
    ok = verified.tolist()
    triggered = ok.copy()
    for j, accepted in enumerate(ok):
        if not accepted:
            pos = photos.index(rows[j][1])
            single = (visual[0][pos:pos+1], None, None)
            _, generated = model.generate(towers, single, prefixes[j][None], 32, chunk)
            triggered[j] = generated is not None
            raw[j] = generated[0] if triggered[j] else -1
    grid = torch.where(raw == codes[0, 1], 1, torch.where(raw == codes[0, 0], 0, 2))
    return grid.byte().view(len(rows), towers.grid_size, towers.grid_size).cpu().numpy(), triggered, ok


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--datasets", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--limit", type=int, help="Test only, count per split")
    opt = p.parse_args()
    opt.output.mkdir(parents=True, exist_ok=True)
    weights = opt.checkpoint / "model.safetensors"
    run = json.loads((opt.checkpoint / "run.json").read_bytes())
    args = argparse.Namespace(**run["config"])
    args.gradient_checkpointing = False
    with weights.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    spec = dict(step=run["step"], sha256=checksum, size=args.size, limit=opt.limit,
                mapping=[0, 1], mode="verified_greedy", batch=opt.batch, chunk=opt.chunk)
    path = opt.output / "protocol.json"
    if path.exists() and json.loads(path.read_bytes()) != spec:
        raise ValueError("Cannot mix evaluation runs")
    write(path, spec)
    device = torch.device("cuda")
    towers = FrozenTowers(args, device, torch.bfloat16)
    model = build_model(towers, args).to(device).eval()
    load_model(model, str(weights))
    for name in opt.datasets:
        data = examples(opt.data, name)
        for split in SPLITS[name]:
            key = name + "_" + split
            rows = data[split][:opt.limit]
            file = opt.output / (key + ".jsonl")
            records = {}
            if file.exists():
                with file.open("rb+") as f:
                    while line := f.readline():
                        if not line.endswith(b"\n"):
                            f.truncate(f.tell() - len(line))
                            break
                        rec = json.loads(line)
                        records[rec["id"]] = rec
            if list(records) != [r[0] for r in rows[:len(records)]]:
                raise ValueError("Resume order mismatch")
            print("START", key, len(records), "/", len(rows), flush=True)
            tick, start = time.monotonic(), len(records)
            with file.open("a", encoding="utf-8") as f:
                for i in range(start, len(rows), opt.batch):
                    batch = rows[i:i+opt.batch]
                    with torch.autocast("cuda", torch.bfloat16):
                        grids, triggered, exact = predict(batch, model, towers, args, opt.chunk)
                    for row, grid, trig, matched in zip(batch, grids, triggered, exact):
                        rec = score(row, grid, trig, matched, args.size)
                        records[rec["id"]] = rec
                        f.write(json.dumps(rec) + "\n")
                    f.flush()
                    if i == start or (i-start) % (32*opt.batch) == 0:
                        print(key, len(records), "/", len(rows), round(time.monotonic()-tick, 2), flush=True)
            report = summarize(records)
            write(opt.output / (key + ".json"), report)
            print("DONE", key, report, flush=True)


if __name__ == "__main__":
    main()
