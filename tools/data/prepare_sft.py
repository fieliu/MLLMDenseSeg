"""Prepare LLaVA, COCO-Stuff mapping tables and existing ReasonSeg explanations."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import io
from itertools import islice
import json
from pathlib import Path
import random
import zipfile

import numpy as np
from PIL import Image

from densesegmllm.data.rules import MARKER, instruction
from tools.data.prepare_vlm import references, relative


class Writer:
    def __init__(self, folder, qa=False):
        self.folder, self.qa = folder, qa
        folder.mkdir(parents=True, exist_ok=False)
        self.shards, self.images = [], set()
        self.file = None
        self.n = 0

    def write(self, image, prompt, answer, **fields):
        if self.n % 2048 == 0:
            if self.file:
                self.file.close()
            name = f"part-{len(self.shards):05d}.jsonl"
            self.shards.append(dict(file=name, count=0))
            self.file = (self.folder / name).open("x", encoding="utf-8", newline="\n")
        row = dict(images=[image], messages=[dict(role="user", content="<image>" + prompt),
                                           dict(role="assistant", content=answer)], **fields)
        self.file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.n += 1
        self.shards[-1]["count"] += 1
        self.images.add(image)

    def pair(self, image, mask, query, classes, codes, mode, explanation=None):
        for flip, symbols in enumerate((codes, codes[::-1])):
            reverse = bool(flip) if mode == "discover" else False
            prompt, answer = instruction(query, classes, symbols, mode, reverse, explanation)
            self.write(image, prompt, answer, mask=mask, query=query, classes=classes,
                       symbols=symbols, mode=mode, reverse=reverse,
                       **({"explanation": explanation} if explanation else {}))

    def __enter__(self):
        return self

    def __exit__(self, exc, *args):
        if self.file:
            self.file.close()
        if exc:
            return
        if not self.n or (not self.qa and self.n % 2):
            raise ValueError(f"Empty or incomplete {self.folder}")
        info = dict(format="dense-qa-1" if self.qa else "dense-vlm-1", paired=not self.qa,
                    rows=self.n, images=len(self.images), shards=self.shards)
        (self.folder / "index.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(self.folder, self.n, "rows", len(self.images), "images", flush=True)


def blocked_images(data):
    dev = {json.loads(line)["image_id"] for line in (data / "pilot/dev.jsonl").read_text().splitlines()
           if line.strip()}
    held = {r["image_id"] for name in ("refcoco", "refcoco+", "refcocog")
            for r in references(data / "unpacked", name) if r["split"] != "train"}
    return held | dev, dev


def qa_turn(record):
    # Only the first turn is independent of prior assistant history.
    turns = record["conversations"]
    if len(turns) < 2 or turns[0]["from"] != "human" or turns[1]["from"] != "gpt":
        return None
    q = turns[0]["value"].replace("<image>", "").strip()
    a = turns[1]["value"].strip()
    if not q or not a or any(t in q + a for t in (MARKER, "<image>", "<|")):
        return None
    return q, a


def qa(data, root, blocked, tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    template = tok.apply_chat_template([dict(role="user", content=[
        dict(type="image"), dict(type="text", text="__QUESTION__")])],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if template.count("__QUESTION__") != 1 or template.count("<|image_pad|>") != 1:
        raise ValueError("Unexpected 512px Qwen chat template")
    stats = Counter()
    archive = data / "raw/train2014.zip"
    rows = json.loads((data / "extended/llava/llava_instruct_150k.json").read_bytes())
    with zipfile.ZipFile(archive) as z:
        available = set(z.namelist())
    with Writer(root / "llava", qa=True) as out:
        prefix = relative(archive, out.folder) + "::"
        for start in range(0, len(rows), 512):
            batch = []
            for row in rows[start:start+512]:
                key = int(Path(row["image"]).stem)
                member = f"train2014/COCO_train2014_{key:012d}.jpg"
                if key in blocked:
                    stats["excluded_image"] += 1
                    continue
                if member not in available:
                    raise FileNotFoundError(member)
                turn = qa_turn(row)
                if turn is None:
                    stats["invalid"] += 1
                    continue
                batch.append((prefix + member, *turn))
            if not batch:
                continue
            qs = tok.backend_tokenizer.encode_batch([template.replace("__QUESTION__", q)
                                                    for _, q, _ in batch], add_special_tokens=False)
            ans = tok.backend_tokenizer.encode_batch([a for _, _, a in batch], add_special_tokens=False)
            for (path, prompt, answer), q, a in zip(batch, qs, ans):
                length = len(q.ids) + 255 + len(a.ids) + 1
                if length > 1024:
                    stats["overlength"] += 1
                    continue
                stats["longest"] = max(stats["longest"], length)
                out.write(path, prompt, answer, tokens=length)
    print("LLaVA", stats)


def reason(data, root):
    base = data / "unpacked/ReasonSeg"
    sources = json.loads((base / "explanatory/train.json").read_bytes())
    norm = lambda s: " ".join(s.split())
    lookup = {(r["image"], norm(r["query"])): norm(r["outputs"]) for r in sources}
    used = set()
    with Writer(root / "reason") as out:
        folder = data / "vlm/reasonseg"
        for part in sorted(folder.glob("part-*.jsonl")):
            with part.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    name = Path(row["images"][0]).name
                    key = (name, row["query"].removeprefix("Segment the answer to this request: "))
                    if key not in lookup or key in used:
                        continue
                    photo = base / "train" / name
                    mask = folder / row["mask"]
                    if not photo.is_file() or not mask.is_file():
                        raise FileNotFoundError(key)
                    out.pair(relative(photo, out.folder), relative(mask, out.folder), row["query"],
                             row["classes"], [0, 1], "explain", lookup[key])
                    used.add(key)
        if used != lookup.keys():
            raise ValueError("Unmatched explanation references")


def remap(mask, names):
    # 255 stays void. Up to 9 foreground codes leave one digit for other.
    areas = np.bincount(mask.ravel(), minlength=256)
    choices = sorted((i for i in range(255) if areas[i] >= mask.size * .005),
                     key=lambda i: (-areas[i], names[i]))[:9]
    selected = sorted(choices, key=names.__getitem__)
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[255] = 255
    lookup[selected] = range(1, len(selected) + 1)
    return ["other"] + [names[i] for i in selected], lookup[mask]


def stuff(data, root, blocked, dev, workers):
    names = {}
    for line in (root / "labels.txt").read_text(encoding="utf-8").splitlines():
        key, name = line.split(": ", 1)
        if int(key):
            names[int(key)-1] = name.strip()
    if len(names) != 182 or names.get(16) != "cat":
        raise ValueError("Expected the original COCO-Stuff labels.txt")
    query = ("Segment up to nine largest COCO-Stuff classes covering at least 0.5% each. "
             "Use other for the remaining labeled pixels.")
    pairs = data / "extended/panoptic/train2017_pairs.jsonl"
    masks = root / "masks"
    masks.mkdir(exist_ok=False)
    stats = Counter()
    with ExitStack() as stack:
        writers = {key: stack.enter_context(Writer(root / key)) for key in
                   ("echo", "discover", "dev_echo", "dev_discover")}
        z = stack.enter_context(zipfile.ZipFile(data / "raw/stuffthingmaps_trainval2017.zip"))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))

        def convert(row):
            key = row["image_id"]
            with Image.open(io.BytesIO(z.read(f"train2017/{key:012d}.png"))) as img:
                classes, pixels = remap(np.asarray(img), names)
            if len(classes) < 3:
                return None
            name = f"{key:012d}.png"
            Image.fromarray(pixels).save(masks / name, compress_level=1)
            return row, name, classes

        def selected():
            for line in stack.enter_context(pairs.open(encoding="utf-8")):
                row = json.loads(line)
                if row["image_id"] in blocked and row["image_id"] not in dev:
                    stats["heldout"] += 1
                else:
                    yield row

        def ordered_batches(rows):
            while batch := list(islice(rows, 512)):
                yield from pool.map(convert, batch)

        for result in ordered_batches(selected()):
            if result is None:
                stats["less_than_two"] += 1
                continue
            row, name, classes = result
            key = row["image_id"]
            split = "dev_" if key in dev else ""
            photo, sep, member = row["image"].partition("::")
            image = relative(data.parent / photo, writers["echo"].folder) + sep + member
            codes = random.Random(key).sample(range(10), len(classes))
            writers[split + "echo"].pair(image, "../masks/" + name,
                                         "Segment the listed classes and mark the rest as other.",
                                         classes, codes, "echo")
            writers[split + "discover"].pair(image, "../masks/" + name, query, classes,
                                             list(range(len(classes))), "discover")
            stats[split + "images"] += 1
    print("Stuff", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--tokenizer", default="weights/Qwen3.5-2B")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--sources", nargs="+", choices=["llava", "reason", "stuff"],
                        default=["llava", "reason", "stuff"])
    opts = parser.parse_args()
    if opts.workers < 1:
        parser.error("--workers must be positive")
    data = opts.data
    root = data / "sft"
    blocked, dev = blocked_images(data)
    if "llava" in opts.sources:
        qa(data, root, blocked, opts.tokenizer)
    if "reason" in opts.sources:
        reason(data, root)
    if "stuff" in opts.sources:
        stuff(data, root, blocked, dev, opts.workers)


if __name__ == "__main__":
    main()
