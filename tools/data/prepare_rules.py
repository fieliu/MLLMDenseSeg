"""Build paired rule manifests from train-only RefCOCO rows without copying images."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path

from densesegmllm.data.rules import examples


def export(source, output, dev_images=8, seed=17):
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    # Preserve the existing pilot split: last eight distinct images in the seeded export.
    keys = list(dict.fromkeys(r["image_id"] for r in rows))
    if not 0 < dev_images < len(keys):
        raise ValueError("Need at least one train and one dev image")
    dev = set(keys[-dev_images:])
    output.mkdir(parents=True, exist_ok=False)
    counts = {}
    with ExitStack() as stack:
        handles = {}
        for i, row in enumerate(rows):
            split = "dev" if row["image_id"] in dev else "train"
            for key in ("image", "mask"):
                path = source.parent / row[key]
                if not path.is_file():
                    raise FileNotFoundError(path)
                row[key] = Path(os.path.relpath(path, output)).as_posix()
            for group, record in examples(row, i, seed):
                if group == "heldout" and split == "train":
                    continue
                name = f"{split}_{group}.jsonl"
                if name not in handles:
                    handles[name] = stack.enter_context((output / name).open("x", encoding="utf-8"))
                    counts[name] = 0
                handles[name].write(json.dumps(record, ensure_ascii=False) + "\n")
                counts[name] += 1
    print(json.dumps(counts, sort_keys=True))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dev-images", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    opts = parser.parse_args()
    export(opts.source, opts.output, opts.dev_images, opts.seed)
