"""Random access to rule shards without retaining their examples in RAM."""
from array import array
from bisect import bisect_right
from contextlib import contextmanager
from functools import lru_cache
import io
import json
from pathlib import Path
import zipfile

from PIL import Image


class ShardedRows:
    def __init__(self, index):
        index = Path(index)
        meta = json.loads(index.read_text(encoding="utf-8"))
        if meta["format"] != "dense-vlm-1" or not meta["paired"]:
            raise ValueError("Expected paired dense-vlm-1 shards")
        self.files, self.ends, self.offsets = [], [], {}
        n = 0
        for shard in meta["shards"]:
            path = index.parent / shard["file"]
            count = shard["count"]
            if not path.is_file() or count <= 0 or count % 2:
                raise ValueError(f"Missing or incomplete shard {path}")
            self.files.append(path)
            n += count
            self.ends.append(n)
        if not n or n != meta["rows"]:
            raise ValueError("Invalid shard total")

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, i):
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = bisect_right(self.ends, i)
        start = self.ends[k - 1] if k else 0
        with self.files[k].open("rb") as f:
            if k not in self.offsets:
                offsets = array("Q")
                pos = 0
                for line in f:
                    offsets.append(pos)
                    pos += len(line)
                if len(offsets) != self.ends[k] - start:
                    raise ValueError(f"Row count mismatch in {self.files[k]}")
                self.offsets[k] = offsets
            f.seek(self.offsets[k][i - start])
            row = json.loads(f.readline())
        row["image"], = row["images"]
        user, assistant = row["messages"]
        if user["role"] != "user" or assistant["role"] != "assistant" or not user["content"].startswith("<image>"):
            raise ValueError("Invalid VLM message pair")
        row["prompt"] = user["content"].removeprefix("<image>")
        row["answer"] = assistant["content"]
        return row


@lru_cache(maxsize=2)
def _photos(path):
    return zipfile.ZipFile(path)


@contextmanager
def open_example(root, row):
    archive, sep, member = row["image"].partition("::")
    path = root / archive
    source = io.BytesIO(_photos(path).read(member)) if sep else path
    with Image.open(source) as photo:
        if isinstance(row["mask"], str):
            with Image.open(root / row["mask"]) as mask:
                yield photo, mask
        else:
            from pycocotools import mask as coco
            labels = coco.decode(row["mask"])
            if row.get("ignore"):
                labels[coco.decode(row["ignore"]).astype(bool)] = 255
            yield photo, Image.fromarray(labels)
