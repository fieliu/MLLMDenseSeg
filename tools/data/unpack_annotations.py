"""Unpack annotations and smaller datasets. Keep COCO JPEGs in the original ZIP."""
import argparse
import io
from pathlib import Path
import shutil
import zipfile


def unpack(source, output, limit=8 << 30):
    if shutil.disk_usage(output.parent).free < limit:
        raise OSError("Need space for uncompressed annotations and small datasets")
    output.mkdir(exist_ok=False)
    used = count = 0

    def expand(z, root):
        nonlocal used, count
        for m in z.infolist():
            if m.is_dir():
                continue
            dest = (root / m.filename).resolve()
            if not dest.is_relative_to(root.resolve()):
                raise ValueError(m.filename)
            if used + m.file_size > limit:
                raise ValueError("Archive exceeds extraction budget")
            if m.filename.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(z.read(m))) as inner:
                    expand(inner, dest.parent)
                continue
            used += m.file_size
            dest.parent.mkdir(exist_ok=True, parents=True)
            with z.open(m) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1

    for name in ("refcoco_annotations", "refclef", "annotations_trainval2014",
                 "ReasonSeg", "saiapr_tc-12"):
        with zipfile.ZipFile(source / (name + ".zip")) as z:
            expand(z, output)
        print(name, count, "files,", used, "bytes cumulative", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    unpack(args.source, args.output)
