"""Paired binary diagnostic. Both prompts use identical images and class order."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from accelerate.utils import set_seed
from safetensors.torch import load_model
import torch

from ..data.segmentation import SegmentationData, format_prompt
from ..models.backbones.qwen import FrozenTowers
from ..models.heads.vocabulary import full_vocab_predict
from ..models.segmenter import Segmenter


@torch.no_grad()
def evaluate(folder, manifest, digits, limit):
    args = argparse.Namespace(**json.loads((folder / "run.json").read_text())["config"])
    if args.smoke != (manifest is None):
        raise ValueError("Use a held-out --manifest for real checkpoints, omit for synthetic tests")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda" and args.precision == "bf16"
    set_seed(args.seed)
    args.gradient_checkpointing = False
    towers = FrozenTowers(args, device, torch.bfloat16 if bf16 else torch.float32)
    model = Segmenter(towers, args.variant, args.width).to(device).eval()
    load_model(model, str(folder / "model.safetensors"))
    data = SegmentationData(manifest, args.size, "fixed", args.seed)
    count = min(len(data), limit)
    totals = torch.zeros(5, device=device)
    for i in range(count):
        rgb, y, query, classes = data.example(i)
        if len(classes) != 2:
            raise ValueError("Swap diagnostic expects exactly two classes")
        y = y.to(device)
        mass = y.sum(-1)
        visual = towers.extract(rgb)
        matches = []
        for symbols in (digits, digits[::-1]):
            ids, codes = towers.encode(format_prompt(query, classes, symbols, [0, 1]), symbols)
            with torch.autocast("cuda", torch.bfloat16) if bf16 else nullcontext():
                features = model(towers, visual, ids)
                raw = full_vocab_predict(features, towers.qwen.lm_head.weight, args.chunk)
            matches.append(raw[0, :, None] == codes)
        a, b = matches
        totals += torch.stack((mass.sum(), (a * y).sum(), (b * y).sum(),
                               ((a & b) * y).sum(), ((a.sum(-1) + b.sum(-1)) * mass).sum() / 2))
    mass, normal, swapped, both, legal = totals.tolist()
    return dict(smoke=args.smoke, images_or_expressions=count, digits=digits,
                accuracy=normal/mass, swapped_accuracy=swapped/mass,
                both_correct=both/mass, legal_rate=legal/mass)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--digits", type=int, nargs=2, default=[0, 1], choices=range(10))
    parser.add_argument("--limit", type=int, default=64)
    opt = parser.parse_args()
    if opt.digits[0] == opt.digits[1] or opt.limit <= 0:
        parser.error("Use distinct digits and a positive limit")
    for folder in opt.checkpoints:
        print(folder, json.dumps(evaluate(folder, opt.manifest, opt.digits, opt.limit)))
