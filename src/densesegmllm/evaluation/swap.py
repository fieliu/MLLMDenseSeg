"""Paired binary diagnostic. Both prompts use identical images and class order."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from accelerate.utils import set_seed
from safetensors.torch import load_model
import torch

from ..data.segmentation import SegmentationData, format_prompt
from ..data.rules import paired, read_rule
from ..models.backbones.qwen import FrozenTowers
from ..models.heads.vocabulary import full_vocab_predict
from ..models.dino import VARIANTS, MARKER, response_ids
from ..models.segmenter import Segmenter
from ..training.dino import build_model


@torch.no_grad()
def evaluate(folder, manifest, digits, limit, generate=False, max_tokens=32, rules=False):
    args = argparse.Namespace(**json.loads((folder / "run.json").read_text())["config"])
    if args.smoke != (manifest is None):
        raise ValueError("Use a held-out --manifest for real checkpoints, omit for synthetic tests")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda" and args.precision == "bf16"
    set_seed(args.seed)
    args.gradient_checkpointing = False
    towers = FrozenTowers(args, device, torch.bfloat16 if bf16 else torch.float32)
    v1 = args.variant in VARIANTS
    if generate and not v1:
        raise ValueError("Free generation requires a DINO V1 checkpoint")
    model = (build_model(towers, args) if v1 else Segmenter(towers, args.variant, args.width))
    model.to(device).eval()
    load_model(model, str(folder / "model.safetensors"))
    return evaluate_loaded(model, towers, args, device, manifest, digits, limit, generate,
                           max_tokens, rules)


@torch.no_grad()
def evaluate_loaded(model, towers, args, device, manifest, digits, limit, generate, max_tokens, rules):
    bf16 = device.type == "cuda" and args.precision == "bf16"
    v1 = args.variant in VARIANTS
    data = SegmentationData(manifest, args.size, "fixed", args.seed)
    if rules and (not v1 or not paired(data.rows)):
        raise ValueError("Use a paired rule manifest with a DINO V1 checkpoint")
    count = min(len(data) // 2 if rules else len(data), limit)
    totals = torch.zeros(13, device=device)
    triggers = exact = 0
    for i in range(count):
        rgb, y, query, classes = data.example(2 * i if rules else i)
        if len(classes) != 2:
            raise ValueError("Swap diagnostic expects exactly two classes")
        y = y.to(device)
        mass = y.sum(-1)
        visual = towers.extract(rgb)
        matches = []
        for j in range(2):
            if rules:
                prompt, symbols, answer = read_rule(data.rows[2 * i + j])
            else:
                symbols = digits[::-1] if j else digits
                prompt, answer = format_prompt(query, classes, symbols, [0, 1]), ""
            ids, codes = towers.encode(prompt, symbols)
            if v1:
                target = response_ids(towers, answer) + response_ids(towers, MARKER)
            with torch.autocast("cuda", torch.bfloat16) if bf16 else nullcontext():
                if generate:
                    tokens, raw = model.generate(towers, visual, ids, max_tokens, args.chunk)
                    exact += int(tokens == target)
                    if raw is None:
                        matches.append(torch.zeros_like(y, dtype=torch.bool))
                        continue
                    triggers += 1
                else:
                    if v1:
                        suffix = ids.new_tensor([target])
                        features, _ = model(towers, visual, torch.cat((ids, suffix), dim=1))
                    else:
                        features = model(towers, visual, ids)
                    raw = full_vocab_predict(features, towers.qwen.lm_head.weight, args.chunk)
            matches.append(raw[0, :, None] == codes)
        a, b = matches
        # Pixel counts under a piecewise-constant grid prediction. Keep the
        # background-only accuracy for comparison on imbalanced binary masks.
        fg, bg = y[:, 1], y[:, 0]
        totals += torch.stack((mass.sum(), (a * y).sum(), (b * y).sum(),
                               ((a & b) * y).sum(), ((a.sum(-1) + b.sum(-1)) * mass).sum() / 2,
                               bg.sum(), (a[:, 1] * fg).sum(), fg.sum() + (a[:, 1] * bg).sum(),
                               (b[:, 1] * fg).sum(), fg.sum() + (b[:, 1] * bg).sum(),
                               fg.sum(), ((a[:, 1] & b[:, 1]) * fg).sum(),
                               ((a[:, 0] & b[:, 0]) * bg).sum()))
    mass, normal, swapped, both, legal, bg, ia, ua, ib, ub, fg, both_fg, both_bg = totals.tolist()
    return dict(smoke=args.smoke, images_or_expressions=count, digits="manifest" if rules else digits,
                mode="generate" if generate else ("forced_answer" if rules else
                                                   "forced_marker" if v1 else "direct"),
                answer_exact=exact/(2*count) if generate else None,
                trigger_rate=triggers/(2*count) if generate else None,
                background_only_accuracy=bg/mass,
                both_correct_fg=both_fg/fg if fg else None,
                both_correct_bg=both_bg/bg if bg else None,
                grid_fg_iou=ia/ua if ua else None, swapped_grid_fg_iou=ib/ub if ub else None,
                accuracy=normal/mass, swapped_accuracy=swapped/mass,
                both_correct=both/mass, legal_rate=legal/mass)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--manifest", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--digits", type=int, nargs=2, default=[0, 1], choices=range(10))
    group.add_argument("--rules", action="store_true", help="Use paired prompts and answers from manifest")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=32)
    opt = parser.parse_args()
    if opt.digits[0] == opt.digits[1] or min(opt.limit, opt.max_tokens) <= 0:
        parser.error("Use distinct digits and a positive limit")
    for folder in opt.checkpoints:
        print(folder, json.dumps(evaluate(folder, opt.manifest, opt.digits, opt.limit,
                                          opt.generate, opt.max_tokens, opt.rules)))
