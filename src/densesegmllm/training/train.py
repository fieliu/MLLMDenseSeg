"""Stage-one dense vocabulary alignment, one image per microbatch."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

from ..data.segmentation import SegmentationData
from ..models.backbones.qwen import FrozenTowers
from ..models.heads.vocabulary import dense_loss
from ..models.segmenter import Segmenter


def options():
    p = argparse.ArgumentParser(description=__doc__)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--manifest", type=Path)
    data.add_argument("--smoke", action="store_true", help="Random tiny models and synthetic data")
    p.add_argument("--smoke-vocab", type=int, default=248320)
    p.add_argument("--variant", choices=("B0", "B1", "B2", "B4"), required=True)
    p.add_argument("--mapping", choices=("fixed", "random"), default="fixed")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--accum", type=int)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--width", type=int)
    p.add_argument("--size", type=int)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--attention", choices=("sdpa", "flash_attention_2"), default="sdpa")
    p.add_argument("--precision", choices=("bf16", "no"), default="bf16")
    p.add_argument("--gradient-checkpointing", action="store_true")
    args = p.parse_args()
    for key, tiny, real in [("size", 64, 512), ("width", 32, 512),
                            ("steps", 2, 1000), ("accum", 1, 32)]:
        if getattr(args, key) is None:
            setattr(args, key, tiny if args.smoke else real)
    if args.size < 64 or args.size % 32 or args.width % 4:
        p.error("size must be >=64 and divisible by 32, width divisible by 4")
    if min(args.chunk, args.accum, args.steps, args.width, args.save_every, args.lr) <= 0:
        p.error("Training parameters must be positive")
    if args.smoke_vocab < 256:
        p.error("Smoke vocabulary must contain at least 256 tokens")
    return args


def samples(dataset, seed, start, rank, world):
    # Skip directly to a resumed step without reloading earlier images.
    offset = start * world + rank
    while True:
        epoch, pos = divmod(offset, len(dataset))
        permutation = list(range(len(dataset)))
        random.Random(seed + epoch).shuffle(permutation)
        while pos < len(dataset):
            yield dataset[epoch * len(dataset) + permutation[pos]]
            offset += world
            pos += world


def main():
    args = options()
    acc = Accelerator(mixed_precision=args.precision, gradient_accumulation_steps=args.accum)
    device = acc.device
    if args.attention == "flash_attention_2" and (device.type != "cuda" or args.precision != "bf16"):
        raise ValueError("This FlashAttention-2 path requires CUDA and bf16")
    set_seed(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" and args.precision == "bf16" else torch.float32
    dataset = SegmentationData(args.manifest, args.size, args.mapping, args.seed)
    config = json.loads(json.dumps(vars(args), default=str))
    config["world_size"] = acc.num_processes
    for key in ("resume", "output", "save_every"):
        config.pop(key)
    start = 0
    if args.resume:
        state = json.loads((args.resume / "run.json").read_text(encoding="utf-8"))
        if state["config"] != config:
            raise ValueError("Resume requires the original data, model and schedule settings")
        start = state["step"]
    if start >= args.steps:
        raise ValueError("Schedule already complete")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh output directory or --resume")
    acc.wait_for_everyone()
    args.output.mkdir(exist_ok=True, parents=True)
    towers = FrozenTowers(args, device, dtype)
    net = Segmenter(towers, args.variant, args.width)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.01,
                                  fused=device.type == "cuda")
    net, optimizer = acc.prepare(net, optimizer)
    if args.resume:
        acc.load_state(str(args.resume))
    batches = samples(dataset, args.seed, start * args.accum, acc.process_index, acc.num_processes)
    table = towers.qwen.lm_head.weight
    acc.print(f"{args.variant} smoke={args.smoke} vocab={table.size(0)} device={device} "
              f"attention={args.attention} precision={args.precision} "
              f"effective_batch={args.accum * acc.num_processes}")
    warmup = max(1, round(.05 * args.steps))
    for step in range(start + 1, args.steps + 1):
        tick = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        factor = (step / warmup if step <= warmup else
                  .5 + .5 * math.cos(math.pi * (step - warmup) / (args.steps - warmup + 1)))
        for group in optimizer.param_groups:
            group["lr"] = args.lr * factor
        totals = torch.zeros(4, device=device)
        for _ in range(args.accum):
            rgb, labels, prompt, symbols = next(batches)
            ids, codes = towers.encode(prompt, symbols)
            visual = towers.extract(rgb)
            labels = labels[None].to(device)
            with acc.accumulate(net):
                with acc.autocast():
                    features = net(towers, visual, ids)
                    loss, raw = dense_loss(features, table, codes, labels, args.chunk)
                acc.backward(loss)
                if acc.sync_gradients:
                    norm = acc.clip_grad_norm_(net.parameters(), 1.)
                    if not torch.isfinite(norm):
                        raise FloatingPointError(f"Non-finite gradient at step {step}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            matches = raw[..., None] == codes[:, None]
            valid = labels.sum(-1)
            totals += torch.stack((loss.detach(), (matches.any(-1) * valid).sum(),
                                   (labels * matches).sum(), valid.sum()))
        loss_sum, legal, correct, count = acc.reduce(totals, reduction="sum").tolist()
        report = dict(step=step, loss=loss_sum / (args.accum * acc.num_processes),
                      legal_rate=legal/count, grid_accuracy=correct/count,
                      grad_norm=norm.item(), lr=optimizer.param_groups[0]["lr"],
                      seconds=time.perf_counter() - tick)
        if device.type == "cuda":
            report["peak_MiB"] = torch.cuda.max_memory_allocated(device) / 2**20
        if acc.is_main_process:
            line = json.dumps(report, allow_nan=False)
            print(line, flush=True)
            with (args.output / "train.jsonl").open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        if step % args.save_every == 0 or step == args.steps:
            folder = args.output / f"step-{step:06d}"
            acc.save_state(str(folder))
            acc.wait_for_everyone()
            if acc.is_main_process:
                (folder / "run.json").write_text(
                    json.dumps({"config": config, "step": step}, indent=2), encoding="utf-8")
    acc.end_training()


if __name__ == "__main__":
    main()
