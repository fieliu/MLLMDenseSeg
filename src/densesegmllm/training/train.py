"""Dense vocabulary alignment and DINO V1 joint training, one image per microbatch."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import time
import tomllib

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType, set_seed

from ..data.segmentation import SegmentationData
from ..models.backbones.qwen import FrozenTowers
from ..models.heads.vocabulary import dense_loss
from ..models.segmenter import Segmenter
from ..models.dino import VARIANTS
from .dino import Mixture, build_model, initialize, supervised_batch
from .distributed import accumulation, clip_shards, load_shards, save_shards, shard_segmenter
from .checkpoints import commit_checkpoint, prune_for_save, validate


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipe", type=Path, help="DINO training TOML, paths relative to working directory")
    data = p.add_mutually_exclusive_group()
    data.add_argument("--manifest", type=Path)
    data.add_argument("--smoke", action="store_true", help="Random tiny models and synthetic data")
    p.add_argument("--smoke-vocab", type=int, default=248320)
    p.add_argument("--variant", choices=("B0", "B1", "B2", "B4", *VARIANTS), default="DINO-B")
    p.add_argument("--mapping", choices=("fixed", "swap", "random", "rules"), default="fixed")
    p.add_argument("--injection", choices=("premerge", "early", "input", "full"), default="premerge")
    p.add_argument("--dino-model", default="dinov3-vitb16",
                   help="DINOv3 directory name under --weights (e.g. dinov3-vitl16)")
    p.add_argument("--read-layers", help="Comma-separated 1-based LM layers read by dense blocks")
    p.add_argument("--lora-targets", choices=("qv", "qkvo_mlp", "all"), default="qv",
                   help="LoRA targets: qv/qkvo_mlp on full-attention layers, or all 24 layers")
    p.add_argument("--unfreeze-vision", action="store_true",
                   help="Train the Qwen visual tower and merger (single process only)")
    p.add_argument("--backbone-lr", type=float, default=2e-5,
                   help="Learning rate for the unfrozen visual tower and merger")
    p.add_argument("--lora-vision", action="store_true",
                   help="Add LoRA to Qwen visual blocks and merger")
    p.add_argument("--lora-dino", action="store_true",
                   help="Add LoRA to the DINOv3 backbone")
    p.add_argument("--geometry", action="store_true",
                   help="Use MoGe depth/point geometry with spatial fusion")
    p.add_argument("--depth", action="store_true",
                   help="Use Depth Anything V2 depth as the geometry prior")
    p.add_argument("--depth-model", default="depth-anything-v2-small",
                   help="Depth Anything directory name under --weights")
    p.add_argument("--focus", action="store_true",
                   help="Enable marker-hidden focus-to-heatmap interaction in dense experts")
    p.add_argument("--init-from", type=Path)
    p.add_argument("--resize-init", action="store_true",
                   help="Allow --init-from to change the image/grid size for DINO V1")
    p.add_argument("--text-weight", type=float, default=1.)
    p.add_argument("--lora-rank", type=int, default=0)
    p.add_argument("--lora-lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=float, default=.05)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--steps", type=int)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--save-total-limit", type=int, default=0, help="Keep best plus recent checkpoints; 0 keeps all")
    p.add_argument("--val-manifest", type=Path, nargs="+", help="Held-out paired binary mapping JSONL files")
    p.add_argument("--accum", type=int)
    p.add_argument("--global-batch", type=int)
    p.add_argument("--micro-batch", type=int, default=1)
    p.add_argument("--fsdp2", action="store_true", help="Shard DINO trainable parameters using torchrun")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--width", type=int)
    p.add_argument("--size", type=int)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=1024,
                   help="DINO prompt, expanded visual positions and supervised answer combined")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--attention", choices=("sdpa", "flash_attention_2"), default="sdpa")
    p.add_argument("--precision", choices=("bf16", "no"), default="bf16")
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--linear-patches", action="store_true",
                   help="Apply Qwen's frozen 3D kernel as a matrix to prepacked patches")
    recipe = p.parse_args().recipe
    if recipe:
        with recipe.open("rb") as f:
            spec = tomllib.load(f)
        train = spec["train"]
        if set(train) - {"lr", "steps", "accum", "global_batch", "text_weight", "lora_rank", "lora_lr", "warmup"}:
            p.error("Unsupported training option in recipe")
        p.set_defaults(**train)
    args = p.parse_args()
    args.sources = spec["source"] if recipe else None
    if args.read_layers:
        try:
            values = [int(x) for x in args.read_layers.split(",") if x.strip()]
        except ValueError:
            p.error("--read-layers expects comma-separated integers")
        if not values or values != sorted(set(values)) or values[0] < 1 or values[-1] > 24:
            p.error("--read-layers must be strictly increasing, within 1..24")
        args.read_layers = tuple(values)
    else:
        args.read_layers = None
    if args.lora_targets != "qv" and not args.lora_rank:
        p.error("--lora-targets requires --lora-rank")
    if args.unfreeze_vision and args.fsdp2:
        p.error("--unfreeze-vision is not supported with FSDP2")
    if args.unfreeze_vision and args.variant not in VARIANTS:
        p.error("--unfreeze-vision is for DINO V1")
    if args.backbone_lr <= 0:
        p.error("--backbone-lr must be positive")
    if (args.lora_vision or args.lora_dino) and not args.lora_rank:
        p.error("--lora-vision/--lora-dino require --lora-rank")
    if args.focus and args.variant not in VARIANTS:
        p.error("--focus is for DINO V1")
    if args.save_total_limit < 0 or (args.val_manifest and args.save_total_limit == 1):
        p.error("Use a nonnegative limit and allow at least two slots with validation")
    if args.val_manifest:
        if args.smoke or args.variant not in VARIANTS or not all(f.is_file() for f in args.val_manifest):
            p.error("Validation requires DINO V1, real weights and existing paired manifests")
        training = [args.manifest] if args.manifest else [Path(s["manifest"]) for s in args.sources or []]
        if {p.resolve() for p in args.val_manifest}.intersection(p.resolve() for p in training):
            p.error("Training and validation manifests must be separate")
    if args.micro_batch != 1 and (args.variant not in VARIANTS or args.injection != "premerge"):
        p.error("Multi-image batches require DINO V1 with premerge injection")
    if not (args.smoke or args.manifest or args.sources) or (args.manifest and recipe):
        p.error("Choose --manifest, --recipe or --smoke. Recipes support --smoke.")
    if (args.fsdp2 or recipe or args.lora_rank or args.init_from or args.mapping == "rules") and args.variant not in VARIANTS:
        p.error("Recipes, LoRA and stage transfers are for DINO V1")
    if args.resize_init and not args.init_from:
        p.error("--resize-init requires --init-from")
    if args.lora_rank < 0 or args.lora_lr <= 0 or args.text_weight < 0 or not 0 < args.warmup < 1:
        p.error("Invalid LoRA, warmup or text loss setting")
    if args.sources and not args.text_weight and any(s["task"] != "seg" for s in args.sources):
        p.error("QA and auto-list tasks require text supervision")
    if args.sources and sum(src["count"] for src in args.sources) < 1:
        p.error("Empty data mixture")
    if args.global_batch is None and args.accum is None:
        args.accum = 1 if args.smoke else 32
    for key, tiny, real in [("size", 64, 512), ("width", 32, 512), ("steps", 2, 1000)]:
        if getattr(args, key) is None:
            setattr(args, key, tiny if args.smoke else real)
    if args.size < 64 or args.size % 32 or args.width % 4:
        p.error("size must be >=64 and divisible by 32, width divisible by 4")
    if min(args.max_seq_len, args.chunk, args.steps, args.width, args.save_every, args.lr) <= 0:
        p.error("Training parameters must be positive")
    if args.smoke_vocab < 256:
        p.error("Smoke vocabulary must contain at least 256 tokens")
    if args.variant in VARIANTS and args.width % 8:
        p.error("DINO width must be divisible by 8")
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


def legacy_step(net, towers, sample, chunk):
    rgb, labels, prompt, symbols = sample
    ids, codes = towers.encode(prompt, symbols)
    visual = towers.extract(rgb)
    labels = labels[None].to(ids.device)
    features = net(towers, visual, ids)
    loss, raw = dense_loss(features, towers.qwen.lm_head.weight, codes, labels, chunk)
    matches = raw[..., None] == codes[:, None]
    valid = labels.sum(-1)
    return loss, torch.stack(((matches.any(-1) * valid).sum(), (labels * matches).sum(),
                              valid.sum(), loss.detach(), loss.new_ones(())))


def main():
    args = options()
    v1 = args.variant in VARIANTS
    has_qa = any(s["task"] == "qa" for s in args.sources or [])
    acc = Accelerator(mixed_precision=args.precision)
    if args.unfreeze_vision and acc.num_processes != 1:
        raise ValueError("--unfreeze-vision currently requires a single process")
    if acc.distributed_type not in (DistributedType.NO, DistributedType.MULTI_GPU, DistributedType.MULTI_CPU):
        raise ValueError("Use torchrun with DDP or --fsdp2, without external sharding plugins")
    args.accum = accumulation(args.global_batch, args.accum, acc.num_processes, args.micro_batch)
    acc.gradient_accumulation_steps = args.accum
    device = acc.device
    if args.attention == "flash_attention_2" and (device.type != "cuda" or args.precision != "bf16"):
        raise ValueError("This FlashAttention-2 path requires CUDA and bf16")
    set_seed(args.seed)
    dtype = torch.bfloat16 if device.type == "cuda" and args.precision == "bf16" else torch.float32
    if v1:
        sources = args.sources or [dict(manifest=args.manifest, task="seg", mapping=args.mapping,
                                        count=1)]
        dataset = Mixture(sources, args.size, args.seed, args.smoke)
    else:
        dataset = SegmentationData(args.manifest, args.size, args.mapping, args.seed)
    config = json.loads(json.dumps(vars(args), default=str))
    config["world_size"] = acc.num_processes
    for key in ("resume", "output", "save_every", "save_total_limit", "init_from", "resize_init", "recipe"):
        config.pop(key)
    if not args.val_manifest:
        config.pop("val_manifest")
    if not args.fsdp2:
        config.pop("fsdp2")
    config.pop("global_batch")
    if args.micro_batch == 1:
        config.pop("micro_batch")
    if not v1:
        for key in ("sources", "text_weight", "lora_rank", "lora_lr", "injection", "max_seq_len"):
            config.pop(key)
        if args.warmup == .05:
            config.pop("warmup")
    start = 0
    if args.resume:
        state = json.loads((args.resume / "run.json").read_text(encoding="utf-8"))
        state["config"].setdefault("linear_patches", False)
        if v1:
            state["config"].setdefault("max_seq_len", 1024)
            state["config"].setdefault("dino_model", "dinov3-vitb16")
            state["config"].setdefault("read_layers", None)
            state["config"].setdefault("lora_targets", "qv")
            state["config"].setdefault("unfreeze_vision", False)
            state["config"].setdefault("backbone_lr", 2e-5)
            state["config"].setdefault("lora_vision", False)
            state["config"].setdefault("lora_dino", False)
            state["config"].setdefault("geometry", False)
            state["config"].setdefault("depth", False)
            state["config"].setdefault("depth_model", "depth-anything-v2-small")
            state["config"].setdefault("focus", False)
        if state["config"] != config:
            raise ValueError("Resume requires the original data, model and schedule settings")
        start = state["step"]
        index = args.output / "checkpoints.json"
        if index.is_file() and (args.output / json.loads(index.read_bytes())["latest"]).resolve() != args.resume.resolve():
            raise ValueError("Resume the latest checkpoint or use a new output directory")
    if start >= args.steps:
        raise ValueError("Schedule already complete")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a fresh output directory or --resume")
    acc.wait_for_everyone()
    args.output.mkdir(exist_ok=True, parents=True)
    towers = FrozenTowers(args, device, dtype)
    net = build_model(towers, args) if v1 else Segmenter(towers, args.variant, args.width)
    if args.init_from and not args.resume:
        initialize(net, args.init_from, args)
    if v1:
        net.sync_qa = has_qa and (args.fsdp2 or acc.num_processes > 1)
        acc.print(f"injection={args.injection} inject_layers={net.inject_layers} read={net.read_layers} "
                  f"trainable={sum(p.numel() for p in net.parameters()):,}")
    if args.fsdp2:
        net = shard_segmenter(net, device, acc.num_processes)
    groups = [dict(params=[p for n, p in net.named_parameters() if not n.startswith("lora.")],
                   peak_lr=args.lr)]
    if args.lora_rank:
        groups.append(dict(params=list(net.lora.parameters()), peak_lr=args.lora_lr))
    backbone = []
    if args.unfreeze_vision:
        backbone = [p for p in towers.qwen.parameters() if p.requires_grad]
        if towers.deferred_merger is not None:
            backbone += [p for p in towers.deferred_merger.parameters() if p.requires_grad]
        if not backbone:
            raise ValueError("--unfreeze-vision found no trainable visual parameters")
        groups.append(dict(params=backbone, peak_lr=args.backbone_lr))
    if v1:
        acc.print(f"backbone_trainable={sum(p.numel() for p in backbone):,}")
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=.01,
                                  fused=device.type == "cuda" and not args.fsdp2)
    if not args.fsdp2:
        net, optimizer = acc.prepare(net, optimizer)
    if args.resume:
        if args.fsdp2:
            load_shards(net, optimizer, args.resume)
        acc.load_state(str(args.resume))
    if v1:
        batches = ([dataset[(i * args.micro_batch + j) * acc.num_processes + acc.process_index]
                    for j in range(args.micro_batch)]
                   for i in range(start * args.accum, args.steps * args.accum))
    else:
        batches = samples(dataset, args.seed, start * args.accum, acc.process_index, acc.num_processes)
    table = towers.qwen.lm_head.weight
    batch = args.accum * acc.num_processes * args.micro_batch
    acc.print(f"{args.variant} smoke={args.smoke} vocab={table.size(0)} device={device} "
              f"attention={args.attention} precision={args.precision} "
              f"fsdp2={args.fsdp2} world={acc.num_processes} accum={args.accum} "
              f"micro_batch={args.micro_batch} effective_batch={batch}")
    warmup = max(1, round(args.warmup * args.steps))
    for step in range(start + 1, args.steps + 1):
        tick = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        factor = (step / warmup if step <= warmup else
                  .5 + .5 * math.cos(math.pi * (step - warmup) / (args.steps - warmup + 1)))
        for group in optimizer.param_groups:
            group["lr"] = group.get("peak_lr", args.lr) * factor
        totals = torch.zeros(6, device=device)
        for micro in range(args.accum):
            sample = next(batches)
            last = micro + 1 == args.accum
            if args.fsdp2:
                net.set_requires_gradient_sync(last)
                net.set_reshard_after_backward(last)
            with nullcontext() if args.fsdp2 else acc.accumulate(net):
                with acc.autocast():
                    if v1:
                        loss, stats = supervised_batch(net, towers, sample, args.chunk, args.text_weight,
                                                       args.max_seq_len)
                    else:
                        loss, stats = legacy_step(net, towers, sample, args.chunk)
                acc.backward(loss)
                if last:
                    norm = clip_shards(net) if args.fsdp2 else acc.clip_grad_norm_(
                        list(net.parameters()) + backbone, 1.)
                    if not torch.isfinite(norm):
                        raise FloatingPointError(f"Non-finite gradient at step {step}")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            totals[0] += loss.detach() * args.micro_batch
            totals[1:] += stats
        loss_sum, legal, correct, count, dense, n_seg = acc.reduce(totals, reduction="sum").tolist()
        report = dict(step=step, loss=loss_sum / batch, segmentation_samples=int(n_seg),
                      dense_loss=dense/n_seg if n_seg else None, weighted_text_loss=(loss_sum-dense)/batch,
                      legal_rate=legal/count if count else None, grid_accuracy=correct/count if count else None,
                      grad_norm=norm.item(), lr=optimizer.param_groups[0]["lr"],
                      seconds=time.perf_counter() - tick)
        report["samples_per_second"] = batch / report["seconds"]
        if args.lora_rank:
            report["lora_lr"] = optimizer.param_groups[1]["lr"]
        if device.type == "cuda":
            report["peak_MiB"] = torch.cuda.max_memory_allocated(device) / 2**20
        if acc.is_main_process:
            line = json.dumps(report, allow_nan=False)
            print(line, flush=True)
            with (args.output / "train.jsonl").open("a", encoding="utf-8") as file:
                file.write(line + "\n")
        if step % args.save_every == 0 or step == args.steps or (step == 1 and args.val_manifest):
            result = validate(acc, net, towers, args, step) if args.val_manifest else None
            folder = args.output / f"step-{step:06d}"
            if folder.exists() or folder.is_symlink():
                raise FileExistsError(folder)
            acc.wait_for_everyone()
            if acc.is_main_process:
                prune_for_save(args.output, args.save_total_limit)
            acc.wait_for_everyone()
            acc.save_state(str(folder))
            if args.fsdp2:
                save_shards(net, optimizer, folder)
            acc.wait_for_everyone()
            if acc.is_main_process:
                commit_checkpoint(folder, config, step, result, args.save_total_limit)
                acc.print(f"Saved {folder}", flush=True)
            acc.wait_for_everyone()
    acc.end_training()


if __name__ == "__main__":
    main()
