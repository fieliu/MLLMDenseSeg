"""Launch the 160k SFT recipe on one machine, one process per visible GPU."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tomllib

import torch

from densesegmllm.data.shards import open_photo
from densesegmllm.training.distributed import accumulation
from densesegmllm.training.dino import Mixture

RECIPE = Path("configs/train/sft_mixed.toml")


def command(args):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           f"--nproc-per-node={args.gpus}", "-m", "densesegmllm.training.train",
           "--recipe", str(args.recipe), "--chunk", str(args.chunk), "--linear-patches",
           "--micro-batch", str(args.micro_batch),
           "--save-every", str(args.save_every), "--save-total-limit", str(args.save_total_limit),
           "--output", str(args.output)]
    if args.size:
        cmd.extend(["--size", str(args.size)])
    if args.width:
        cmd.extend(["--width", str(args.width)])
    if args.dino_model != "dinov3-vitb16":
        cmd.extend(["--dino-model", args.dino_model])
    if args.read_layers:
        cmd.extend(["--read-layers", args.read_layers])
    if args.lora_targets != "qv":
        cmd.extend(["--lora-targets", args.lora_targets])
    if args.unfreeze_vision:
        cmd.extend(["--unfreeze-vision", "--backbone-lr", str(args.backbone_lr)])
    if args.lora_vision:
        cmd.append("--lora-vision")
    if args.lora_dino:
        cmd.append("--lora-dino")
    if args.geometry:
        cmd.append("--geometry")
    if args.depth:
        cmd.extend(["--depth", "--depth-model", args.depth_model])
    if args.focus:
        cmd.append("--focus")
    if args.max_seq_len:
        cmd.extend(["--max-seq-len", str(args.max_seq_len)])
    if args.init_from:
        cmd.extend(["--init-from", str(args.init_from)])
    if args.resize_init:
        cmd.append("--resize-init")
    if args.val_manifest:
        cmd.extend(["--val-manifest", *map(str, args.val_manifest)])
    if args.strategy == "fsdp2":
        cmd.append("--fsdp2")
    if args.mode == "check":
        cmd.extend(["--steps", "2"])
    if args.resume:
        cmd.extend(["--resume", str(args.resume)])
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, required=True)
    p.add_argument("--micro-batch", type=int, default=1, help="Images per GPU per forward pass")
    p.add_argument("--chunk", type=int, default=64, help="Number of positions per full-vocabulary chunk")
    p.add_argument("--strategy", choices=("ddp", "fsdp2"), default="ddp")
    p.add_argument("--mode", choices=("check", "train"), default="check")
    p.add_argument("--recipe", type=Path, default=RECIPE, help="DINO training TOML")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument("--init-from", type=Path, help="Transfer adapters from a finished stage")
    p.add_argument("--resize-init", action="store_true",
                   help="Permit --init-from to change the image/grid size")
    p.add_argument("--size", type=int, help="Square canvas side; default 512 unless smoke")
    p.add_argument("--width", type=int, help="Dense expert width; default 512")
    p.add_argument("--dino-model", default="dinov3-vitb16", help="DINOv3 directory under weights")
    p.add_argument("--read-layers", help="Comma-separated 1-based LM layers read by dense blocks")
    p.add_argument("--lora-targets", choices=("qv", "qkvo_mlp", "all"), default="qv")
    p.add_argument("--unfreeze-vision", action="store_true",
                   help="Train Qwen visual tower and merger (single process)")
    p.add_argument("--backbone-lr", type=float, default=2e-5)
    p.add_argument("--lora-vision", action="store_true", help="LoRA on Qwen visual blocks and merger")
    p.add_argument("--lora-dino", action="store_true", help="LoRA on the DINOv3 backbone")
    p.add_argument("--geometry", action="store_true", help="MoGe depth/point geometry with spatial fusion")
    p.add_argument("--depth", action="store_true", help="Depth Anything V2 depth as the geometry prior")
    p.add_argument("--depth-model", default="depth-anything-v2-small", help="Depth Anything directory under --weights")
    p.add_argument("--focus", action="store_true", help="Marker-hidden focus-to-heatmap interaction")
    p.add_argument("--max-seq-len", type=int, help="Prompt, image tokens and answer combined")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=3)
    p.add_argument("--val-manifest", type=Path, nargs="+")
    p.add_argument("--dry-run", action="store_true", help="Print the budget and command only")
    args = p.parse_args()
    spec = tomllib.loads(args.recipe.read_text(encoding="utf-8"))
    train, sources = spec["train"], spec["source"]
    batch = train["global_batch"]
    if args.resize_init and not args.init_from:
        p.error("--resize-init requires --init-from")
    if args.save_every < 1 or args.save_total_limit < 0 or (args.val_manifest and args.save_total_limit == 1):
        p.error("Use a positive save interval and allow at least two slots with validation, or 0 for unlimited")
    if min(args.gpus, args.micro_batch, args.chunk) < 1 or batch % (args.gpus * args.micro_batch):
        p.error(f"Use positive settings and ensure GPUs × micro-batch divides {batch}")
    if batch * train["steps"] != sum(s["count"] for s in sources):
        p.error("Recipe budget does not match the source counts")
    steps = train["steps"] if args.mode == "train" else 2
    print(f"world={args.gpus} micro_batch={args.micro_batch} "
          f"accum={accumulation(batch, None, args.gpus, args.micro_batch)} "
          f"global_batch={batch} steps={steps} samples={steps * batch}")
    cmd = command(args)
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    if torch.cuda.device_count() < args.gpus:
        p.error(f"Only {torch.cuda.device_count()} GPUs visible")
    if args.resume and not (args.resume / "run.json").is_file():
        p.error("Resume path must contain a finished checkpoint")
    if args.init_from and not (args.init_from / "run.json").is_file():
        p.error("Initialization path must contain a finished checkpoint")
    if args.init_from and not args.resume and not (args.init_from / "model.safetensors").is_file():
        p.error("Initialization path is missing model.safetensors")
    if not args.resume and args.output.exists() and any(args.output.iterdir()):
        p.error("Use a new output directory")
    for name in ("Qwen3.5-2B", args.dino_model):
        if not (Path("weights") / name / "config.json").is_file():
            p.error(f"Missing weights/{name}/config.json")
    # Check each source before creating any distributed processes. In particular,
    # data/extended and weights may point to a different disk on a new instance.
    dataset = Mixture(sources, args.size or 512, 17)
    for source, (_, data, _) in zip(sources, dataset.sources):
        if data.rows.qa:
            with open_photo(data.root, data.rows[0]["image"]) as photo:
                photo.load()
        else:
            data.example(0)
        if data.root.name == "echo":
            # Both Stuff tasks share these photos. A ZIP-backed first sample
            # would not detect a missing train2017_extra after migration.
            for part in data.rows.files:
                with part.open(encoding="utf-8") as f:
                    for line in f:
                        image, = json.loads(line)["images"]
                        if "::" not in image and not (data.root / image).is_file():
                            raise FileNotFoundError(data.root / image)
        print("OK", source["manifest"], len(data), flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    free = shutil.disk_usage(args.output.parent).free / 2**30
    print(f"Free space {free:.2f} GiB", flush=True)
    if free < .45 * (min(steps, args.save_total_limit + 1) if args.save_total_limit else steps // args.save_every + 2):
        print("Warning: insufficient space likely for scheduled checkpoints", file=sys.stderr)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
