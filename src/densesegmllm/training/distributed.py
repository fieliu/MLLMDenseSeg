"""Single-node FSDP2 for the trainable DINO segmenter, including Qwen LoRA."""
import os

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file


def accumulation(global_batch, accum, world, micro_batch=1):
    if micro_batch < 1:
        raise ValueError("Micro batch size must be positive")
    if global_batch is None:
        if not accum or accum < 1:
            raise ValueError("Per-rank accumulation must be positive")
        return accum
    if accum is not None:
        raise ValueError("Use either global_batch or per-rank accum")
    if global_batch < 1 or global_batch % (world * micro_batch):
        raise ValueError(f"Global batch {global_batch} must be divisible by {world} x {micro_batch}")
    return global_batch // (world * micro_batch)


def shard_segmenter(model, device, world):
    from torch.distributed.fsdp import fully_shard

    if not dist.is_initialized():
        if "RANK" not in os.environ:
            raise ValueError("Launch --fsdp2 with torchrun, including for a one-rank check")
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    if dist.get_world_size() != world:
        raise ValueError("Process group and Accelerator disagree on world size")
    mesh = dist.init_device_mesh(device.type, (world,))
    # All LoRA hooks run inside the root forward. Keep them gathered through
    # backward, including any non-reentrant checkpoint recomputation.
    return fully_shard(model.to(device), mesh=mesh, reshard_after_forward=False)


@torch.no_grad()
def clip_shards(model):
    # One-dimensional mesh with every parameter sharded. Count each element once.
    grads = [p.grad.to_local() for p in model.parameters() if p.grad is not None]
    squared = torch.stack([g.float().norm().square() for g in grads]).sum()
    dist.all_reduce(squared)
    norm = squared.sqrt()
    scale = (1. / (norm + 1e-6)).clamp(max=1.)
    for g in grads:
        g.mul_(scale)
    return norm


def save_shards(model, optimizer, folder):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    weights, state = get_state_dict(model, optimizer, options=StateDictOptions(
        full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        # Keep the existing evaluator and --init-from compatible.
        save_file(weights, str(folder / "model.safetensors"))
        torch.save(state, folder / "optimizer.pt")


def load_shards(model, optimizer, folder):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_state_dict

    weights = load_file(str(folder / "model.safetensors"))
    state = torch.load(folder / "optimizer.pt", map_location="cpu", weights_only=True)
    set_state_dict(model, optimizer, model_state_dict=weights, optim_state_dict=state,
                   options=StateDictOptions(full_state_dict=True))
