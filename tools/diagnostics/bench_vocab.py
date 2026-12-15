"""Measure only the frozen vocabulary projection, loss and feature gradient on CUDA."""
import argparse
import json
import time

import torch

from densesegmllm.models.heads.vocabulary import dense_loss


def run(chunks, repeats):
    torch.manual_seed(1)
    w = torch.empty(248320, 2048, device="cuda", dtype=torch.bfloat16).normal_(std=.02)
    x = torch.randn(1, 1024, 2048, device="cuda", requires_grad=True)
    ids = torch.tensor([[15, 16]], device="cuda")
    labels = torch.nn.functional.one_hot(torch.arange(1024, device="cuda") % 2, 2).float()[None]
    for size in chunks:
        times, peaks = [], []
        for i in range(repeats + 1):
            x.grad = None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = dense_loss(x, w, ids, labels, size)
            loss.backward()
            torch.cuda.synchronize()
            if i:
                times.append(time.perf_counter() - start)
                peaks.append((torch.cuda.max_memory_allocated() - base) / 2**20)
        print(json.dumps(dict(chunk=size, mean_seconds=sum(times) / len(times),
                              extra_peak_MiB=max(peaks), loss=loss.item(),
                              gradient_norm=x.grad.norm().item()), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=int, nargs="+", default=[64, 16])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.chunks + [args.repeats]) <= 0:
        parser.error("Use positive chunk sizes and repeat count")
    run(args.chunks, args.repeats)
