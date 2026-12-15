from argparse import Namespace
from pathlib import Path

import pytest

from densesegmllm.training.distributed import accumulation
from scripts.train_sft import command


@pytest.mark.parametrize("world, expected", [(1, 32), (2, 16), (4, 8), (8, 4)])
def test_global_batch(world, expected):
    assert accumulation(32, None, world) == expected
    assert accumulation(32, None, world, 4) == expected // 4
    assert accumulation(None, 3, world) == 3
    with pytest.raises(ValueError):
        accumulation(32, 2, world)


def test_reject_bad_budget():
    with pytest.raises(ValueError):
        accumulation(32, None, 3)
    with pytest.raises(ValueError):
        accumulation(None, 0, 1)
    with pytest.raises(ValueError):
        accumulation(32, None, 4, 3)


def test_launcher_uses_same_recipe_for_check_and_full_run():
    args = Namespace(gpus=4, strategy="fsdp2", mode="check", output=Path("trial"), resume=None,
                     micro_batch=4, chunk=128, save_every=100, save_total_limit=3,
                     val_manifest=[Path("ref.jsonl"), Path("reason.jsonl")])
    check = command(args)
    assert "--nproc-per-node=4" in check and "--fsdp2" in check
    assert check[check.index("--micro-batch")+1] == "4"
    assert check[check.index("--chunk")+1] == "128"
    assert check[check.index("--save-total-limit")+1] == "3"
    assert check[check.index("--val-manifest")+1] == "ref.jsonl"
    assert check[check.index("--steps")+1] == "2"
    args.mode, args.strategy = "train", "ddp"
    full = command(args)
    assert "--fsdp2" not in full and "--steps" not in full and "--accum" not in full
    assert check[check.index("--recipe")+1] == full[full.index("--recipe")+1]
