"""Run on Linux with RUN_DISTRIBUTED_TESTS=1 and PyTorch's Gloo backend."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from safetensors.torch import load_file
import torch


@pytest.mark.skipif(os.getenv("RUN_DISTRIBUTED_TESTS") != "1", reason="Opt-in torchrun test")
def test_two_process_mixed_sft_and_fsdp_resume(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", ACCELERATE_USE_CPU="true", OMP_NUM_THREADS="1")
    env["PYTHONPATH"] = str(repo / "src") + os.pathsep + env.get("PYTHONPATH", "")
    base = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
            "-m", "densesegmllm.training.train", "--recipe", "configs/train/sft_check.toml",
            "--smoke", "--smoke-vocab", "256", "--precision", "no", "--linear-patches",
            "--micro-batch", "2", "--accum", "2", "--steps", "3", "--save-every", "1"]

    def run(name, *options):
        folder = tmp_path / name
        subprocess.run([*base, *options, "--output", str(folder)], env=env, cwd=repo,
                       timeout=180, check=True)
        rows = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines()]
        assert rows[-1]["step"] == 3
        assert any(0 < r["segmentation_samples"] < 8 for r in rows)
        return load_file(str(folder / "step-000003/model.safetensors"))

    ddp = run("ddp")
    sharded = run("sharded", "--fsdp2")
    resumed = run("resumed", "--fsdp2", "--resume", str(tmp_path / "sharded/step-000001"))
    assert ddp.keys() == sharded.keys() == resumed.keys()
    for key in ddp:
        torch.testing.assert_close(ddp[key], sharded[key], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(resumed[key], sharded[key], atol=0., rtol=0.)
