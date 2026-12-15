import json

from PIL import Image
import pytest
import torch

from densesegmllm.data.rules import MARKER, paired, read_rule
from densesegmllm.training.dino import Mixture
from tools.data.prepare_rules import export


def test_rules(tmp_path):
    rows = []
    for i in range(4):
        Image.new("RGB", (64, 64)).save(tmp_path / f"{i}.jpg")
        Image.new("L", (64, 64), 1).save(tmp_path / f"{i}.png")
        rows.append(dict(image=f"{i}.jpg", mask=f"{i}.png", image_id=i,
                         classes=["outside", "target"], query=f"Segment object {i}."))
    src = tmp_path / "train.jsonl"
    src.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "rules"
    counts = export(src, out, 1)
    assert counts["train_fixed.jsonl"] == 3 and counts["train_paired.jsonl"] == 6
    assert "train_heldout.jsonl" not in counts
    for name in counts:
        data = [json.loads(line) for line in (out / name).read_text().splitlines()]
        assert paired(data) == ("fixed" not in name)
        for record in data:
            assert (record["image_id"] == 3) == name.startswith("dev")
            prompt, symbols, answer = read_rule(record)
            assert (set(symbols) == {3, 7}) == ("heldout" in name)
            assert prompt.count(MARKER) == 1 and MARKER not in answer
            assert bool(answer) == ("assign" in name or "echo" in name)
            if "assign" in name:
                assert "outside =" not in prompt and "target =" not in prompt
                assert answer == f"outside = {symbols[0]}\ntarget = {symbols[1]}\n"
    mix = Mixture([dict(task="seg", manifest=out / "train_paired.jsonl",
                        mapping="rules", count=1)], 64, 17)
    for i in range(0, 12, 2):
        a, b = mix[i], mix[i + 1]
        assert a[2].splitlines()[0] == b[2].splitlines()[0]
        assert a[3] == b[3][::-1] and torch.equal(a[1], b[1])
    record["answer"] = "wrong"
    with pytest.raises(ValueError):
        read_rule(record)
