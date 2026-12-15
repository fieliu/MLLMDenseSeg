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
    assert counts["train_01echo.jsonl"] == 6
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
            if "01echo" in name:
                assert sorted(symbols) == [0, 1] and not record["reverse"]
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


def test_paired_rule_evaluation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from densesegmllm.data.rules import examples
    from densesegmllm.evaluation import swap

    Image.new("RGB", (64, 64)).save(tmp_path / "x.png")
    Image.new("L", (64, 64), 1).save(tmp_path / "y.png")
    row = dict(image="x.png", mask="y.png", classes=["outside", "target"], query="Segment object.")
    pair = [r for group, r in examples(row, 0, 17) if group == "assign"]
    manifest = tmp_path / "dev.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in pair))
    config = dict(smoke=False, variant="DINO-B", precision="no", seed=17, size=64, chunk=8)
    (tmp_path / "run.json").write_text(json.dumps(dict(config=config)))
    prompts = []

    def encode(prompt, codes):
        prompts.append(prompt)
        return torch.tensor([[0]]), torch.tensor(codes)

    class Model(torch.nn.Module):
        def generate(self, towers, visual, ids, max_tokens, chunk):
            i = len(prompts) - 1
            r = pair[i]
            tokens = swap.response_ids(towers, r["answer"] if i == 0 else MARKER)
            return tokens, torch.full((1, 16), r["symbols"][1])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(swap, "FrozenTowers", lambda *args: SimpleNamespace(
        extract=lambda rgb: rgb, tokenizer=None, encode=encode))
    monkeypatch.setattr(swap, "build_model", lambda *args: Model())
    monkeypatch.setattr(swap, "load_model", lambda *args: None)
    report = swap.evaluate(tmp_path, manifest, [0, 1], 1, generate=True, rules=True)
    assert prompts == [r["prompt"] for r in pair]
    assert report["answer_exact"] == .5 and report["trigger_rate"] == 1.
    assert report["both_correct"] == 1. and report["swapped_grid_fg_iou"] == 1.
    assert report["both_correct_fg"] == 1. and report["both_correct_bg"] is None
